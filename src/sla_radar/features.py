"""Turn an event log into model rows.

Each row describes one case at one moment ("snapshot"): what has happened so far and
how long ago. For finished cases the target is known, so they become training rows.
Rows are taken right after each event and also at a random moment while the case was
waiting for its next step. The second kind matters in practice: an open case is scored
"now", which is usually some hours or days after its last event.

Waiting rows carry a weight equal to the length of the wait. Whoever looks at the open
cases at an arbitrary moment mostly finds cases that are stuck in a long wait, so long
waits have to count for more in training and in evaluation. Without the weight the
model is too optimistic about open cases.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from sla_radar.eventlog import ACTIVITY, CASE, RESOURCE, TIME, EventLog

MAX_ACTIVITY_COUNTS = 30
META_COLS = [CASE, "snapshot_time", "case_start", "last_event_time", "prefix_len", "weight"]
AT_EVENT_WEIGHT = 0.25
TARGET_COLS = ["remaining_hours", "total_hours"]


def _hours(delta: pd.Series) -> pd.Series:
    return delta.dt.total_seconds() / 3600


def _open_case_count(log: EventLog, at: pd.Series) -> np.ndarray:
    """How many cases were open at each moment in ``at`` (work in progress)."""
    cases = log.cases
    starts = np.sort(cases["start"].to_numpy())
    ends = np.sort(cases.loc[cases["complete"], "last_event"].to_numpy())
    t = at.to_numpy()
    return np.searchsorted(starts, t, side="right") - np.searchsorted(ends, t, side="right")


def _event_table(log: EventLog) -> pd.DataFrame:
    """Per-event running state of the case (the prefix ending at that event)."""
    ev = log.events
    g = ev.groupby(CASE, sort=False)
    out = pd.DataFrame(
        {
            CASE: ev[CASE],
            "last_event_time": ev[TIME],
            "case_start": g[TIME].transform("first"),
            "next_event_time": g[TIME].shift(-1),
            "prefix_len": g.cumcount() + 1,
            "current_activity": ev[ACTIVITY],
            "previous_activity": g[ACTIVITY].shift(1).fillna("(start)"),
            "current_resource": ev[RESOURCE],
        }
    )
    first_time = ~ev.duplicated([CASE, ACTIVITY])
    out["repeat_count"] = out["prefix_len"] - first_time.groupby(ev[CASE], sort=False).cumsum()
    out["hours_in_previous_step"] = _hours(ev[TIME] - g[TIME].shift(1)).fillna(0.0)
    for col in log.attribute_cols:
        out[col] = ev[col]
    return out


def _activity_counts(log: EventLog, activities: list[str]) -> pd.DataFrame:
    ev = log.events
    onehot = pd.DataFrame(
        {f"n::{a}": (ev[ACTIVITY] == a).astype("int32") for a in activities}, index=ev.index
    )
    return onehot.groupby(ev[CASE], sort=False).cumsum()


def _finish(rows: pd.DataFrame, log: EventLog) -> pd.DataFrame:
    snap = rows["snapshot_time"]
    rows["elapsed_hours"] = _hours(snap - rows["case_start"])
    rows["idle_hours"] = _hours(snap - rows["last_event_time"])
    rows["weekday"] = snap.dt.day_of_week
    rows["hour"] = snap.dt.hour
    rows["day_of_month"] = snap.dt.day
    rows["open_cases"] = _open_case_count(log, snap)
    return rows


def top_activities(log: EventLog) -> list[str]:
    return list(log.events[ACTIVITY].value_counts().index[:MAX_ACTIVITY_COUNTS])


def build_training_rows(
    log: EventLog,
    activities: list[str] | None = None,
    seed: int = 0,
    case_ids: pd.Index | None = None,
) -> pd.DataFrame:
    """Rows with known targets, from finished cases (optionally only ``case_ids``)."""
    activities = activities if activities is not None else top_activities(log)
    table = pd.concat([_event_table(log), _activity_counts(log, activities)], axis=1)
    cases = log.cases
    done = cases.index[cases["complete"]]
    if case_ids is not None:
        done = done.intersection(case_ids)
    # The final event of a finished case has nothing left to predict.
    table = table[table[CASE].isin(done) & table["next_event_time"].notna()]

    at_event = table.copy()
    at_event["snapshot_time"] = at_event["last_event_time"]
    waiting = table.copy()
    rng = np.random.default_rng(seed)
    gap = waiting["next_event_time"] - waiting["last_event_time"]
    waiting["weight"] = _hours(gap)
    mean_gap = waiting["weight"].mean() if len(waiting) else 1.0
    at_event["weight"] = AT_EVENT_WEIGHT * mean_gap
    waiting["snapshot_time"] = (
        waiting["last_event_time"] + gap * rng.uniform(0, 1, len(waiting))
    ).dt.floor("s")
    rows = pd.concat([at_event, waiting], ignore_index=True)

    rows = _finish(rows, log)
    rows["weight"] = rows["weight"] / rows["weight"].mean() if len(rows) else rows["weight"]
    case_end = rows[CASE].map(cases["last_event"])
    rows["remaining_hours"] = _hours(case_end - rows["snapshot_time"])
    rows["total_hours"] = rows[CASE].map(cases["duration_hours"])
    return rows.drop(columns="next_event_time")


def build_open_rows(log: EventLog, activities: list[str]) -> pd.DataFrame:
    """One row per open case, describing it at the log's snapshot time."""
    table = pd.concat([_event_table(log), _activity_counts(log, activities)], axis=1)
    cases = log.cases
    open_ids = cases.index[~cases["complete"]]
    rows = table[table[CASE].isin(open_ids) & table["next_event_time"].isna()].copy()
    rows["snapshot_time"] = log.snapshot
    return _finish(rows, log).drop(columns="next_event_time").reset_index(drop=True)


def feature_columns(rows: pd.DataFrame) -> list[str]:
    skip = set(META_COLS) | set(TARGET_COLS)
    return [c for c in rows.columns if c not in skip] + ["prefix_len"]
