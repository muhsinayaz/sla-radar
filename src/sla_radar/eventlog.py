"""Loading and validating an event log.

An event log is a table with one row per completed step: which case, which activity,
when, and optionally who. Any other column is treated as a case attribute.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

CASE, ACTIVITY, TIME, RESOURCE = "case_id", "activity", "timestamp", "resource"


@dataclass
class EventLog:
    """A validated event log, sorted by case and time."""

    events: pd.DataFrame
    end_activities: tuple[str, ...]
    snapshot: pd.Timestamp
    attribute_cols: list[str] = field(default_factory=list)

    @property
    def cases(self) -> pd.DataFrame:
        """One row per case: start, last event, last activity, completion flag, duration."""
        g = self.events.groupby(CASE, sort=False)
        cases = pd.DataFrame(
            {
                "start": g[TIME].first(),
                "last_event": g[TIME].last(),
                "last_activity": g[ACTIVITY].last(),
                "n_events": g.size(),
            }
        )
        cases["complete"] = cases["last_activity"].isin(self.end_activities)
        hours = (cases["last_event"] - cases["start"]).dt.total_seconds() / 3600
        cases["duration_hours"] = hours.where(cases["complete"])
        return cases


def infer_end_activities(events: pd.DataFrame, min_share: float = 0.95) -> tuple[str, ...]:
    """Activities that are (almost) never followed by another event in their case."""
    is_last = ~events.duplicated(CASE, keep="last")
    share = is_last.groupby(events[ACTIVITY]).mean()
    return tuple(sorted(share[share >= min_share].index))


def prepare_event_log(
    df: pd.DataFrame,
    *,
    case_col: str = CASE,
    activity_col: str = ACTIVITY,
    time_col: str = TIME,
    resource_col: str | None = RESOURCE,
    end_activities: tuple[str, ...] | list[str] | None = None,
    snapshot: str | pd.Timestamp | None = None,
) -> EventLog:
    """Rename columns to the standard names, validate, sort and wrap in an EventLog."""
    missing = [c for c in (case_col, activity_col, time_col) if c not in df.columns]
    if missing:
        raise ValueError(f"Event log is missing column(s): {', '.join(missing)}")
    rename = {case_col: CASE, activity_col: ACTIVITY, time_col: TIME}
    if resource_col and resource_col in df.columns:
        rename[resource_col] = RESOURCE
    events = df.rename(columns=rename).copy()
    if RESOURCE not in events.columns:
        events[RESOURCE] = "unknown"

    events[TIME] = pd.to_datetime(events[TIME], errors="coerce")
    if events[TIME].dt.tz is not None:
        events[TIME] = events[TIME].dt.tz_convert("UTC").dt.tz_localize(None)
    bad = events[[CASE, ACTIVITY, TIME]].isna().any(axis=1)
    if bad.any():
        raise ValueError(
            f"{int(bad.sum())} row(s) have an empty case id, activity or unreadable timestamp "
            f"(first at row {int(bad.idxmax())})"
        )
    events[CASE] = events[CASE].astype(str)
    events[ACTIVITY] = events[ACTIVITY].astype(str)
    events[RESOURCE] = events[RESOURCE].fillna("unknown").astype(str)
    events = events.sort_values([CASE, TIME], kind="stable").reset_index(drop=True)

    if end_activities:
        ends = tuple(end_activities)
        unknown = set(ends) - set(events[ACTIVITY])
        if unknown:
            raise ValueError(f"End activities not found in the log: {sorted(unknown)}")
    else:
        ends = infer_end_activities(events)
        if not ends:
            raise ValueError(
                "Could not infer which activities end a case; pass them with --end-activities"
            )

    snap = pd.Timestamp(snapshot) if snapshot is not None else events[TIME].max()
    if snap < events[TIME].max():
        raise ValueError("Snapshot time is earlier than the latest event in the log")
    attrs = [c for c in events.columns if c not in (CASE, ACTIVITY, TIME, RESOURCE)]
    return EventLog(events=events, end_activities=ends, snapshot=snap, attribute_cols=attrs)


def load_event_log(path: str | Path, **kwargs) -> EventLog:
    """Read a CSV event log. Keyword arguments are passed to :func:`prepare_event_log`."""
    return prepare_event_log(pd.read_csv(path), **kwargs)
