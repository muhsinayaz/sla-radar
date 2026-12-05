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
    ignored_cols: list[str] = field(default_factory=list)
    closed_after_hours: float | None = None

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
        if self.closed_after_hours is not None:
            quiet = self.snapshot - cases["last_event"] >= pd.Timedelta(
                hours=self.closed_after_hours
            )
            cases["complete"] |= quiet
        hours = (cases["last_event"] - cases["start"]).dt.total_seconds() / 3600
        cases["duration_hours"] = hours.where(cases["complete"])
        return cases


def infer_end_activities(events: pd.DataFrame, min_share: float = 0.95) -> tuple[str, ...]:
    """Activities that are (almost) never followed by another event in their case."""
    is_last = ~events.duplicated(CASE, keep="last")
    share = is_last.groupby(events[ACTIVITY]).mean()
    return tuple(sorted(share[share >= min_share].index))


def _is_uninformative(col: pd.Series, n_cases: int) -> bool:
    """Text columns that are identifiers (nearly one value per case) or constant."""
    distinct = col.nunique(dropna=True)
    if distinct <= 1:
        return True
    return not pd.api.types.is_numeric_dtype(col) and distinct > 0.5 * n_cases


def prepare_event_log(
    df: pd.DataFrame,
    *,
    case_col: str = CASE,
    activity_col: str = ACTIVITY,
    time_col: str = TIME,
    resource_col: str | None = RESOURCE,
    end_activities: tuple[str, ...] | list[str] | None = None,
    snapshot: str | pd.Timestamp | None = None,
    closed_after_days: float | None = None,
) -> EventLog:
    """Rename columns to the standard names, validate, sort and wrap in an EventLog.

    A case is finished at its first end activity; later events of that case are
    dropped. With
    ``closed_after_days`` a case with no event for that many days before the snapshot
    also counts as finished, for processes that have no clear final step.
    """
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
    df_latest = events[TIME].max()

    if end_activities:
        ends = tuple(end_activities)
        unknown = set(ends) - set(events[ACTIVITY])
        if unknown:
            raise ValueError(f"End activities not found in the log: {sorted(unknown)}")
    else:
        ends = infer_end_activities(events)
        if not ends and closed_after_days is None:
            raise ValueError(
                "Could not infer which activities end a case; pass --end-activities, or "
                "--closed-after-days to treat cases with no recent event as finished"
            )

    if ends:
        # A case is over at its first end activity; whatever is logged after it
        # (late bookkeeping, closing of leftover tasks) is not part of the lead time.
        is_end = events[ACTIVITY].isin(ends)
        ended_before = is_end.groupby(events[CASE], sort=False).cumsum() - is_end
        events = events[ended_before == 0].reset_index(drop=True)

    snap = pd.Timestamp(snapshot) if snapshot is not None else df_latest
    if snap < df_latest:
        raise ValueError("Snapshot time is earlier than the latest event in the log")
    attrs = [c for c in events.columns if c not in (CASE, ACTIVITY, TIME, RESOURCE)]
    ignored = [c for c in attrs if _is_uninformative(events[c], events[CASE].nunique())]
    if ignored:
        events = events.drop(columns=ignored)
        attrs = [c for c in attrs if c not in ignored]
    return EventLog(
        events=events,
        end_activities=ends,
        snapshot=snap,
        attribute_cols=attrs,
        ignored_cols=ignored,
        closed_after_hours=None if closed_after_days is None else closed_after_days * 24,
    )


def load_event_log(path: str | Path, **kwargs) -> EventLog:
    """Read a CSV or XES (``.xes``, ``.xes.gz``) event log.

    Keyword arguments are passed to :func:`prepare_event_log`.
    """
    name = str(path).lower()
    if name.endswith((".xes", ".xes.gz")):
        from sla_radar.xes import read_xes

        return prepare_event_log(read_xes(path), **kwargs)
    return prepare_event_log(pd.read_csv(path), **kwargs)
