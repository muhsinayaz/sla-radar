"""Where the time goes: waiting time before each step, measured from the log."""

from __future__ import annotations

import pandas as pd

from sla_radar.eventlog import ACTIVITY, CASE, TIME, EventLog


def step_waits(log: EventLog) -> pd.DataFrame:
    """Per activity: how long cases waited between the previous event and this one."""
    ev = log.events
    wait = (ev[TIME] - ev.groupby(CASE, sort=False)[TIME].shift(1)).dt.total_seconds() / 3600
    frame = pd.DataFrame({"activity": ev[ACTIVITY], "wait": wait}).dropna()
    out = frame.groupby("activity")["wait"].agg(
        events="size",
        median_hours="median",
        p90_hours=lambda s: s.quantile(0.9),
        total_hours="sum",
    )
    out["share_of_time"] = out["total_hours"] / out["total_hours"].sum()
    return out.sort_values("total_hours", ascending=False).reset_index()
