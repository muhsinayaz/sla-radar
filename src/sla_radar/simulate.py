"""Synthetic event log for a fictional training request approval workflow.

The generator exists so the tool can be tried and tested without real data. It plants
effects a model should be able to find: reviewers with different speeds, a month-end
slowdown in finance, a longer route for expensive requests, rework loops and busy weeks.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

DEPARTMENTS = ["Operations", "Sales", "Finance", "IT", "Customer Service"]
TRAINING_TYPES = ["Online course", "Classroom", "Conference", "Certification"]
END_ACTIVITIES = ("Enrollment confirmed", "Request rejected")

# Each department has two reviewing managers; the multiplier scales their review time.
MANAGERS = {
    "Operations": [("mgr_ops_1", 0.7), ("mgr_ops_2", 1.9)],
    "Sales": [("mgr_sales_1", 1.0), ("mgr_sales_2", 1.2)],
    "Finance": [("mgr_fin_1", 0.8), ("mgr_fin_2", 1.0)],
    "IT": [("mgr_it_1", 0.6), ("mgr_it_2", 2.4)],
    "Customer Service": [("mgr_cs_1", 1.1), ("mgr_cs_2", 1.4)],
}
COST_RANGE = {
    "Online course": (50, 600),
    "Classroom": (300, 2500),
    "Conference": (800, 7000),
    "Certification": (400, 9000),
}
BUDGET_CHECK_ABOVE = 1000
DIRECTOR_ABOVE = 5000


def _skip_weekend(ts: pd.Timestamp) -> pd.Timestamp:
    """Nothing is completed at the weekend: move such a timestamp to Monday."""
    if ts.weekday() >= 5:
        return ts + pd.Timedelta(days=7 - ts.weekday())
    return ts


def _wait(rng: np.random.Generator, median_hours: float, factor: float = 1.0) -> pd.Timedelta:
    hours = float(rng.lognormal(mean=np.log(median_hours), sigma=0.6)) * factor
    return pd.Timedelta(hours=hours)


def simulate_log(
    n_cases: int = 3000,
    start: str = "2025-01-06",
    days: int = 420,
    seed: int = 7,
    snapshot: str | None = None,
) -> pd.DataFrame:
    """Return an event log with one row per completed step.

    Columns: case_id, activity, timestamp, resource, department, training_type, cost.
    Events after ``snapshot`` are dropped, which leaves the most recent cases open.
    By default the snapshot is the end of the arrival window.
    """
    rng = np.random.default_rng(seed)
    t0 = pd.Timestamp(start)

    # Busy weeks: more arrivals and slower handling (think budget season).
    day = np.arange(days)
    intensity = 1.0 + 0.8 * np.exp(-(((day % 182) - 30) ** 2) / (2 * 14**2))
    weekday = (t0.weekday() + day) % 7
    intensity = np.where(weekday >= 5, 0.0, intensity)
    arrival_day = rng.choice(day, size=n_cases, p=intensity / intensity.sum())
    arrival_day.sort()

    rows: list[tuple] = []
    for i, d in enumerate(arrival_day):
        case_id = f"TR-{i + 1:05d}"
        dept = DEPARTMENTS[rng.integers(len(DEPARTMENTS))]
        ttype = TRAINING_TYPES[rng.choice(len(TRAINING_TYPES), p=[0.45, 0.25, 0.15, 0.15])]
        lo, hi = COST_RANGE[ttype]
        cost = int(round(float(np.exp(rng.uniform(np.log(lo), np.log(hi)))), -1))
        manager, speed = MANAGERS[dept][rng.integers(2)]
        load = float(intensity[d])
        attrs = (dept, ttype, cost)

        ts = t0 + pd.Timedelta(days=int(d), hours=float(rng.uniform(8, 18)))
        requester = f"emp_{rng.integers(1, 400):03d}"
        rows.append((case_id, "Request submitted", ts, requester, *attrs))

        rejected = False
        for loop in range(4):
            ts = _skip_weekend(ts + _wait(rng, 14, speed * load))
            p_reject = 0.07
            p_rework = (0.28 if ttype in ("Conference", "Certification") else 0.12) / (loop + 1)
            u = rng.random()
            if u < p_reject:
                rows.append((case_id, "Request rejected", ts, manager, *attrs))
                rejected = True
                break
            if u < p_reject + p_rework and loop < 3:
                rows.append((case_id, "Changes requested", ts, manager, *attrs))
                ts = _skip_weekend(ts + _wait(rng, 26))
                rows.append((case_id, "Request revised", ts, requester, *attrs))
                continue
            rows.append((case_id, "Manager approved", ts, manager, *attrs))
            break
        if rejected:
            continue

        if cost > BUDGET_CHECK_ABOVE:
            # Finance is slow during month-end close.
            closing = 3.0 if ts.day >= 24 else 1.0
            ts = _skip_weekend(ts + _wait(rng, 12, closing * load))
            rows.append((case_id, "Budget confirmed", ts, f"fin_{rng.integers(1, 4)}", *attrs))
        if cost > DIRECTOR_ABOVE:
            ts = _skip_weekend(ts + _wait(rng, 40))
            rows.append((case_id, "Director approved", ts, "director_1", *attrs))
        ts = _skip_weekend(ts + _wait(rng, 9, load))
        rows.append((case_id, "Enrollment confirmed", ts, f"hr_{rng.integers(1, 3)}", *attrs))

    log = pd.DataFrame(
        rows,
        columns=[
            "case_id",
            "activity",
            "timestamp",
            "resource",
            "department",
            "training_type",
            "cost",
        ],
    )
    cut = pd.Timestamp(snapshot) if snapshot else t0 + pd.Timedelta(days=days)
    log = log[log["timestamp"] <= cut]
    log["timestamp"] = log["timestamp"].dt.floor("s")
    return log.sort_values(["timestamp", "case_id"]).reset_index(drop=True)
