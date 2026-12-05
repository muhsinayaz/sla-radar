"""Honest evaluation: train on the past, test on the future, compare with a naive guess."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance
from sklearn.metrics import brier_score_loss, roc_auc_score

from sla_radar.eventlog import CASE, TIME, EventLog, prepare_event_log
from sla_radar.features import build_training_rows
from sla_radar.model import SlaModel, weighted_quantile


def temporal_split(log: EventLog, test_share: float = 0.25) -> tuple[pd.Index, pd.Index, dict]:
    """Split finished cases by time.

    Training cases *ended* before the cutoff and test cases *started* after it, so the
    model never sees anything that was still in the future at the cutoff. Cases that
    were running across the cutoff are left out of both sets.
    """
    cases = log.cases[log.cases["complete"]]
    if len(cases) < 50:
        raise ValueError(f"Need at least 50 finished cases to evaluate, found {len(cases)}")
    cutoff = cases["start"].quantile(1 - test_share)
    train = cases.index[cases["last_event"] <= cutoff]
    test = cases.index[cases["start"] > cutoff]
    info = {
        "cutoff": str(cutoff.floor("s")),
        "train_cases": len(train),
        "test_cases": len(test),
        "dropped_cases": len(cases) - len(train) - len(test),
    }
    if len(train) == 0 or len(test) == 0:
        raise ValueError("Temporal split left the training or the test set empty")
    return train, test, info


def _stage(prefix_len: pd.Series) -> pd.Series:
    return prefix_len.clip(upper=4).map({1: "1 step", 2: "2 steps", 3: "3 steps", 4: "4+ steps"})


def evaluate(log: EventLog, sla_hours: float, test_share: float = 0.25, seed: int = 0) -> dict:
    """Fit on the earlier cases, score the later ones, and return the metrics."""
    train_ids, test_ids, info = temporal_split(log, test_share)
    model = SlaModel(sla_hours=sla_hours, seed=seed).fit(
        log, case_ids=train_ids, as_of=pd.Timestamp(info["cutoff"])
    )
    rows = build_training_rows(log, model.activities, seed=seed + 1, case_ids=test_ids)
    # Score the way the model is used: at arbitrary moments while a case is waiting,
    # each moment weighted by how long the wait lasted (see sla_radar.features).
    rows = rows[rows["idle_hours"] > 0].reset_index(drop=True)
    w = rows["weight"].to_numpy()
    info["train_cases_used"] = model.n_training_cases
    pred = model.predict_rows(rows)
    base = model.predict_baseline(rows)

    y = rows["remaining_hours"].to_numpy()
    breach = (rows["total_hours"] > sla_hours).to_numpy()
    err = np.abs(pred["remaining_p50"].to_numpy() - y)
    base_err = np.abs(base["remaining_p50"].to_numpy() - y)
    inside = (y >= pred["remaining_p10"].to_numpy()) & (y <= pred["remaining_p90"].to_numpy())

    result: dict = {
        "sla_hours": sla_hours,
        "split": info,
        "test_rows": int(len(rows)),
        "remaining_time": {
            "mae_hours": float(np.average(err, weights=w)),
            "baseline_mae_hours": float(np.average(base_err, weights=w)),
            "median_abs_error_hours": weighted_quantile(err, w, 0.5),
            "p10_p90_coverage": float(np.average(inside, weights=w)),
        },
    }
    stage = _stage(rows["prefix_len"])
    by_stage = pd.DataFrame({"stage": stage.values, "model": err, "baseline": base_err, "w": w})
    result["remaining_time"]["by_stage"] = [
        {
            "stage": s,
            "rows": int(len(g)),
            "mae_hours": float(np.average(g["model"], weights=g["w"])),
            "baseline_mae_hours": float(g["baseline"].mean()),
        }
        for s, g in by_stage.groupby("stage")
    ]

    p = pred["breach_probability"].to_numpy()
    breach_info: dict = {"breach_rate": float(np.average(breach, weights=w))}
    if breach.any() and not breach.all():
        flagged = p >= 0.5
        bp = base["breach_probability"].to_numpy()
        breach_info |= {
            "roc_auc": float(roc_auc_score(breach, p, sample_weight=w)),
            "baseline_roc_auc": float(roc_auc_score(breach, bp, sample_weight=w)),
            "brier": float(brier_score_loss(breach, p, sample_weight=w)),
            "baseline_brier": float(brier_score_loss(breach, bp, sample_weight=w)),
            "precision_at_50": (
                float(np.average(breach[flagged], weights=w[flagged])) if flagged.any() else None
            ),
            "recall_at_50": float(np.average(flagged[breach], weights=w[breach])),
        }
        # Early warning: only snapshots taken before the SLA has actually passed.
        early = rows["elapsed_hours"].to_numpy() <= sla_hours
        if breach[early].any() and not breach[early].all():
            breach_info["roc_auc_before_sla_passed"] = float(
                roc_auc_score(breach[early], p[early], sample_weight=w[early])
            )
        bins = pd.cut(p, [0, 0.1, 0.3, 0.5, 0.7, 0.9, 1.0], include_lowest=True)
        cal = pd.DataFrame({"bin": bins, "p": p, "y": breach, "w": w}).groupby("bin", observed=True)
        breach_info["calibration"] = [
            {
                "range": str(b),
                "rows": int(len(g)),
                "mean_predicted": float(np.average(g["p"], weights=g["w"])),
                "observed_rate": float(g["y"].mean()),
            }
            for b, g in cal
        ]
    result["breach"] = breach_info

    sample = rows.sample(min(len(rows), 2000), random_state=seed)
    imp = permutation_importance(
        model.regressors[0.5],
        model._matrix(sample),
        sample["remaining_hours"],
        scoring="neg_mean_absolute_error",
        n_repeats=3,
        random_state=seed,
    )
    order = np.argsort(imp.importances_mean)[::-1][:10]
    result["top_features"] = [
        {"feature": model.columns[i], "mae_increase_hours": float(imp.importances_mean[i])}
        for i in order
        if imp.importances_mean[i] > 0
    ]
    return result


def backtest(log: EventLog, sla_hours: float, snapshots: int = 8, seed: int = 0) -> dict:
    """Replay the log: stand at past moments, predict the open cases, check what happened.

    At each moment the log is cut off, a model is fitted on what was known then, and the
    cases open at that moment are scored. This is the closest test to real use. Cases
    that are still open at the end of the full log are skipped because their outcome is
    not known yet.
    """
    truth = log.cases
    done = truth[truth["complete"]]
    if len(done) < 100:
        raise ValueError(f"Need at least 100 finished cases to backtest, found {len(done)}")
    first = done["start"].quantile(0.5)
    last = log.snapshot - pd.Timedelta(hours=float(done["duration_hours"].quantile(0.9)))
    if last <= first:
        raise ValueError("The log is too short to backtest")
    # Uneven spacing so that the moments do not all fall on the same weekday and hour.
    rng = np.random.default_rng(seed)
    moments = [
        (first + (last - first) * float(u)).floor("s")
        for u in np.sort(rng.uniform(0, 1, snapshots))
    ]

    parts = []
    for moment in moments:
        past = prepare_event_log(
            log.events[log.events[TIME] <= moment],
            end_activities=log.end_activities or None,
            snapshot=moment,
            closed_after_days=(
                None if log.closed_after_hours is None else log.closed_after_hours / 24
            ),
        )
        pred = SlaModel(sla_hours=sla_hours, seed=seed).fit(past).predict_open(past)
        pred = pred[pred[CASE].isin(done.index)].copy()
        pred["snapshot"] = moment
        end = pred[CASE].map(truth["last_event"])
        pred["actual_remaining"] = (end - moment).dt.total_seconds() / 3600
        pred["breached"] = pred[CASE].map(truth["duration_hours"]) > sla_hours
        parts.append(pred)
    scored = pd.concat(parts, ignore_index=True)
    if scored.empty:
        raise ValueError("No open cases were found at the replayed moments")

    y, p = scored["breached"].to_numpy(), scored["breach_probability"].to_numpy()
    remaining = scored["actual_remaining"]
    inside = remaining.between(scored["remaining_p10"], scored["remaining_p90"])
    flagged = p >= 0.5
    result = {
        "sla_hours": sla_hours,
        "snapshots": [str(m) for m in moments],
        "open_cases_scored": int(len(scored)),
        "mae_hours": float((scored["remaining_p50"] - remaining).abs().mean()),
        "p10_p90_coverage": float(inside.mean()),
        "mean_predicted_risk": float(p.mean()),
        "actual_breach_rate": float(y.mean()),
        "flagged": int(flagged.sum()),
        "flagged_that_breached": int(y[flagged].sum()),
        "breached": int(y.sum()),
        "breached_that_were_flagged": int(flagged[y].sum()),
    }
    if y.any() and not y.all():
        result["roc_auc"] = float(roc_auc_score(y, p))
    return result
