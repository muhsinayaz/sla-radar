"""The prediction model: remaining time (with a range) and SLA breach probability."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor

from sla_radar.eventlog import CASE, EventLog
from sla_radar.features import (
    build_open_rows,
    build_training_rows,
    feature_columns,
    top_activities,
)

QUANTILES = (0.1, 0.5, 0.9)
MAX_CATEGORIES = 100
MIN_COHORT = 100
OTHER = "(other)"


def weighted_quantile(values, weights, q: float) -> float:
    """Quantile of ``values`` where each value counts in proportion to its weight."""
    values, weights = np.asarray(values, dtype=float), np.asarray(weights, dtype=float)
    order = np.argsort(values)
    cum = np.cumsum(weights[order])
    return float(
        values[order][np.searchsorted(cum, q * cum[-1], side="left").clip(0, len(values) - 1)]
    )


@dataclass
class SlaModel:
    """Gradient boosted trees over case snapshots.

    Three quantile regressors give a low, middle and high estimate of the remaining
    hours. A separate classifier gives the probability that the whole case ends up
    longer than ``sla_hours``.
    """

    sla_hours: float
    seed: int = 0
    max_iter: int = 200
    activities: list[str] = field(default_factory=list)
    columns: list[str] = field(default_factory=list)
    categories: dict[str, list[str]] = field(default_factory=dict)
    regressors: dict[float, HistGradientBoostingRegressor] = field(default_factory=dict)
    classifier: HistGradientBoostingClassifier | None = None
    constant_breach: float | None = None
    baseline_remaining: dict[str, float] = field(default_factory=dict)
    baseline_breach: dict[str, float] = field(default_factory=dict)
    baseline_default: tuple[float, float] = (0.0, 0.0)
    n_training_cases: int = 0
    interval_margin: float = 0.0
    training_horizon_hours: float = 0.0

    # -- fitting ---------------------------------------------------------------

    def fit(
        self,
        log: EventLog,
        case_ids: pd.Index | None = None,
        as_of: pd.Timestamp | None = None,
    ) -> SlaModel:
        """Fit on the finished cases of ``log`` (optionally only ``case_ids``).

        ``as_of`` is the moment the model is trained at, by default the log's snapshot.
        """
        case_ids = self._settled_cohort(log, case_ids, as_of or log.snapshot)
        self.activities = top_activities(log)
        rows = build_training_rows(log, self.activities, seed=self.seed, case_ids=case_ids)
        if rows.empty:
            raise ValueError("No finished cases to learn from")
        self.n_training_cases = rows[CASE].nunique()
        self.columns = feature_columns(rows)
        self.categories = {}
        for col in self.columns:
            if not pd.api.types.is_numeric_dtype(rows[col]):
                top = rows[col].astype(str).value_counts().index[:MAX_CATEGORIES]
                self.categories[col] = sorted(top) + [OTHER]

        X = self._matrix(rows)
        y = rows["remaining_hours"].to_numpy()
        breach = (rows["total_hours"] > self.sla_hours).to_numpy()
        w = rows["weight"].to_numpy()

        common = dict(
            max_iter=self.max_iter,
            learning_rate=0.08,
            min_samples_leaf=20,
            categorical_features="from_dtype",
            early_stopping=False,
            random_state=self.seed,
        )
        self.regressors = {
            q: HistGradientBoostingRegressor(loss="quantile", quantile=q, **common).fit(
                X, y, sample_weight=w
            )
            for q in QUANTILES
        }
        self.interval_margin = self._conformal_margin(X, y, w, rows[CASE], common)
        if breach.all() or not breach.any():
            self.classifier, self.constant_breach = None, float(breach.mean())
        else:
            self.classifier = HistGradientBoostingClassifier(**common).fit(
                X, breach, sample_weight=w
            )
            self.constant_breach = None

        # Naive reference: what you would guess knowing only the current activity.
        ref = pd.DataFrame(
            {
                "activity": rows["current_activity"].to_numpy(),
                "total_remaining": y + rows["idle_hours"].to_numpy(),
                "breach": breach,
                "w": w,
            }
        )
        by_activity = ref.groupby("activity")
        self.baseline_remaining = by_activity.apply(
            lambda g: weighted_quantile(g["total_remaining"], g["w"], 0.5), include_groups=False
        ).to_dict()
        self.baseline_breach = by_activity.apply(
            lambda g: float(np.average(g["breach"], weights=g["w"])), include_groups=False
        ).to_dict()
        self.baseline_default = (
            weighted_quantile(ref["total_remaining"], w, 0.5),
            float(np.average(breach, weights=w)),
        )
        return self

    def _settled_cohort(
        self, log: EventLog, case_ids: pd.Index | None, as_of: pd.Timestamp
    ) -> pd.Index:
        """Finished cases that started long enough ago for slow ones to have finished too.

        Among recently started cases only the quick ones are finished. Training on
        all finished cases therefore over-represents quick cases and makes the model
        optimistic. The cohort is limited to cases that started at least one horizon
        before ``as_of``, where the horizon is the duration that 95% of finished cases
        stay under. If that leaves too little data, all finished cases are used.
        """
        cases = log.cases
        done = cases[cases["complete"] & (cases["last_event"] <= as_of)]
        if case_ids is not None:
            done = done.loc[done.index.intersection(case_ids)]
        self.training_horizon_hours = 0.0
        if len(done) < 2 * MIN_COHORT:
            return done.index
        horizon = float(done["duration_hours"].quantile(0.95))
        settled = done[done["start"] <= as_of - pd.Timedelta(hours=horizon)]
        if len(settled) < max(MIN_COHORT, 0.3 * len(done)):
            return done.index
        self.training_horizon_hours = horizon
        return settled.index

    def _conformal_margin(self, X, y, w, case_of_row: pd.Series, params: dict) -> float:
        """How much to widen the p10-p90 range so that it holds about 80% of outcomes.

        Quantile models tend to be too narrow on new data. Following conformalized
        quantile regression, a quarter of the cases is held out, the range is fitted on
        the rest, and the margin is the amount by which held-out outcomes miss it.
        """
        case_ids = case_of_row.unique()
        if len(case_ids) < 80:
            return 0.0
        rng = np.random.default_rng(self.seed)
        held = set(rng.choice(case_ids, size=len(case_ids) // 4, replace=False))
        cal = case_of_row.isin(held).to_numpy()
        lo, hi = (
            HistGradientBoostingRegressor(loss="quantile", quantile=q, **params)
            .fit(X[~cal], y[~cal])
            .predict(X[cal])
            for q in (QUANTILES[0], QUANTILES[-1])
        )
        miss = np.maximum(lo - y[cal], y[cal] - hi)
        target = QUANTILES[-1] - QUANTILES[0]
        level = min(1.0, target * (1 + 1 / len(miss)))
        return weighted_quantile(miss, w[cal], level)

    def _matrix(self, rows: pd.DataFrame) -> pd.DataFrame:
        X = pd.DataFrame(index=rows.index)
        for col in self.columns:
            if col in self.categories:
                cats = self.categories[col]
                values = rows[col].astype(str)
                values = values.where(values.isin(cats), OTHER)
                X[col] = pd.Categorical(values, categories=cats)
            elif col in rows.columns:
                X[col] = pd.to_numeric(rows[col], errors="coerce")
            else:
                X[col] = np.nan
        return X

    # -- predicting ------------------------------------------------------------

    def predict_rows(self, rows: pd.DataFrame) -> pd.DataFrame:
        """Predictions for snapshot rows built by :mod:`sla_radar.features`."""
        X = self._matrix(rows)
        raw = np.column_stack([self.regressors[q].predict(X) for q in QUANTILES])
        # Separately trained quantile models can cross; sorting restores the order.
        raw = np.sort(raw, axis=1)
        raw[:, 0] = np.minimum(raw[:, 0] - self.interval_margin, raw[:, 1])
        raw[:, 2] = np.maximum(raw[:, 2] + self.interval_margin, raw[:, 1])
        raw = np.clip(raw, 0, None)
        if self.classifier is not None:
            proba = self.classifier.predict_proba(X)[:, 1]
        else:
            proba = np.full(len(rows), self.constant_breach)
        elapsed = rows["elapsed_hours"].to_numpy()
        proba = np.where(elapsed > self.sla_hours, 1.0, proba)
        return pd.DataFrame(
            {
                "remaining_p10": raw[:, 0],
                "remaining_p50": raw[:, 1],
                "remaining_p90": raw[:, 2],
                "breach_probability": proba,
            },
            index=rows.index,
        )

    def predict_baseline(self, rows: pd.DataFrame) -> pd.DataFrame:
        """The naive reference: typical time from the current step to the end, minus the
        time already waited, and the breach rate per activity."""
        act = rows["current_activity"]
        remaining = act.map(self.baseline_remaining).fillna(self.baseline_default[0])
        remaining = (remaining - rows["idle_hours"]).clip(lower=0)
        proba = act.map(self.baseline_breach).fillna(self.baseline_default[1])
        return pd.DataFrame({"remaining_p50": remaining, "breach_probability": proba})

    def predict_open(self, log: EventLog) -> pd.DataFrame:
        """Score every open case in the log as of the log's snapshot time."""
        rows = build_open_rows(log, self.activities)
        cols = [
            CASE,
            "current_activity",
            "current_resource",
            "elapsed_hours",
            "idle_hours",
            "remaining_p10",
            "remaining_p50",
            "remaining_p90",
            "breach_probability",
            "sla_hours_left",
            "expected_finish",
        ]
        if rows.empty:
            return pd.DataFrame(columns=cols)
        out = pd.concat([rows, self.predict_rows(rows)], axis=1)
        out["sla_hours_left"] = self.sla_hours - out["elapsed_hours"]
        out["expected_finish"] = (
            out["snapshot_time"] + pd.to_timedelta(out["remaining_p50"], unit="h")
        ).dt.floor("min")
        out = out.sort_values(["breach_probability", "elapsed_hours"], ascending=False)
        return out[cols].reset_index(drop=True)

    # -- persistence -----------------------------------------------------------

    def save(self, path: str | Path) -> None:
        joblib.dump(self, path)

    @staticmethod
    def load(path: str | Path) -> SlaModel:
        """Load a model saved with :meth:`save`. Only load files you created yourself:
        the format is pickle-based and can run code when opened."""
        model = joblib.load(path)
        if not isinstance(model, SlaModel):
            raise TypeError(f"{path} does not contain an SlaModel")
        return model
