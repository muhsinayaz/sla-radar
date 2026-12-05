"""Command line interface."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from sla_radar import __version__
from sla_radar.evaluate import backtest, evaluate
from sla_radar.eventlog import EventLog, load_event_log
from sla_radar.model import SlaModel
from sla_radar.report import render_report
from sla_radar.simulate import simulate_log


def _add_log_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("log", help="event log CSV, one row per completed step")
    p.add_argument("--case-col", default="case_id", help="case id column (default: case_id)")
    p.add_argument("--activity-col", default="activity")
    p.add_argument("--time-col", default="timestamp")
    p.add_argument("--resource-col", default="resource")
    p.add_argument(
        "--end-activities",
        help="comma separated activities that finish a case (default: inferred from the log)",
    )
    p.add_argument(
        "--closed-after-days",
        type=float,
        help="also treat a case as finished when it had no event for this many days",
    )
    p.add_argument(
        "--snapshot", help="'now' for the log, e.g. 2026-03-01T09:00 (default: last event)"
    )


def _load(args: argparse.Namespace) -> EventLog:
    ends = [a.strip() for a in args.end_activities.split(",")] if args.end_activities else None
    log = load_event_log(
        args.log,
        case_col=args.case_col,
        activity_col=args.activity_col,
        time_col=args.time_col,
        resource_col=args.resource_col,
        end_activities=ends,
        snapshot=args.snapshot,
        closed_after_days=args.closed_after_days,
    )
    cases = log.cases
    print(
        f"{len(log.events):,} events, {len(cases):,} cases "
        f"({int(cases['complete'].sum()):,} finished, {int((~cases['complete']).sum()):,} open). "
        f"End activities: {', '.join(log.end_activities) or '(none)'}",
        file=sys.stderr,
    )
    if log.ignored_cols:
        print(
            f"Ignored identifier-like or constant columns: {', '.join(log.ignored_cols)}",
            file=sys.stderr,
        )
    return log


def _print_summary(ev: dict) -> None:
    rt, br, split = ev["remaining_time"], ev["breach"], ev["split"]
    print(
        f"Trained on {split['train_cases_used']} cases, "
        f"tested on {split['test_cases']} later cases "
        f"({split['dropped_cases']} running across the cutoff were left out)."
    )
    print(
        f"Remaining time  MAE {rt['mae_hours']:.1f} h  "
        f"(naive guess {rt['baseline_mae_hours']:.1f} h)"
    )
    print(f"Range p10-p90   holds {rt['p10_p90_coverage'] * 100:.0f}% of outcomes (target 80%)")
    if "roc_auc" in br:
        print(
            f"SLA breach      AUC {br['roc_auc']:.3f}  (naive guess {br['baseline_roc_auc']:.3f}), "
            f"Brier {br['brier']:.3f}  (naive {br['baseline_brier']:.3f})"
        )
    else:
        print("SLA breach      not scored: the test cases all fall on one side of the SLA")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="sla-radar",
        description="Predict remaining time and SLA breach risk for open workflow cases.",
    )
    parser.add_argument("--version", action="version", version=__version__)
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("simulate", help="write a synthetic event log to try the tool")
    p.add_argument("--out", default="log.csv")
    p.add_argument("--cases", type=int, default=3000)
    p.add_argument("--seed", type=int, default=7)

    p = sub.add_parser("evaluate", help="train on earlier cases, test on later ones")
    _add_log_args(p)
    p.add_argument("--sla-hours", type=float, required=True)
    p.add_argument("--test-share", type=float, default=0.25)
    p.add_argument("--json", help="also write the full metrics to this file")

    p = sub.add_parser("backtest", help="replay past moments and score the cases open then")
    _add_log_args(p)
    p.add_argument("--sla-hours", type=float, required=True)
    p.add_argument("--snapshots", type=int, default=8)
    p.add_argument("--json", help="also write the full result to this file")

    p = sub.add_parser("train", help="fit on all finished cases and save the model")
    _add_log_args(p)
    p.add_argument("--sla-hours", type=float, required=True)
    p.add_argument("--model", default="sla-model.joblib")

    p = sub.add_parser("predict", help="score the open cases with a saved model")
    _add_log_args(p)
    p.add_argument("--model", default="sla-model.joblib")
    p.add_argument("--out", default="predictions.csv")

    p = sub.add_parser("report", help="evaluate, train, predict and write an HTML report")
    _add_log_args(p)
    p.add_argument("--sla-hours", type=float, required=True)
    p.add_argument("--out", default="sla-report.html")
    p.add_argument("--title", default="SLA radar")
    p.add_argument("--skip-evaluation", action="store_true")

    args = parser.parse_args(argv)
    try:
        return _run(args)
    except (ValueError, FileNotFoundError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


def _run(args: argparse.Namespace) -> int:
    if args.command == "simulate":
        log = simulate_log(n_cases=args.cases, seed=args.seed)
        log.to_csv(args.out, index=False)
        print(f"Wrote {len(log):,} events for {log['case_id'].nunique():,} cases to {args.out}")
        return 0

    log = _load(args)
    if args.command == "evaluate":
        ev = evaluate(log, args.sla_hours, test_share=args.test_share)
        _print_summary(ev)
        if args.json:
            Path(args.json).write_text(json.dumps(ev, indent=2), encoding="utf-8")
    elif args.command == "backtest":
        bt = backtest(log, args.sla_hours, snapshots=args.snapshots)
        print(
            f"Replayed {len(bt['snapshots'])} past moments, {bt['open_cases_scored']} open cases."
        )
        print(
            f"Remaining time  MAE {bt['mae_hours']:.1f} h, range holds "
            f"{bt['p10_p90_coverage'] * 100:.0f}% (target 80%)"
        )
        print(
            f"SLA breach      predicted {bt['mean_predicted_risk'] * 100:.0f}% on average, "
            f"{bt['actual_breach_rate'] * 100:.0f}% happened"
            + (f", AUC {bt['roc_auc']:.3f}" if "roc_auc" in bt else "")
        )
        print(
            f"Flagged at 50%  {bt['flagged']} cases, {bt['flagged_that_breached']} of them "
            f"breached; {bt['breached_that_were_flagged']} of {bt['breached']} breaches caught"
        )
        if args.json:
            Path(args.json).write_text(json.dumps(bt, indent=2), encoding="utf-8")
    elif args.command == "train":
        model = SlaModel(sla_hours=args.sla_hours).fit(log)
        model.save(args.model)
        print(f"Trained on {model.n_training_cases:,} finished cases, saved to {args.model}")
    elif args.command == "predict":
        open_cases = SlaModel.load(args.model).predict_open(log)
        open_cases.to_csv(args.out, index=False, float_format="%.2f")
        risky = int((open_cases["breach_probability"] >= 0.5).sum())
        print(
            f"Scored {len(open_cases):,} open cases ({risky} at 50% risk or more), wrote {args.out}"
        )
    elif args.command == "report":
        ev = None if args.skip_evaluation else evaluate(log, args.sla_hours)
        if ev:
            _print_summary(ev)
        model = SlaModel(sla_hours=args.sla_hours).fit(log)
        html = render_report(log, model.predict_open(log), ev, args.sla_hours, title=args.title)
        Path(args.out).write_text(html, encoding="utf-8")
        print(f"Wrote {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
