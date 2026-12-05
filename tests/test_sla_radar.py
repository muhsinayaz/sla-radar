import numpy as np
import pandas as pd
import pytest

from sla_radar.bottlenecks import step_waits
from sla_radar.cli import main
from sla_radar.evaluate import backtest, evaluate, temporal_split
from sla_radar.eventlog import infer_end_activities, prepare_event_log
from sla_radar.features import build_open_rows, build_training_rows, top_activities
from sla_radar.model import SlaModel
from sla_radar.simulate import END_ACTIVITIES, simulate_log

SLA = 96


@pytest.fixture(scope="module")
def raw():
    return simulate_log(n_cases=900, days=200, seed=3)


@pytest.fixture(scope="module")
def log(raw):
    return prepare_event_log(raw)


def tiny_log():
    rows = [
        ("A", "Start", "2026-01-05 09:00"),
        ("A", "Review", "2026-01-05 15:00"),
        ("A", "Done", "2026-01-06 09:00"),
        ("B", "Start", "2026-01-05 10:00"),
        ("B", "Review", "2026-01-06 10:00"),
        ("B", "Review", "2026-01-07 10:00"),
        ("B", "Done", "2026-01-07 12:00"),
        ("C", "Start", "2026-01-07 08:00"),
        ("C", "Review", "2026-01-07 11:00"),
    ]
    return pd.DataFrame(rows, columns=["case_id", "activity", "timestamp"])


def test_simulator_is_deterministic_and_leaves_open_cases(raw, log):
    assert raw.equals(simulate_log(n_cases=900, days=200, seed=3))
    cases = log.cases
    assert 0 < (~cases["complete"]).sum() < len(cases) * 0.1
    assert not (raw["timestamp"].dt.day_of_week >= 5)[raw["activity"] != "Request submitted"].any()


def test_end_activities_are_inferred(raw):
    events = prepare_event_log(raw, end_activities=END_ACTIVITIES).events
    assert infer_end_activities(events) == tuple(sorted(END_ACTIVITIES))


def test_prepare_rejects_bad_input():
    df = tiny_log()
    with pytest.raises(ValueError, match="missing column"):
        prepare_event_log(df.drop(columns="activity"))
    bad = df.copy()
    bad.loc[2, "timestamp"] = "not a date"
    with pytest.raises(ValueError, match="unreadable timestamp"):
        prepare_event_log(bad)
    with pytest.raises(ValueError, match="not found"):
        prepare_event_log(df, end_activities=["Closed"])
    with pytest.raises(ValueError, match="earlier than"):
        prepare_event_log(df, snapshot="2026-01-01")


def test_custom_column_names_and_unsorted_input():
    df = tiny_log().rename(columns={"case_id": "ticket", "timestamp": "when"}).iloc[::-1]
    log = prepare_event_log(df, case_col="ticket", time_col="when")
    assert log.end_activities == ("Done",)
    assert list(log.cases.index) == ["A", "B", "C"]
    assert log.cases.loc["A", "duration_hours"] == 24
    assert not log.cases.loc["C", "complete"]


def test_training_rows_on_a_log_small_enough_to_check_by_hand():
    log = prepare_event_log(tiny_log())
    rows = build_training_rows(log, seed=0)
    at_event = rows[rows["idle_hours"] == 0].set_index(["case_id", "prefix_len"])
    # A: Start 09:00, Review 15:00, Done next day 09:00.
    assert at_event.loc[("A", 1), "remaining_hours"] == 24
    assert at_event.loc[("A", 2), "remaining_hours"] == 18
    assert at_event.loc[("A", 2), "elapsed_hours"] == 6
    assert ("A", 3) not in at_event.index  # nothing left to predict at the final event
    # B repeats Review once.
    assert at_event.loc[("B", 3), "repeat_count"] == 1
    assert at_event.loc[("B", 3), "n::Review"] == 2
    assert at_event.loc[("B", 3), "previous_activity"] == "Review"
    # At B's start (5 Jan 10:00) A and B are open; C has not started.
    assert at_event.loc[("B", 1), "open_cases"] == 2
    assert "C" not in rows["case_id"].values  # open cases have no target

    waiting = rows[rows["idle_hours"] > 0]
    assert len(waiting) > 0
    total = waiting["elapsed_hours"] + waiting["remaining_hours"]
    assert np.allclose(total, waiting["total_hours"], atol=1e-3)
    assert (waiting["remaining_hours"] >= 0).all()


def test_open_rows_are_taken_at_the_snapshot():
    log = prepare_event_log(tiny_log(), snapshot="2026-01-08 11:00")
    rows = build_open_rows(log, top_activities(log))
    assert list(rows["case_id"]) == ["C"]
    assert rows.loc[0, "idle_hours"] == 24
    assert rows.loc[0, "elapsed_hours"] == 27
    assert rows.loc[0, "open_cases"] == 1


def test_temporal_split_has_no_overlap_in_time(log):
    train, test, info = temporal_split(log)
    cases = log.cases
    assert cases.loc[train, "last_event"].max() <= cases.loc[test, "start"].min()
    assert len(train.intersection(test)) == 0
    assert (
        info["train_cases"] + info["test_cases"] + info["dropped_cases"] == cases["complete"].sum()
    )


def test_model_beats_the_naive_guess_on_later_cases(log):
    ev = evaluate(log, SLA)
    rt, br = ev["remaining_time"], ev["breach"]
    assert rt["mae_hours"] < 0.85 * rt["baseline_mae_hours"]
    assert 0.7 <= rt["p10_p90_coverage"] <= 0.9
    assert br["roc_auc"] > br["baseline_roc_auc"] + 0.1
    assert br["brier"] < br["baseline_brier"]
    assert ev["top_features"]


def test_backtest_replays_past_moments_without_optimism(log):
    bt = backtest(log, SLA, snapshots=4)
    assert bt["open_cases_scored"] > 20
    assert bt["roc_auc"] > 0.8
    # Predicted and observed breach rates must agree roughly: this is the check that
    # fails when waiting rows are not weighted by the length of the wait.
    assert abs(bt["mean_predicted_risk"] - bt["actual_breach_rate"]) < 0.12


def test_training_weights_follow_wait_length():
    rows = build_training_rows(prepare_event_log(tiny_log()), seed=0)
    waiting = rows[rows["idle_hours"] > 0].set_index(["case_id", "prefix_len"])
    # A waits 6 h after Start and 18 h after Review.
    assert waiting.loc[("A", 2), "weight"] == pytest.approx(3 * waiting.loc[("A", 1), "weight"])
    assert rows["weight"].mean() == pytest.approx(1)


def test_predictions_are_well_formed_and_survive_a_save(log, tmp_path):
    model = SlaModel(sla_hours=SLA).fit(log)
    pred = model.predict_open(log)
    assert len(pred) == (~log.cases["complete"]).sum()
    assert (pred["remaining_p10"] <= pred["remaining_p50"]).all()
    assert (pred["remaining_p50"] <= pred["remaining_p90"]).all()
    assert (pred["remaining_p10"] >= 0).all()
    assert pred["breach_probability"].between(0, 1).all()
    assert (pred.loc[pred["sla_hours_left"] < 0, "breach_probability"] == 1).all()
    assert pred["breach_probability"].is_monotonic_decreasing

    model.save(tmp_path / "m.joblib")
    again = SlaModel.load(tmp_path / "m.joblib").predict_open(log)
    pd.testing.assert_frame_equal(pred, again)


def test_unseen_values_at_prediction_time_do_not_break(log, raw):
    model = SlaModel(sla_hours=SLA).fit(log)
    new = pd.DataFrame(
        {
            "case_id": ["NEW-1", "NEW-1"],
            "activity": ["Request submitted", "Legal review"],
            "timestamp": [raw["timestamp"].max(), raw["timestamp"].max()],
            "resource": ["someone_new", "legal_1"],
            "department": ["Legal", "Legal"],
            "training_type": ["Workshop", "Workshop"],
            "cost": [None, None],
        }
    )
    extended = prepare_event_log(pd.concat([raw, new]), end_activities=END_ACTIVITIES)
    pred = model.predict_open(extended).set_index("case_id")
    assert np.isfinite(
        pred.loc["NEW-1", ["remaining_p50", "breach_probability"]].astype(float)
    ).all()


def test_step_waits_shares_sum_to_one(log):
    waits = step_waits(log)
    assert waits["share_of_time"].sum() == pytest.approx(1)
    assert "Request submitted" not in waits["activity"].values  # first step has no wait


def test_cli_end_to_end(tmp_path, capsys):
    csv, model, out, html = (tmp_path / n for n in ("log.csv", "m.joblib", "p.csv", "r.html"))
    assert main(["simulate", "--out", str(csv), "--cases", "600"]) == 0
    assert main(["train", str(csv), "--sla-hours", "96", "--model", str(model)]) == 0
    assert main(["predict", str(csv), "--model", str(model), "--out", str(out)]) == 0
    assert len(pd.read_csv(out)) > 0
    assert main(["report", str(csv), "--sla-hours", "96", "--out", str(html)]) == 0
    text = html.read_text(encoding="utf-8")
    assert "Open cases, highest risk first" in text and "TR-" in text
    assert "naive guess" in capsys.readouterr().out
    assert main(["evaluate", str(tmp_path / "missing.csv"), "--sla-hours", "96"]) == 2


def test_report_escapes_log_content(log):
    from sla_radar.report import render_report

    open_cases = SlaModel(sla_hours=SLA).fit(log).predict_open(log)
    open_cases.loc[0, "current_activity"] = "<script>alert(1)</script>"
    html = render_report(log, open_cases, None, SLA)
    assert "<script>alert(1)</script>" not in html
    assert "&lt;script&gt;" in html


def test_cases_without_a_final_step_can_close_by_inactivity():
    df = tiny_log()
    df = df[df["activity"] != "Done"]  # no end activity left
    with pytest.raises(ValueError, match="closed-after-days"):
        prepare_event_log(df)
    log = prepare_event_log(df, closed_after_days=1, snapshot="2026-01-08 09:00")
    cases = log.cases
    # A's last event is 5 Jan, B's 7 Jan 10:00 (not yet a day ago), C's 7 Jan 11:00.
    assert list(cases["complete"]) == [True, False, False]


def test_identifier_and_constant_columns_are_ignored():
    df = tiny_log()
    df["ticket_ref"] = df["case_id"] + "-" + df.index.astype(str)
    df["system"] = "erp"
    df["amount"] = df["case_id"].map({"A": 10, "B": 20, "C": 30})
    log = prepare_event_log(df)
    assert set(log.ignored_cols) == {"ticket_ref", "system"}
    assert log.attribute_cols == ["amount"]


def test_xes_reader(tmp_path):
    from sla_radar.xes import read_xes

    xes = """<?xml version="1.0" encoding="UTF-8"?>
<log xmlns="http://www.xes-standard.org/">
  <trace>
    <string key="concept:name" value="c1"/><float key="Amount" value="12.5"/>
    <event><string key="concept:name" value="Start"/><string key="org:resource" value="ann"/>
      <date key="time:timestamp" value="2026-01-05T09:00:00.000+01:00"/></event>
    <event><string key="concept:name" value="Done"/>
      <date key="time:timestamp" value="2026-01-06T09:00:00.000+01:00"/></event>
  </trace>
  <trace>
    <string key="concept:name" value="c2"/><float key="Amount" value="40"/>
    <event><string key="concept:name" value="Start"/>
      <date key="time:timestamp" value="2026-01-07T09:00:00.000+01:00"/></event>
  </trace>
</log>"""
    path = tmp_path / "log.xes"
    path.write_text(xes, encoding="utf-8")
    df = read_xes(path)
    assert list(df["case_id"]) == ["c1", "c1", "c2"]
    assert df.loc[0, "resource"] == "ann"
    assert df["case:Amount"].tolist() == [12.5, 12.5, 40.0]
    from sla_radar.eventlog import load_event_log

    log = load_event_log(path, end_activities=["Done"])
    assert log.cases.loc["c1", "duration_hours"] == 24
    assert log.events["timestamp"].iloc[0] == pd.Timestamp("2026-01-05 08:00")


def test_events_after_the_first_end_activity_are_dropped():
    df = tiny_log()
    late = pd.DataFrame(
        [("A", "Archive", "2026-01-09 09:00")], columns=["case_id", "activity", "timestamp"]
    )
    log = prepare_event_log(pd.concat([df, late]), end_activities=["Done"])
    assert log.cases.loc["A", "last_activity"] == "Done"
    assert log.cases.loc["A", "duration_hours"] == 24
    assert log.snapshot == pd.Timestamp("2026-01-09 09:00")  # still the latest logged event
