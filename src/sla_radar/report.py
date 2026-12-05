"""A single self-contained HTML report: risky open cases, bottlenecks, model quality."""

from __future__ import annotations

from html import escape

import pandas as pd

from sla_radar.bottlenecks import step_waits
from sla_radar.eventlog import EventLog

CSS = """
:root{--ink:#1c2430;--muted:#5d6b7c;--line:#dfe4ea;--bg:#f6f7f9;--card:#fff;
--low:#2e8b57;--mid:#d89614;--high:#c0392b;--accent:#2f5d9b}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);
font:15px/1.5 system-ui,-apple-system,"Segoe UI",Roboto,sans-serif}
main{max-width:1080px;margin:0 auto;padding:32px 20px 64px}
h1{font-size:26px;margin:0 0 4px}h2{font-size:18px;margin:36px 0 6px}
p.lead{color:var(--muted);margin:0 0 20px}p.note{color:var(--muted);font-size:13.5px;margin:4px 0 12px}
.tiles{display:grid;grid-template-columns:repeat(auto-fit,minmax(150px,1fr));gap:12px}
.tile{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:14px 16px}
.tile b{display:block;font-size:24px}.tile span{color:var(--muted);font-size:13px}
.wrap{background:var(--card);border:1px solid var(--line);border-radius:10px;overflow-x:auto}
table{border-collapse:collapse;width:100%;font-size:14px}
th,td{padding:8px 12px;text-align:left;border-bottom:1px solid var(--line);white-space:nowrap}
th{color:var(--muted);font-weight:600;font-size:12.5px;text-transform:uppercase;letter-spacing:.03em}
tr:last-child td{border-bottom:0}td.num,th.num{text-align:right;font-variant-numeric:tabular-nums}
.bar{display:inline-block;height:10px;border-radius:5px;vertical-align:middle;margin-right:8px}
.track{display:inline-block;width:120px;height:10px;border-radius:5px;background:#eceff3;
vertical-align:middle;margin-right:8px}.track .bar{margin:0;display:block}
.late{color:var(--high);font-weight:600}
"""


def _h(hours: float) -> str:
    """Hours as a short human duration."""
    if pd.isna(hours):
        return "-"
    sign = "-" if hours < 0 else ""
    hours = abs(hours)
    return f"{sign}{hours / 24:.1f} d" if hours >= 48 else f"{sign}{hours:.0f} h"


def _risk_color(p: float) -> str:
    return "var(--high)" if p >= 0.7 else "var(--mid)" if p >= 0.3 else "var(--low)"


def _tile(value: str, label: str) -> str:
    return f'<div class="tile"><b>{escape(value)}</b><span>{escape(label)}</span></div>'


def _table(head: list[tuple[str, bool]], body: list[list[str]]) -> str:
    ths = "".join(f'<th class="{"num" if num else ""}">{escape(t)}</th>' for t, num in head)
    trs = []
    for row in body:
        tds = "".join(
            f'<td class="{"num" if head[i][1] else ""}">{cell}</td>' for i, cell in enumerate(row)
        )
        trs.append(f"<tr>{tds}</tr>")
    return f'<div class="wrap"><table><tr>{ths}</tr>{"".join(trs)}</table></div>'


def _open_cases_section(open_cases: pd.DataFrame, max_rows: int) -> str:
    if open_cases.empty:
        return "<p class='note'>There are no open cases in this log.</p>"
    body = []
    for r in open_cases.head(max_rows).itertuples():
        p = float(r.breach_probability)
        left = r.sla_hours_left
        left_cell = f'<span class="late">{_h(-left)} over</span>' if left < 0 else _h(left)
        risk = (
            f'<span class="track"><span class="bar" style="width:{p * 100:.0f}%;'
            f'background:{_risk_color(p)}"></span></span>{p * 100:.0f}%'
        )
        body.append(
            [
                escape(str(r.case_id)),
                escape(str(r.current_activity)),
                escape(str(r.current_resource)),
                _h(r.elapsed_hours),
                _h(r.idle_hours),
                f"{_h(r.remaining_p50)} <span style='color:var(--muted)'>"
                f"({_h(r.remaining_p10)} to {_h(r.remaining_p90)})</span>",
                left_cell,
                risk,
            ]
        )
    head = [
        ("Case", False),
        ("Last step", False),
        ("By", False),
        ("Age", True),
        ("Waiting", True),
        ("Expected remaining", True),
        ("SLA left", True),
        ("Breach risk", False),
    ]
    more = len(open_cases) - max_rows
    tail = f"<p class='note'>{more} more open case(s) not shown.</p>" if more > 0 else ""
    return _table(head, body) + tail


def _bottleneck_section(log: EventLog) -> str:
    waits = step_waits(log)
    if waits.empty:
        return ""
    top = waits["share_of_time"].max()
    body = [
        [
            escape(str(r.activity)),
            f"{r.events:,}",
            _h(r.median_hours),
            _h(r.p90_hours),
            f'<span class="bar" style="width:{r.share_of_time / top * 160:.0f}px;'
            f'background:var(--accent)"></span>{r.share_of_time * 100:.0f}%',
        ]
        for r in waits.itertuples()
    ]
    head = [
        ("Step reached", False),
        ("Times", True),
        ("Typical wait", True),
        ("Slow wait (9 in 10 are faster)", True),
        ("Share of all waiting time", False),
    ]
    return _table(head, body)


def _quality_section(ev: dict) -> str:
    rt, br, split = ev["remaining_time"], ev["breach"], ev["split"]
    gain = 1 - rt["mae_hours"] / rt["baseline_mae_hours"] if rt["baseline_mae_hours"] else 0
    tiles = [
        _tile(_h(rt["mae_hours"]), "average error, remaining time"),
        _tile(_h(rt["baseline_mae_hours"]), "same, naive guess"),
        _tile(f"{gain * 100:.0f}%", "error reduction vs naive"),
        _tile(f"{rt['p10_p90_coverage'] * 100:.0f}%", "outcomes inside the range (target 80%)"),
    ]
    if "roc_auc" in br:
        tiles.append(
            _tile(f"{br['roc_auc']:.2f}", f"breach AUC (naive {br['baseline_roc_auc']:.2f})")
        )
    html = [
        f"<p class='note'>Measured by training on {split['train_cases']:,} cases that ended "
        f"before {escape(split['cutoff'])} and predicting {split['test_cases']:,} cases that "
        "started after it. The naive guess knows only the current step.</p>",
        f'<div class="tiles">{"".join(tiles)}</div>',
    ]
    if br.get("calibration"):
        body = [
            [
                escape(c["range"]),
                f"{c['rows']:,}",
                f"{c['mean_predicted'] * 100:.0f}%",
                f"{c['observed_rate'] * 100:.0f}%",
            ]
            for c in br["calibration"]
        ]
        html.append(
            "<h2>Do the risk percentages mean what they say?</h2>"
            "<p class='note'>Of the snapshots given a risk in each range, how many "
            "really breached. The two right-hand columns should be close.</p>"
        )
        html.append(
            _table(
                [
                    ("Predicted risk", False),
                    ("Snapshots", True),
                    ("Average predicted", True),
                    ("Actually breached", True),
                ],
                body,
            )
        )
    if ev.get("top_features"):
        body = [
            [escape(f["feature"]), f"+{f['mae_increase_hours']:.1f} h"] for f in ev["top_features"]
        ]
        html.append(
            "<h2>What the model relies on</h2>"
            "<p class='note'>How much worse the remaining-time error gets when one "
            "input is shuffled. This shows what the model uses, not what causes delay."
            "</p>"
        )
        html.append(_table([("Input", False), ("Error increase", True)], body))
    return "".join(html)


def render_report(
    log: EventLog,
    open_cases: pd.DataFrame,
    evaluation: dict | None,
    sla_hours: float,
    title: str = "SLA radar",
    max_rows: int = 50,
) -> str:
    cases = log.cases
    done = cases[cases["complete"]]
    breach_rate = (done["duration_hours"] > sla_hours).mean() if len(done) else float("nan")
    at_risk = int((open_cases["breach_probability"] >= 0.5).sum()) if len(open_cases) else 0
    tiles = [
        _tile(f"{len(cases):,}", "cases in the log"),
        _tile(f"{len(open_cases):,}", "open now"),
        _tile(f"{at_risk:,}", "open with risk of 50% or more"),
        _tile(_h(done["duration_hours"].median()) if len(done) else "-", "typical case duration"),
        _tile(f"{breach_rate * 100:.0f}%" if len(done) else "-", "finished cases over SLA"),
    ]
    period = f"{log.events['timestamp'].min():%d %b %Y} to {log.snapshot:%d %b %Y %H:%M}"
    quality = (
        "<h2>How far to trust these numbers</h2>" + _quality_section(evaluation)
        if evaluation
        else ""
    )
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>{escape(title)}</title><style>{CSS}</style></head><body><main>
<h1>{escape(title)}</h1>
<p class="lead">Event log from {escape(period)}. SLA: {_h(sla_hours)} from first to last step.
Predictions are as of the last event in the log.</p>
<div class="tiles">{"".join(tiles)}</div>
<h2>Open cases, highest risk first</h2>
<p class="note">Expected remaining is the middle estimate; the range in brackets should hold
about 8 of 10 cases.</p>
{_open_cases_section(open_cases, max_rows)}
<h2>Where the time goes</h2>
<p class="note">Waiting time between the previous step and each step, over the whole log.</p>
{_bottleneck_section(log)}
{quality}
<p class="note" style="margin-top:40px">Generated by sla-radar. Estimates come from past cases
in this log and assume the process keeps behaving as it did.</p>
</main></body></html>"""
