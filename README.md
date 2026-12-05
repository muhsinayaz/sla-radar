# sla-radar

Predict which open workflow cases will miss their deadline, from a plain event log.

You give it a CSV with one row per completed step (case, activity, timestamp). It learns from
the finished cases and tells you, for every case that is still open: how much time it probably
still needs, a range around that estimate, and the probability that it ends up over the SLA.
It also measures its own accuracy on your data before you trust it.

![Example report](docs/report.png)

## Why

Process mining tools such as [PM4Py](https://github.com/process-intelligence-solutions/pm4py)
show how a process ran in the past. An analyst who owns an approval workflow usually gets a
different question on Monday morning: which of the requests open right now are going to be
late, and where should someone chase? Research calls this predictive process monitoring. Most
of the code published for it is tied to a paper and a benchmark dataset. sla-radar is a small
tool for the practical version of the question: one CSV in, one report out.

## Quick start

Requires Python 3.10 or newer.

```bash
pip install git+https://github.com/muhsinayaz/sla-radar.git

sla-radar simulate --out log.csv                      # synthetic log to try it out
sla-radar report log.csv --sla-hours 96 --out sla-report.html
```

Open `sla-report.html` in a browser. It is a single file with no external resources.

## Your own log

The log needs three columns; a fourth is optional. Every other column is used as a case
attribute (amount, department, request type and so on).

| Column | Meaning | Default name | Option |
|---|---|---|---|
| Case | Identifier of the request, ticket or order | `case_id` | `--case-col` |
| Activity | The step that was completed | `activity` | `--activity-col` |
| Timestamp | When the step was completed | `timestamp` | `--time-col` |
| Resource (optional) | Who completed it | `resource` | `--resource-col` |

```bash
sla-radar report export.csv --case-col ticket --activity-col status --time-col changed_at \
    --end-activities "Closed,Cancelled" --sla-hours 120
```

A case counts as finished when its last event is one of the end activities. If you do not pass
`--end-activities`, they are inferred as the activities that are almost never followed by
another event; the tool prints what it inferred. By default "now" is the latest timestamp in
the log; pass `--snapshot` if the export is older than its last event.

## Commands

Each command reads the same kind of log. `report` runs the whole chain.

| Command | What it does |
|---|---|
| `simulate` | Writes a synthetic log of a fictional training request approval process |
| `evaluate` | Trains on earlier cases, tests on later ones, compares with a naive guess |
| `backtest` | Replays past moments: predicts the cases open then and checks what happened |
| `train` | Fits on all finished cases and saves the model |
| `predict` | Scores the open cases with a saved model and writes a CSV |
| `report` | Evaluates, trains, predicts and writes the HTML report |

From Python:

```python
from sla_radar import SlaModel, load_event_log

log = load_event_log("log.csv")
model = SlaModel(sla_hours=96).fit(log)
print(model.predict_open(log).head())
```

## How it works

Every finished case is turned into snapshots: the state of the case at one moment, with what
was known at that moment. Inputs are the current step and who did it, the previous step, how
long the case has been running and waiting, how often each step has occurred, how many repeats
there were, weekday and time, how many cases were open, and the case attributes. Gradient
boosted trees (scikit-learn's `HistGradientBoosting`) learn two things from these snapshots:
the remaining hours at the 10th, 50th and 90th percentile, and the probability that the whole
case exceeds the SLA.

Three decisions matter more than the choice of algorithm.

**Snapshots are taken while a case is waiting, and long waits count more.** An open case is
scored now, usually hours or days after its last event, so training only on the moment right
after each event does not match real use. And whoever looks at the open cases at an arbitrary
moment mostly finds the ones that are stuck: a case is more likely to be caught in a wait that
lasts five days than in one that lasts an hour. Each waiting snapshot is therefore weighted by
the length of its wait. In an earlier version without this weight the model predicted an
average breach risk of 36% for open cases at a replayed moment where 59% went on to breach.
With the weight, predicted and observed rates agree (see below).

**The test set lies in the future.** Training cases ended before a cutoff date and test cases
started after it. Cases running across the cutoff are dropped. A random split would let the
model learn from cases that were not finished yet at prediction time.

**The range is calibrated.** Quantile models tend to give ranges that are too narrow on new
data. A quarter of the training cases is held out to measure by how much, and the range is
widened by that margin (conformalized quantile regression, Romano et al. 2019).

## Results on the synthetic log

The simulated process has effects that a model should find: reviewers of different speed, a
month-end slowdown in finance, an extra approval for expensive requests, rework loops and busy
weeks. Numbers below are from `sla-radar simulate` (3,000 cases, seed 7) with a 96 hour SLA.
They show that the method works on a process with learnable structure. They say nothing about
your process; run `evaluate` and `backtest` on your own log.

`evaluate`, 2,208 training cases and 742 later test cases:

| Measure | Model | Naive guess (current step only) |
|---|---|---|
| Remaining time, mean absolute error | 28.7 h | 43.4 h |
| SLA breach, ROC AUC | 0.929 | 0.653 |
| SLA breach, Brier score (lower is better) | 0.109 | 0.217 |
| Outcomes inside the p10 to p90 range (target 80%) | 76% | |

`backtest`, 12 replayed moments with 397 open cases:

| Measure | Value |
|---|---|
| Average predicted breach risk | 62% |
| Cases that breached | 62% |
| Cases flagged at 50% or more | 238, of which 210 breached |
| Breaches caught by the flag | 210 of 248 |
| Remaining time, mean absolute error | 31.5 h |
| Outcomes inside the range | 80% |

## Limits

- It needs history. Below a few hundred finished cases the estimates are rough; `evaluate`
  refuses to run under 50 and `backtest` under 100.
- It assumes the process keeps behaving as it did. After a reorganisation, a new approval step
  or a policy change, retrain and look at `evaluate` again.
- Timestamps are completion times of steps. The tool does not know working calendars or
  holidays except through what the weekday and time inputs pick up.
- The "what the model relies on" table shows which inputs the model uses. It is not evidence
  of what causes delays.
- Saved models are pickle-based `joblib` files. Load only files you created yourself.
- A log with personal data stays personal data in the report: resource names appear in the
  open cases table. Pseudonymise before sharing.

## Development

```bash
git clone https://github.com/muhsinayaz/sla-radar.git && cd sla-radar
pip install -e ".[dev]"
pytest
ruff check . && ruff format --check .
```

The simulated process and all data in this repository are invented. Most of the code was
written with Claude Code.

## License

MIT
