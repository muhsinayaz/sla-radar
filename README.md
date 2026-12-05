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

XES logs from process mining tools work the same way: `sla-radar report log.xes.gz --sla-hours 96`.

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

A case is finished at its first end activity; anything logged for the case after that is
ignored. If you do not pass `--end-activities`, they are inferred as the activities that are
almost never followed by another event; the tool prints what it inferred. For a process with
no clear final step, `--closed-after-days 30` treats a case without events for 30 days as
finished. Text columns that look like identifiers (nearly one value per case) and constant
columns are ignored, and the tool lists them.

Check that no column carries information from the end of the case, such as a final amount or
an outcome code written back to every row. The model would use it, and the evaluation would
look better than real use can be. By default "now" is the latest timestamp in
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

Four decisions matter more than the choice of algorithm.

**Snapshots are taken while a case is waiting, and long waits count more.** An open case is
scored now, usually hours or days after its last event, so training only on the moment right
after each event does not match real use. And whoever looks at the open cases at an arbitrary
moment mostly finds the ones that are stuck: a case is more likely to be caught in a wait that
lasts five days than in one that lasts an hour. Each waiting snapshot is therefore weighted by
the length of its wait. In an earlier version without this weight the model predicted an
average breach risk of 36% for open cases at a replayed moment where 59% went on to breach.
With the weight, predicted and observed rates agree (see below).

**Recently started cases are left out of training.** Among cases that started last week,
only the quick ones are finished. Training on every finished case over-represents quick cases.
The model is trained on cases that started at least one horizon ago, where the horizon is the
duration that 95% of finished cases stay under. This costs the most recent weeks of data and
removes the optimism.

**The test set lies in the future.** Training cases ended before a cutoff date and test cases
started after it. Cases running across the cutoff are dropped. A random split would let the
model learn from cases that were not finished yet at prediction time.

**The range is calibrated.** Quantile models tend to give ranges that are too narrow on new
data. A quarter of the training cases is held out to measure by how much, and the range is
widened by that margin (conformalized quantile regression, Romano et al. 2019).

## Results

All numbers come from the two commands that ship with the tool. `evaluate` trains on earlier
cases and scores later ones at moments while they were waiting. `backtest` stands at 12 past
moments, trains on what was known then and scores the cases open at that moment. The naive
guess knows only the current step.

### Public event logs

Two real logs from the BPI Challenge series, read from the published XES files without any
log-specific tuning. Neither file is in this repository; see [Data sources](#data-sources).

| | BPI 2020, domestic declarations | BPI 2012, loan applications |
|---|---|---|
| Process | Travel expense claims at a university | Loan applications at a bank |
| Cases, events | 10,500 and 56,437 | 13,087 and 262,200 |
| Period covered | 2 years | 5.5 months |
| SLA used here | 10 days | 14 days |
| Remaining time error, model | 162.7 h | 124.3 h |
| Remaining time error, naive guess | 196.9 h | 159.1 h |
| Breach AUC, model and naive | 0.937 and 0.675 | 0.812 and 0.566 |
| Breach AUC while the SLA has not passed yet | 0.882 | 0.684 |
| Brier score, model and naive (lower is better) | 0.096 and 0.206 | 0.219 and 0.218 |
| Outcomes inside the p10 to p90 range (target 80%) | 79% | 69% |
| Backtest: average predicted risk and actual breach rate | 76% and 75% | 77% and 81% |
| Backtest: flagged at 50% or more, of which breached | 1,163 and 1,055 | 7,435 and 6,582 |
| Backtest: breaches caught by the flag | 1,055 of 1,132 | 6,582 of 7,540 |

What this shows:

- On the expense claims log the model is clearly better than the naive guess on every
  measure, and its risk percentages match what happened.
- On the loan log the picture is mixed. The time estimate and the ranking of cases are better
  than the naive guess and the backtest rates are close (77% predicted, 81% actual). But in
  `evaluate` the Brier score is no better than the naive guess and the range is too narrow.
  The log covers only 5.5 months, a single case can run for three months, and the process may
  have changed over that period. On a log like this, trust the ranking more than the
  individual percentages.
- Errors are large in absolute terms because snapshots are weighted by waiting time, and both
  processes have cases that wait for weeks.

The first run on the loan log was worse than the naive guess. The cause was that among recently
started cases only the quick ones are finished, so a model trained on all finished cases
learns that cases are quick. Training is now limited to cases that started long enough ago for
slow ones to have finished too (see "How it works"). That change came from this log, which is
why the loan log is a development set as much as a test set here.

The SLA values are choices made for this test; the logs do not define one.

### Synthetic log

The simulated process has effects that a model should find: reviewers of different speed, a
month-end slowdown in finance, an extra approval for expensive requests, rework loops and busy
weeks. Numbers are from `sla-radar simulate` (3,000 cases, seed 7) with a 96 hour SLA. They
show that the method recovers structure that is known to be there.

| Measure | Model | Naive guess |
|---|---|---|
| Remaining time, mean absolute error | 28.6 h | 43.4 h |
| SLA breach, ROC AUC | 0.928 | 0.653 |
| SLA breach, Brier score | 0.109 | 0.217 |
| Outcomes inside the p10 to p90 range (target 80%) | 78% | |
| Backtest, 397 open cases: average predicted risk and actual breach rate | 61% and 62% | |
| Backtest: flagged at 50% or more, of which breached | 234 and 206 | |
| Backtest: breaches caught by the flag | 206 of 248 | |

None of this says how the tool does on your process. Run `evaluate` and `backtest` on your
own log before relying on it.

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

## Data sources

The public logs used above are available from 4TU.ResearchData. They are not redistributed
here.

- van Dongen, B. (2020). BPI Challenge 2020: Domestic Declarations. 4TU.Centre for Research
  Data. https://doi.org/10.4121/uuid:3f422315-ed9d-4882-891f-e180b5b4feb5 (CC BY-NC 4.0)
- van Dongen, B. (2012). BPI Challenge 2012. 4TU.Centre for Research Data.
  https://doi.org/10.4121/uuid:3926db30-f712-4394-aebc-75976070e91f (4TU General Terms of Use)

To reproduce:

```bash
sla-radar evaluate DomesticDeclarations.xes.gz --sla-hours 240
sla-radar backtest DomesticDeclarations.xes.gz --sla-hours 240 --snapshots 12

ENDS="A_DECLINED (complete),A_CANCELLED (complete),A_APPROVED (complete),A_REGISTERED (complete),A_ACTIVATED (complete)"
sla-radar evaluate BPI_Challenge_2012.xes.gz --sla-hours 336 --end-activities "$ENDS"
sla-radar backtest BPI_Challenge_2012.xes.gz --sla-hours 336 --end-activities "$ENDS" --snapshots 12
```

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
