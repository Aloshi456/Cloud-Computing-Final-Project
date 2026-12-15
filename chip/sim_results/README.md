# Closed-loop simulation results

These are runs of `chip simulate` in the realistic world (`chip/src/chip/world.py`). The world is
synthetic. It produces messy failures on purpose:

- **Intermittent faults:** a retest can pass without anything being fixed.
- **Temporary fixes:** a reseat that only looks like a repair.
- **Second faults:** a second fault on a unit that was already repaired.
- **Returns:** units that come back after a repair.
- **A bad PSU batch:** days 8–15.
- **Firmware 5.1 drift:** day 15 onwards.
- **A new failure family:** day 20 onwards.
- **A new log format:** day 12 onwards.
- **Truncated logs.**
- **Mislabelled outcomes.**

Each run reports the same set of columns:

| Column | Meaning |
|---|---|
| CHIP top-1 | CHIP's first suggestion was the true fix. |
| Fast path | CHIP was confident enough to skip review. |
| Fast top-1 | Accuracy on the fast-path cases. |
| Really fixed | The unit was really fixed, not only recorded as fixed. |
| False credit | Recorded as fixed, but it wasn't. |
| Escalated | The case was escalated without a fix. |
| Came back | The unit returned later. |

## The runs

| File | Where | Days | Cases | Retraining during the run |
|---|---|---|---|---|
| `realistic_28d_bge.*` | laptop, in process, bge encoder | 28 | 1,128 | every 7 simulated days |
| `azure_3d_seed2.*` | Azure Container Apps over HTTPS | 3 | 127 | none |
| `azure_28d_seed3.*` | Azure, before the retrain | 28 | 1,091 | none |
| `azure_28d_seed4_after_retrain.*` | Azure, after one retrain | 28 | 1,064 | none |

Each `.txt` file is the console report. The `_summary.json` file next to it has the same numbers plus the world settings. The after-retrain summary also includes the retrain job's report.

## Overall

| Run | CHIP top-1 | Fast path | Fast top-1 | Really fixed | False credit | Escalated | Came back |
|---|---|---|---|---|---|---|---|
| Laptop, 28 days | 59% | 16% | 77% | 85% | 8% | 8% | 6% |
| Azure, 3 days | 65% | 25% | 84% | 90% | 3% | 7% | 0% |
| Azure, 28 days, before retrain | 63% | 21% | 80% | 85% | 6% | 9% | 4% |
| Azure, 28 days, after retrain | 65% | 25% | 90% | 85% | 7% | 8% | 5% |

The 3-day run ends before any of the drift events start. Its units also have too little time to come back. Don't compare it with the 28-day runs.

## Before and after the retrain on Azure

The before run (seed 3) left its batch, drift and new-code cases in the live case store. `deploy/deploy.sh --retrain` then trained on the store and promoted the new model: validation top-1 0.591 against 0.573 for the live model. The after run used a new seed (4), so that the model wasn't tested on cases it had just trained on.

CHIP top-1 by week:

| Run | Week 1 | Week 2 | Week 3 | Week 4 | Change |
|---|---|---|---|---|---|
| Laptop, retrains weekly | 60% | 64% | 58% | 52% | −8 pts |
| Azure, before retrain | 71% | 67% | 58% | 56% | −15 pts |
| Azure, after retrain | 69% | 67% | 63% | 62% | −7 pts |

CHIP top-1 by segment:

| Segment | Before retrain | After retrain |
|---|---|---|
| New firmware 5.1, week 4 | 58% | 66% |
| New log format | 55% | 61% |
| Returning units | 47% | 56% |
| Intermittent faults | 51% | 67% |
| Second faults | 60% | 71% |
| Truncated logs | 40% | 42% |
| New failure code | 25% (20 cases) | 33% (12 cases) |
| Bad batch | 69% | 68% |

## What the runs show

- **Retraining matters.** With no retraining, top-1 fell 15 points over the four weeks as the drift arrived. After one retrain on the drift cases it fell 7, about the same as the laptop run that retrains weekly.
- **The confidence gate holds.** After the retrain, fast-path cases were right 90% of the time, which matches the gate's 0.9 precision target.
- **Still weak:**
  - **The new failure code:** too few cases to learn from, and escalated cases record no fix.
  - **Truncated logs.**
  - **False credit** on the bad batch (20%) and on intermittent faults (30%). Better ranking can't fix this, because the retest itself is what passes.
- **The new log format** was mishandled by `clean_log`. It is fixed now; see the next section.
- **Comparisons across seeds and models are approximate.** Read the trends, not the exact differences.

## The `clean_log` fix for v2 logs

The new tester writes `2026-12-13 07:12:03.123 <E> mtt2: DIMM B2 failed`. `clean_log` didn't recognise
`<E>`, so every v2 line was kept, INFO chatter included, along with the `<E> mtt2:` prefix. `clean_log` now maps short level
tags (`<I>`, `<W>`, `<E>`, `<F>`, also `[E]`) to the full level names and drops the tester's name after a tag. A v2 log
now cleans to the same text as a v1 log.

`realistic_28d_bge_logv2fix.*` is the laptop run again with the same seed and settings. The world diverges a little once
CHIP's suggestions differ, because the technicians follow them, so the case counts differ.

| | Before fix | After fix |
|---|---|---|
| v2 logs: CHIP top-1 | 50% | 57% |
| v2 logs: fast path | 0% | 23% (75% top-1) |
| All cases: CHIP top-1 | 59% | 60% |
| All cases: fast path | 16% | 22% |
| Week 4: CHIP top-1 | 52% | 60% |
| Last retrain, val top-1 | 0.649 | 0.691 |

V2 cases are no longer stuck behind the review step, and the week-4 drop mostly goes away. The new failure code is
still unlearned: 0% on 13 cases.

## Learning from escalations

An engineer's fix for an escalated case can now be recorded (`POST /v1/resolve`). It becomes one row with source
`engineer`. The case stays escalated, and the fix becomes training data and shows up in the neighbour index.
The simulation has engineers resolve 80% of escalations 0.5–3 days later. `--engineer-resolves 0` turns this off.

`engineer_resolution_ab.json` covers 28-day laptop runs with engineers on and off. The world is otherwise identical: the
engineers use their own random stream. To give the weekly retrains time to learn it, the new failure code starts on
day 7 and makes up 15% of failures in these runs.

| | Seed 1 on | Seed 1 off | Seed 2 on | Seed 2 off |
|---|---|---|---|---|
| All cases: CHIP top-1 | 58.0% | 55.5% | 59.6% | 58.4% |
| All cases: escalated | 7.8% | 9.2% | 6.1% | 7.5% |
| All cases: really fixed | 86.3% | 85.5% | 88.3% | 85.9% |
| New code: CHIP top-1 | 24% (106) | 14% (102) | 30% (108) | 41% (98) |
| New code: top-1 by week 2 → 4 | 34 → 19% | 21 → 8% | 20 → 39% | 39 → 41% |

- **Small but consistent gains overall.** With engineers on, both seeds show fewer escalations, more units really fixed
  and slightly better top-1.
- **No net gain on the new failure code.** Pooled over both seeds, it's 27% with engineers on and 27% off. The two seeds
  point in opposite directions. Most new-code cases end fixed on the bench, so labels were never the bottleneck. The new
  code has three causes (A-073, A-052, A-072, weighted 3:2:1), and choosing among them takes reading the symptoms.
  Getting that right is a ranking problem. Learning from escalations doesn't address it.

## Latency on Azure

| Endpoint | p50, before | p95, before | p50, after | p95, after |
|---|---|---|---|---|
| `/v1/triage` | 0.33 s | 0.57 s | 0.48 s | 0.69 s |
| `/v1/outcome` | 0.11 s | 0.58 s | 0.11 s | 0.71 s |
| `/v1/cases` | 0.09 s | 0.12 s | 0.09 s | 0.11 s |

Triage got slower as the index grew from about 840 to 1,933 cases. The before run includes one 26.8 s request, which came from a cold start after the app had scaled to zero.

## Reproduce

To run on the laptop, use a new, empty data directory and download the bge encoder on first use:

```bash
chip simulate --data-dir /tmp/chip-sim --days 28
```

To run against a deployment, pass its URL. The run writes its cases into that deployment's case store:

```bash
CHIP_API_KEY="$(cat deploy/.chip-api-key)" chip simulate --url https://<app> --days 28 --seed 4 --report sim_report.json
```

To retrain the deployed model first:

```bash
./deploy/deploy.sh --retrain
```
