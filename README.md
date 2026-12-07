# Scaling a Failure-Triage Recommender with Hadoop and Spark

**Cloud Computing final project** · Alaa Ahmad, Daniel Báez · Prof. Maria Striki · Fall 2026

When a server fails a manufacturing test, a technician has to choose the next repair action.
**CHIP** is a prototype that recommends that action. A contrastive language model (CLM) finds
similar past failures and ranks the approved actions with a calibrated success probability. When
the CLM is unsure, an LLM explains the ranking or recommends escalation.

This project is about CHIP's **data layer**, not its models. Every recommendation depends on two
data jobs over the case store, which records each attempted action and its outcome:

| job | what it computes | MapReduce pattern |
|---|---|---|
| **A** success statistics | (failure code, platform, firmware, action) → times fixed, times tried, success rate | Aggregation |
| **B** similar-case retrieval | the 15 nearest resolved cases for each new failure | Selection (k-NN) |

## Objective

> **At what data size do Hadoop and Spark pay off for these two jobs, and what limits the speedup?**

We moved both jobs from single-node Python to Hadoop Streaming and PySpark, scaled the synthetic
case store from 600 to 1M cases, and measured time, speedup and efficiency at 1, 2, 4 and 8
workers. A distributed result counts only if it matches the single-node code: the same counts,
the same top-k neighbours and the same replay accuracy.

**Scope: one machine.** The proposal planned Docker containers and then AWS EMR. No cluster was
available, so every measurement ran on one laptop (Intel i7-13700HX, 16 cores, 32 GB RAM),
using Hadoop's local job runner and Spark `local[w]`. The curves therefore measure **multicore
scaling on a single node**: no network, no HDFS. The EMR scripts in
`chip/src/chip/scale/emr/` show how the same jobs would run on a cluster, but they were not run.

## Results

All data is synthetic (`chip/src/chip/synth.py`). Full tables: [`chip/scale_results/summary.md`](chip/scale_results/summary.md).

**Correctness.** Every run of every variant reproduced the single-node output:

* **Job A:** identical, line for line, for every implementation, size and worker count.
* **Job B:** identical top-k neighbour lists. Lists may differ only between neighbours whose
  similarity scores are within 1e-5, because floating-point addition runs in a different order.
* **Replay:** feeding Spark's neighbours into the served ranking gives the same accuracy as the
  original evaluation (top-1 0.7115, top-3 0.9327 on 104 queries;
  `chip/scale_results/replay_600_*.json`).

**Job A: fixed overhead dominates.** Plain Python takes 1.27 s at 1M cases. Hadoop takes about
4.6 s at best and Spark DataFrame about 10.9 s, so on one machine neither framework overtakes
plain Python at any size we ran. More workers help only at 100K and 1M cases, and only by
1.3–1.5×, because JVM startup and task scheduling take most of the run.

**Job A: the combiner shrinks the data passed from map to reduce (the shuffle) by about
2,000×.** At 1M cases, Hadoop's shuffle drops from 56.3 MB to 27.7 KB with the combiner.
Spark's `reduceByKey` shuffles 234 KB, against 2.07 MB for `groupByKey`.

**Job B: Spark pays off only when each task has heavy work.** When every partition runs the
768-d bge-base encoder, embedding takes 80–95% of the time. Spark then speeds up 3.8× from
1 to 8 workers at 10K cases (1279 s → 341 s), and at 8 workers it beats the single-node CPU run
(385 s). A single GPU is still fastest (31 s). With precomputed embeddings each task does very
little, and Spark gets *slower* as workers are added (6 s → 25 s).

| | |
|---|---|
| ![Job A scaling](chip/scale_results/jobA_scaling.png) | ![Job B scaling](chip/scale_results/jobB_scaling.png) |
| ![Crossover](chip/scale_results/crossover.png) | ![Combiner](chip/scale_results/combiner.png) |

![Job B time split](chip/scale_results/jobB_phases.png)

**Limitations**

* Job B stops at 100K cases. Precomputing the 1M embeddings on the laptop GPU crashed Windows
  five times (bugcheck 0x113, NVIDIA driver).
* The 100K encoder run was measured once, at 4 workers only, because each run takes about an hour.
* At 8 workers, Windows may schedule some tasks on the slower efficiency cores, which limits
  efficiency.

## Repository layout

```
chip/                      the CHIP prototype and this project
├── SCALING.md             method, correctness rules, setup and how to reproduce every number
├── scale_results/         measurements (scaling.csv), figures, summary, correctness checks
├── src/chip/scale/        Job A and Job B: single-node references, Hadoop Streaming, PySpark, EMR
├── src/chip/              CHIP itself: case store, CLM service, LLM handoff, REST + MCP API
└── tests/                 pytest suite (test_scale.py covers the scaling jobs)
deploy/, Dockerfile        container image, CI and Azure Container Apps deployment
src/clm/, train/, ...      the Contrastive Language Models library CHIP is built on
```

## Reproduce

Setup (Python 3.14 venv for CHIP, Python 3.12 venv for PySpark 3.5, Hadoop 3.3.6, Java 17) and
the full run order are in [`chip/SCALING.md`](chip/SCALING.md). The short version, from `chip/`:

```bash
../.venv-spark/Scripts/python -m chip.scale.run_scaling all   # sweep; every run is checked
../.venv-spark/Scripts/python -m chip.scale.plots             # figures + summary table
../.venv-spark/Scripts/chip scale-demo                        # live demo: Spark ranks like the single node
../.venv-spark/Scripts/python -m pytest tests                 # tests
```

To run CHIP itself (synthesize, train, evaluate, serve, Docker), see [`chip/README.md`](chip/README.md).

## Related work

* J. Dean and S. Ghemawat, *MapReduce: Simplified Data Processing on Large Clusters*, OSDI 2004.
* A. Verma et al., *Breaking the MapReduce Stage Barrier*. Our jobs belong to two of its reduce
  classes: Aggregation and Selection.
* M. Zaharia et al., *Spark: Cluster Computing with Working Sets*, HotCloud 2010.

## Credits and license

CHIP's ranking model is built on **Contrastive Language Models** by Kwok et al. (2026). The
original CLM documentation (model, API reference, fine-tuning, citation) is in
[`docs/CLM.md`](docs/CLM.md). Code is released under the [Apache 2.0 License](LICENSE).
