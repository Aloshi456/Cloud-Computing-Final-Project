# Scaling the CHIP data layer with Hadoop and Spark

Course project (Cloud Computing). The data layer of the recommender runs as two distributed
jobs, and each job is checked against a single-node reference that has to produce the same
output.

| job | pattern | single-node reference | distributed versions |
|---|---|---|---|
| **A** success statistics: (failure code, platform, firmware, action) → (fixed, tried, rate, smoothed rate) | Aggregation | `scale/stats_local.py` | Hadoop Streaming (`scale/streaming/`, with or without combiner) and PySpark (`scale/job_a_spark.py`: `reduceByKey`, `groupByKey`, DataFrame) |
| **B** similar-case retrieval: 15 nearest resolved cases per query | Selection (k-NN) | `scale/knn_local.py` | PySpark (`scale/job_b_spark.py`): per-partition top-k, merged in one reduce |

All data is SYNTHETIC (`chip/synth.py`).

**Scope: one machine, not a cluster.** The proposal planned Docker containers and then AWS EMR.
No cluster was available, so every measurement runs on one laptop. In this study, a "worker" means:

* **Hadoop:** the local job runner (`mapreduce.framework.name=local`), with
  `mapreduce.local.map.tasks.maximum = w` map tasks running at once, one reduce, and the local
  file system.
* **Spark:** `local[w]`, which is `w` task threads in a single JVM, driving Python worker processes.

So the speedup curves measure **multicore scaling on a single node**. No network shuffle, no
HDFS and no separate machines are involved. A shuffle still serializes data and writes it to
local disk, which is why the combiner's effect on shuffle bytes can still be measured. The
question we answer is: on one machine, at what data size does the frameworks' fixed overhead
(JVM start, task scheduling, Python serialization) stop dominating, and which work grows
enough to make up for it? The EMR scripts in `src/chip/scale/emr/` show how the same jobs would
run on a cluster. They were not run.

The machine has an Intel i7-13700HX (16 cores: 8 performance and 8 efficiency, 24 threads)
and 32 GB of RAM. At 8 workers, Windows may schedule some tasks on the slower efficiency cores.
That puts a ceiling on efficiency at w = 8, apart from any limit in the frameworks.

**Sizes:** Job A runs at 600, 10K, 100K and 1M cases. Job B runs at 600, 10K and 100K only
(`SIZES_B` in `run_scaling.py`). Precomputing the 1M embeddings on this laptop's GPU (RTX 4070
Laptop, driver 572.42) crashed Windows five times with bugcheck 0x113
(VIDEO_DXGKRNL_FATAL_ERROR, NVIDIA), each time after 1.5 to 11 minutes of sustained CUDA load.
The 100K precompute (4.5 min) had already finished without a crash.

## How the GPU baseline (`python/gpu`) is measured

The `python/gpu` rows for Job B stand for "one machine with a GPU, no Spark". They are not
one timed run. Each one is the sum of two separate measurements:

1. **Embedding (GPU):** `python -m chip.scale.precompute data_scale/<n>/export`, in the repo venv
   with CUDA torch. `LocalEncoder` picks `cuda` when it is available. It runs bge-base-en-v1.5
   with batch 128, in chunks of 32,768 cases. The model load and the encoding are timed apart
   (`perf_counter`) and saved in `export/embeddings.json`.
2. **k-NN (CPU):** `run_scaling local-b --mode precomputed` loads those embeddings, applies the
   state head and runs the top-k search on the CPU.

`local_b` in `run_scaling.py` records `python/gpu` = model load + GPU encode time (from
`embeddings.json`) + that run's k-NN time.

| cases | model load | GPU encode | k-NN (CPU) | total |
|---|---:|---:|---:|---:|
| 10K | 4.9 s | 25.1 s | ~0.7 s | 30.8 s |
| 100K | 5.0 s | 263.2 s | ~7.4 s | 275.6 s |

For comparison at 10K: encoding on the CPU in one process (`python/encoder`) takes 384.7 s,
and the Spark encoder at 8 workers takes 340.6 s.

Caveats:

* **The GPU encode was measured once per size.** The three reps in `scaling.csv` repeat only the
  k-NN step and reuse the same encode time, so they show no variance in GPU time.
* **The output was checked:** at 10K, the neighbours from the GPU embeddings match the CPU encoder
  reference under the 1e-5 tie rule (see `scale_results/encoder_100k_check.json`).
* **No 1M GPU run** (see Sizes above). The GPU is a laptop RTX 4070 in the same single machine as
  the rest of the study.

## Correctness rules

* **Job A** uses the same per-case rule as `Ranker.score`: an action counts once per case,
  and its last outcome wins. Every implementation writes the same text format, and the
  outputs are compared line for line.
* **Job B** works in the same space as `Ranker._neighbors`. That is bge-base (CLS,
  L2-normalised), then the trained state head (256-d), then a float32 dot product.
  Neighbours are ordered by (-similarity, index), which is the stable-sort order that
  `service.py` now uses. A distributed top-k counts as equal to the reference when the id
  lists are identical, or when they differ only between cases whose similarities are within
  1e-5. Those ties come from a different BLAS summation order.
* **Replay accuracy:** `scale/replay.py` feeds Job B's neighbours into the served ranking
  (CLM score + neighbours → calibrated `p_success`). With the 600-case store, the result
  must equal `data/eval_report.json`.

## Setup (Windows, as run here)

```powershell
# repo venv (Python 3.14): chip, GPU torch; used for the GPU precompute and replay
.venv\Scripts\python -m pip install --no-deps -e . -e chip
# Spark venv (PySpark 3.5 does not support 3.14)
py -3.12 -m venv .venv-spark
.venv-spark\Scripts\python -m pip install "pyspark==3.5.*" numpy pyarrow pandas matplotlib transformers requests pytest
.venv-spark\Scripts\python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
.venv-spark\Scripts\python -m pip install --no-deps -e . -e chip
```

Hadoop 3.3.6 goes in `tools/hadoop`, with `winutils.exe` and `hadoop.dll` (from
cdarlint/winutils) in `tools/hadoop/bin`. Java 17 must be on `JAVA_HOME`. Hadoop's `.cmd`
scripts break on spaces and on `,` and `=` in arguments, so `run_streaming.py` calls
`java ... RunJar` directly with 8.3 short paths.

## Run

```bash
cd chip
# 1. data: 600 / 10K / 100K / 1M cases (1M: about 70 s to generate, 20 s to export)
python - <<'EOF'
from chip.store import CaseStore; from chip.synth import generate; from chip.scale.export import export
for n in (600, 10_000, 100_000, 1_000_000):
    d = f"data_scale/{n}"; generate(CaseStore(f"{d}/case_store.sqlite"), n, 7)
    export(f"{d}/case_store.sqlite", f"{d}/export")
EOF
# 2. GPU embeddings for Job B's precomputed mode (repo venv, CUDA), 600 / 10K / 100K
for n in 600 10000 100000; do ../.venv/Scripts/python -m chip.scale.precompute data_scale/$n/export; done
# 3. sweep (Spark venv); every run appends to scale_results/scaling.csv and is checked
../.venv-spark/Scripts/python -m chip.scale.run_scaling all
../.venv-spark/Scripts/python -m chip.scale.run_scaling local-b --mode encoder --sizes 600,10000 --reps 1
../.venv-spark/Scripts/python -m chip.scale.run_scaling spark-b --mode encoder --sizes 10000 --reps 1
# 4. figures + summary table
../.venv-spark/Scripts/python -m chip.scale.plots
# live demo: Spark returns the same ranked actions as the single node
../.venv-spark/Scripts/chip scale-demo
```

`data_scale/` (generated data, about 4 GB at 1M with embeddings) and `tools/` are
gitignored. `scale_results/` holds the measurements and figures.

## Cluster

`src/chip/scale/emr/` has the AWS EMR version: bootstrap, cluster creation, steps and a cost
note. It hasn't been run.
