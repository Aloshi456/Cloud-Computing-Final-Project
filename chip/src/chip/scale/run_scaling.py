"""The scaling sweep: every run appends one row to scale_results/scaling.csv and is checked
against the single-node reference output.

Spark's master (local[n]) is fixed per JVM, so each worker count runs in its own process:

    python -m chip.scale.run_scaling local-a                     # Job A single-node reference
    python -m chip.scale.run_scaling hadoop-a                    # Job A Hadoop Streaming, maps 1..8
    python -m chip.scale.run_scaling spark-a --workers 4         # Job A PySpark, one worker count
    python -m chip.scale.run_scaling local-b --mode precomputed  # Job B single-node reference
    python -m chip.scale.run_scaling spark-b --workers 4 --mode precomputed
    python -m chip.scale.run_scaling all                         # everything above, in order

Columns: job, impl, variant, size, workers, rep, seconds, shuffle_bytes, correct, detail (JSON).
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent
CHIP = HERE.parents[2]                                  # .../CLM/chip
DATA = Path(os.environ.get("CHIP_SCALE_DATA", CHIP / "data_scale"))
RESULTS = Path(os.environ.get("CHIP_SCALE_RESULTS", CHIP / "scale_results"))
CKPT = CHIP / "data" / "chip_head.pt"
SIZES = (600, 10_000, 100_000, 1_000_000)
# Job B stops at 100K: precomputing the 1M embeddings on this laptop's GPU blue-screened the
# machine (NVIDIA 0x113) five times, so 1M is measured for Job A only.
SIZES_B = (600, 10_000, 100_000)
WORKERS = (1, 2, 4, 8)
COLUMNS = ("job", "impl", "variant", "size", "workers", "rep", "seconds", "shuffle_bytes", "correct",
           "detail", "at")


def export_dir(size: int) -> Path:
    return DATA / str(size) / "export"


def out_dir(size: int) -> Path:
    d = DATA / str(size) / "out"
    d.mkdir(parents=True, exist_ok=True)
    return d


def done(job, impl, variant, size, workers, rep, csv_name: str = "scaling.csv") -> bool:
    """True if this run is already in the CSV, so an interrupted sweep resumes where it stopped."""
    path = RESULTS / csv_name
    if not path.exists():
        return False
    key = (job, impl, variant, str(size), str(workers), str(rep))
    if not hasattr(done, "_seen") or done._mtime != path.stat().st_mtime:
        with open(path, encoding="utf-8", errors="replace") as f:
            done._seen = {(r["job"], r["impl"], r["variant"], r["size"], r["workers"], r["rep"])
                          for r in csv.DictReader(f) if r.get("job")}
        done._mtime = path.stat().st_mtime
    return key in done._seen


def _strip_nul_tail(path: Path) -> None:
    """An OS crash mid-append can leave the file extended with NUL bytes instead of the row:
    drop them, or the next row would start with NULs and never match in done()."""
    size = path.stat().st_size
    with open(path, "rb+") as f:
        f.seek(max(0, size - 65536))
        tail = f.read()
        keep = len(tail.rstrip(b"\x00"))
        if keep < len(tail):
            f.truncate(size - len(tail) + keep)


def record(row: dict, csv_name: str = "scaling.csv") -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)
    path = RESULTS / csv_name
    new = not path.exists()
    row = {**{c: "" for c in COLUMNS}, **row, "at": datetime.now().isoformat(timespec="seconds")}
    row["detail"] = json.dumps(row["detail"]) if isinstance(row["detail"], dict) else row["detail"]
    if not new:
        _strip_nul_tail(path)
    with open(path, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS)
        if new:
            w.writeheader()
        w.writerow(row)
        f.flush()
        os.fsync(f.fileno())        # a measured run survives an OS crash (the sweep resumes from here)
    print(f"[scale] {row['job']} {row['impl']:<8} {row['variant']:<12} n={row['size']:<8} w={row['workers']} "
          f"rep={row['rep']} {float(row['seconds']):8.3f}s correct={row['correct']}", flush=True)


# ---------------------------------------------------------------- Job A
def ref_a(size: int) -> list[str]:
    from .stats_local import read_table
    return read_table(out_dir(size) / "local.tsv")


def local_a(sizes, reps: int) -> None:
    from .stats_local import compute, table
    for n in sizes:
        tsv = export_dir(n) / "cases.tsv"
        for rep in range(reps):
            if done("A", "python", "single", n, 1, rep) and (rep > 0 or (out_dir(n) / "local.tsv").exists()):
                continue
            t0 = time.perf_counter()
            rows = table(compute(tsv))
            sec = time.perf_counter() - t0
            if rep == 0:
                (out_dir(n) / "local.tsv").write_text("\n".join(rows) + "\n", encoding="utf-8")
            record({"job": "A", "impl": "python", "variant": "single", "size": n, "workers": 1, "rep": rep,
                    "seconds": round(sec, 4), "correct": True,
                    "detail": {"keys": len(rows), "input_bytes": tsv.stat().st_size}})


def hadoop_a(sizes, workers, reps: int) -> None:
    from .run_streaming import run
    for n in sizes:
        ref = ref_a(n)
        for w in workers:
            for comb in (True, False):
                for rep in range(reps):
                    if done("A", "hadoop", "combiner" if comb else "nocombiner", n, w, rep):
                        continue
                    rows, info = run(export_dir(n) / "cases.tsv", out_dir(n) / "hadoop_tmp", comb, maps=w)
                    record({"job": "A", "impl": "hadoop", "variant": "combiner" if comb else "nocombiner",
                            "size": n, "workers": w, "rep": rep, "seconds": info["seconds"],
                            "shuffle_bytes": info.get("shuffle_bytes", ""), "correct": rows == ref,
                            "detail": info})


def spark_a(sizes, w: int, reps: int, variants=("combine", "nocombine", "dataframe"), partitions: int = 16) -> None:
    from .job_a_spark import run
    from .sparkutil import session
    spark = session(f"local[{w}]", f"chip-scale-a-w{w}")
    run(spark, export_dir(sizes[0]) / "cases.tsv", "combine", partitions)       # warm the Python workers
    for n in sizes:
        ref = ref_a(n)
        for v in variants:
            for rep in range(reps):
                if done("A", "spark", v, n, w, rep):
                    continue
                rows, info = run(spark, export_dir(n) / "cases.tsv", v, partitions)
                record({"job": "A", "impl": "spark", "variant": v, "size": n, "workers": w, "rep": rep,
                        "seconds": info["seconds"], "shuffle_bytes": info.get("shuffleWriteBytes", ""),
                        "correct": rows == ref, "detail": info})
    spark.stop()


# ---------------------------------------------------------------- Job B
def ref_b_path(size: int, mode: str) -> Path:
    return out_dir(size) / f"knn_local_{mode}.json"


def local_b(sizes, mode: str, reps: int, device: str = "cpu") -> None:
    from .knn import save_neighbors
    from .knn_local import run
    for n in sizes:
        for rep in range(reps):
            if done("B", "python", mode, n, 1, rep) and (rep > 0 or ref_b_path(n, mode).exists()):
                continue
            qids, lists, info = run(export_dir(n), CKPT, mode, device)
            if rep == 0:
                save_neighbors(ref_b_path(n, mode), qids, lists, info)
            record({"job": "B", "impl": "python", "variant": mode, "size": n, "workers": 1, "rep": rep,
                    "seconds": info["total_s"], "correct": True, "detail": info})
            emb = export_dir(n) / "embeddings.json"
            if mode == "precomputed" and emb.exists():
                # one machine with a GPU: encode every case once (precompute) + head + top-k
                e = json.loads(emb.read_text())
                if not e.get("cached"):
                    record({"job": "B", "impl": "python", "variant": "gpu", "size": n, "workers": 1, "rep": rep,
                            "seconds": round(e["model_load_seconds"] + e["embed_seconds"] + info["total_s"], 4),
                            "correct": True, "detail": {"precompute": e, "knn": info}})


def spark_b(sizes, w: int, mode: str, reps: int) -> None:
    from .job_b_spark import run
    from .knn import compare, load_neighbors, save_neighbors
    from .sparkutil import session
    spark = session(f"local[{w}]", f"chip-scale-b-{mode}-w{w}")
    for n in sizes:
        ref = load_neighbors(ref_b_path(n, mode)) if ref_b_path(n, mode).exists() else None
        for rep in range(reps):
            if done("B", "spark", mode, n, w, rep):
                continue
            qids, lists, info = run(spark, export_dir(n), CKPT, mode, partitions=w)
            path = out_dir(n) / f"knn_spark_{mode}_w{w}.json"
            save_neighbors(path, qids, lists, info)
            cmp = compare(ref, load_neighbors(path)) if ref else None
            record({"job": "B", "impl": "spark", "variant": mode, "size": n, "workers": w, "rep": rep,
                    "seconds": info["total_s"], "correct": (cmp["mismatched"] == 0) if cmp else "",
                    "detail": {**info, "compare": cmp}})
    spark.stop()


# ---------------------------------------------------------------- driver
def _sub(*args: str) -> None:
    cmd = [sys.executable, "-m", "chip.scale.run_scaling", *args]
    print("[scale] $ " + " ".join(cmd[2:]), flush=True)
    subprocess.run(cmd, check=True)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=("local-a", "hadoop-a", "spark-a", "local-b", "spark-b", "all"))
    ap.add_argument("--sizes", default=None,
                    help="comma list; default 600..1M for Job A, 600..100K for Job B")
    ap.add_argument("--workers", default=",".join(map(str, WORKERS)))
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--mode", default="precomputed", choices=("encoder", "precomputed"))
    a = ap.parse_args(argv)
    default = SIZES_B if a.what.endswith("-b") else SIZES
    sizes = [int(s) for s in (a.sizes or ",".join(map(str, default))).split(",")]
    workers = [int(w) for w in a.workers.split(",")]
    if a.what == "local-a":
        local_a(sizes, a.reps)
    elif a.what == "hadoop-a":
        hadoop_a(sizes, workers, a.reps)
    elif a.what == "spark-a":
        for w in workers:
            spark_a(sizes, w, a.reps)
    elif a.what == "local-b":
        local_b(sizes, a.mode, a.reps)
    elif a.what == "spark-b":
        for w in workers:
            spark_b(sizes, w, a.mode, a.reps)
    else:
        common = ["--reps", str(a.reps)] + (["--sizes", a.sizes] if a.sizes else [])
        _sub("local-a", *common)
        _sub("hadoop-a", *common, "--workers", a.workers)
        for w in workers:
            _sub("spark-a", *common, "--workers", str(w))
        _sub("local-b", *common, "--mode", "precomputed")
        for w in workers:
            _sub("spark-b", *common, "--workers", str(w), "--mode", "precomputed")


if __name__ == "__main__":
    main()
