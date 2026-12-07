"""Job B on PySpark: similar-case retrieval as a Selection (per-partition top-k, merged in one reduce).

    driver     encode + project the queries (<= 1000), broadcast them ([Q, 256] float32)
    map        per partition: load the model once, encode its index cases, project with the
               state head, keep a running top-k per query
    reduce     ``reduceByKey(merge)`` over (query, top-k list): an associative merge of
               sorted lists, so each partition sends only Q * k candidates through the shuffle

Modes
  encoder       each partition runs bge-base on CPU (one torch thread per task, so local[n]
                means n cores doing the work)
  precomputed   each partition reads 768-d vectors from embeddings.parquet and runs only
                the head + top-k

Timing: the map phase is materialised (persist + count) before the merge, so wall time splits
into query / map / merge, and each partition reports its own model-load / embed / project /
top-k seconds.

    python -m chip.scale.job_b_spark data_scale/10000/export out.json --ckpt data/chip_head.pt \
        --master local[4] --mode encoder
"""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np

from .knn import K, MAX_QUERIES, Projector, local_topk, merge, save_neighbors, select_queries, state_text

BLOCK = 4096


def _partition_fn(mode: str, ckpt_name: str, zq_bc, k: int, threads: int):
    def fn(it):
        import torch
        from pyspark import SparkFiles
        torch.set_num_threads(threads)
        t = {"model_load": 0.0, "embed": 0.0, "project": 0.0, "topk": 0.0, "rows": 0}
        s = time.perf_counter()
        proj = Projector(SparkFiles.get(ckpt_name))
        enc = None
        if mode == "encoder":
            from chip.encoder import LocalEncoder
            enc = LocalEncoder(device="cpu")
            enc._load()
        t["model_load"] = time.perf_counter() - s
        zq = zq_bc.value
        best = [[] for _ in range(zq.shape[0])]

        def flush(block):
            s = time.perf_counter()
            if mode == "encoder":
                x = enc.embed([state_text(r) for r in block])
            else:
                x = np.frombuffer(b"".join(r["vec"] for r in block), dtype=np.float32).reshape(len(block), -1)
            t["embed"] += time.perf_counter() - s
            s = time.perf_counter()
            z = proj(x)
            t["project"] += time.perf_counter() - s
            s = time.perf_counter()
            ids = np.array([r["idx"] for r in block], dtype=np.int64)
            for q, lst in enumerate(local_topk(z, ids, zq, k)):
                best[q] = merge(best[q], lst, k)
            t["topk"] += time.perf_counter() - s
            t["rows"] += len(block)

        block = []
        for row in it:
            block.append(row.asDict() if hasattr(row, "asDict") else row)
            if len(block) == BLOCK:
                flush(block); block = []
        if block:
            flush(block)
        yield ("__timing__", t)
        for q, lst in enumerate(best):
            yield (q, lst)
    return fn


def run(spark, export_dir: str | Path, ckpt: str | Path, mode: str = "encoder", partitions: int = 4,
        k: int = K, max_q: int = MAX_QUERIES, task_threads: int = 1) -> tuple[list[str], list, dict]:
    import pyarrow.parquet as pq
    sc = spark.sparkContext
    export_dir = Path(export_dir).resolve()
    t_all = time.perf_counter()

    # ---- queries on the driver
    s = time.perf_counter()
    meta = pq.read_table(export_dir / "cases.parquet",
                         columns=["idx", "case_id", "split", "final_disposition", "platform", "firmware",
                                  "test_stage", "failure_code", "log_text"])
    qrows = select_queries(meta.to_pylist(), max_q)
    del meta
    proj = Projector(ckpt)
    if mode == "encoder":
        from ..encoder import LocalEncoder
        xq = LocalEncoder(device="cpu").embed([state_text(r) for r in qrows])
    else:
        want = {r["idx"] for r in qrows}
        t = pq.read_table(export_dir / "embeddings.parquet", filters=[("idx", "in", list(want))])
        vec = {i: np.frombuffer(v, dtype=np.float32) for i, v in zip(t.column("idx").to_pylist(),
                                                                       t.column("vec").to_pylist())}
        xq = np.stack([vec[r["idx"]] for r in qrows])
    zq = proj(xq)
    zq_bc = sc.broadcast(zq)
    sc.addFile(str(Path(ckpt).resolve()))
    t_query = time.perf_counter() - s

    # ---- map: per-partition top-k.  On a cluster the executors read the same files from HDFS/S3:
    # CHIP_SPARK_URI=hdfs:///chip/100000 while export_dir is the driver's local copy.
    spark_dir = os.environ.get("CHIP_SPARK_URI", str(export_dir)).rstrip("/")
    s = time.perf_counter()
    if mode == "encoder":
        # cases.parquet has large row groups, so spread the (small) text rows with one shuffle
        df = (spark.read.parquet(f"{spark_dir}/cases.parquet").where("split in ('train','val')")
              .select("idx", "platform", "firmware", "test_stage", "failure_code", "log_text")
              .repartition(partitions))
    else:
        # train + val are the first n_index rows in time order, so a range filter replaces a join;
        # small row groups let the scan itself split into ~partitions pieces without a shuffle
        n_index = json.loads((export_dir / "export.json").read_text())
        n_index = n_index["train"] + n_index["val"]
        emb_path = export_dir / "embeddings.parquet"
        size = (sum(f.stat().st_size for f in emb_path.glob("part-*.parquet")) if emb_path.is_dir()
                else emb_path.stat().st_size)
        spark.conf.set("spark.sql.files.maxPartitionBytes", str(max(4 << 20, size // partitions + 1)))
        spark.conf.set("spark.sql.files.openCostInBytes", "0")
        df = spark.read.parquet(f"{spark_dir}/embeddings.parquet").where(f"idx < {n_index}")
        if df.rdd.getNumPartitions() > partitions:
            df = df.coalesce(partitions)
    mapped = df.rdd.mapPartitions(_partition_fn(mode, Path(ckpt).name, zq_bc, k, task_threads)).persist()
    mapped.count()
    t_map = time.perf_counter() - s
    timings = mapped.filter(lambda kv: kv[0] == "__timing__").map(lambda kv: kv[1]).collect()

    # ---- reduce: merge the partial lists
    s = time.perf_counter()
    merged = dict(mapped.filter(lambda kv: kv[0] != "__timing__")
                  .reduceByKey(lambda a, b: merge(a, b, k), numPartitions=max(1, min(partitions, 8)))
                  .collect())
    t_merge = time.perf_counter() - s
    mapped.unpersist()
    zq_bc.destroy()

    lists = [merged.get(q, []) for q in range(len(qrows))]
    info = {"mode": mode, "partitions": partitions, "map_partitions": len(timings), "queries": len(qrows), "k": k,
            "index": int(sum(t["rows"] for t in timings)),
            "query_s": round(t_query, 4), "map_s": round(t_map, 4), "merge_s": round(t_merge, 4),
            "total_s": round(time.perf_counter() - t_all, 4)}
    for key in ("model_load", "embed", "project", "topk"):
        info[f"task_{key}_s_sum"] = round(sum(t[key] for t in timings), 4)
        info[f"task_{key}_s_max"] = round(max((t[key] for t in timings), default=0.0), 4)
    return [r["case_id"] for r in qrows], lists, info


def main(argv=None) -> None:
    from .sparkutil import session
    ap = argparse.ArgumentParser()
    ap.add_argument("export_dir"); ap.add_argument("out")
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--master", default="local[4]")
    ap.add_argument("--mode", default="encoder", choices=("encoder", "precomputed"))
    ap.add_argument("--partitions", type=int, default=0, help="default: one per core of the master")
    ap.add_argument("--max-queries", type=int, default=MAX_QUERIES)
    a = ap.parse_args(argv)
    spark = session(a.master, f"chip-job-b-{a.mode}")
    parts = a.partitions or spark.sparkContext.defaultParallelism
    qids, lists, info = run(spark, a.export_dir, a.ckpt, a.mode, parts, max_q=a.max_queries)
    save_neighbors(a.out, qids, lists, info)
    print(json.dumps(info))
    spark.stop()


if __name__ == "__main__":
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    main()
