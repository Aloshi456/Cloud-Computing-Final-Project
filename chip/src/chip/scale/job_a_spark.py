"""Job A on PySpark: success statistics per (failure_code, platform, firmware, action).

Variants (``--variant``):
  combine     RDD ``reduceByKey``: map-side combine, the Spark twin of a Hadoop combiner
  nocombine   RDD ``groupByKey`` then sum: every (fixed, 1) pair crosses the shuffle
  dataframe   DataFrame ``groupBy().agg(sum)``: Catalyst's partial aggregation (also combines)

The per-case rule and the output format come from ``stats_local``; the result is collected
(at most a few thousand keys) and written by the driver, so no Hadoop output committer is
needed on Windows.

    python -m chip.scale.job_a_spark cases.tsv out.tsv --master local[4] --variant combine
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from .sparkutil import StageMetrics, session
from .stats_local import case_pairs, format_row

VARIANTS = ("combine", "nocombine", "dataframe")


def run(spark, tsv_path: str, variant: str = "combine", partitions: int = 16) -> tuple[list[str], dict]:
    sc = spark.sparkContext
    metrics = StageMetrics(sc)
    metrics.start()
    t0 = time.perf_counter()
    lines = sc.textFile(str(tsv_path), minPartitions=partitions)
    pairs = lines.flatMap(case_pairs)                              # (key, fixed)
    if variant == "combine":
        counts = (pairs.map(lambda kv: (kv[0], (kv[1], 1)))
                  .reduceByKey(lambda a, b: (a[0] + b[0], a[1] + b[1]), numPartitions=partitions)
                  .collect())
    elif variant == "nocombine":
        counts = (pairs.map(lambda kv: (kv[0], (kv[1], 1)))
                  .groupByKey(numPartitions=partitions)
                  .mapValues(lambda vs: (sum(v[0] for v in vs), sum(v[1] for v in vs)))
                  .collect())
    elif variant == "dataframe":
        from pyspark.sql import functions as F
        df = pairs.toDF(["key", "fixed"])
        counts = [(r["key"], (int(r["fixed"]), int(r["tried"])))
                  for r in df.groupBy("key").agg(F.sum("fixed").alias("fixed"),
                                                  F.count("*").alias("tried")).collect()]
    else:
        raise ValueError(f"variant must be one of {VARIANTS}")
    rows = sorted(format_row(k, f, t) for k, (f, t) in counts)
    seconds = time.perf_counter() - t0
    return rows, {"seconds": round(seconds, 4), "keys": len(rows), **metrics.stop()}


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("tsv"); ap.add_argument("out")
    ap.add_argument("--master", default="local[4]")
    ap.add_argument("--variant", default="combine", choices=VARIANTS)
    ap.add_argument("--partitions", type=int, default=16)
    a = ap.parse_args(argv)
    spark = session(a.master, f"chip-job-a-{a.variant}")
    rows, info = run(spark, a.tsv, a.variant, a.partitions)
    Path(a.out).write_text("\n".join(rows) + "\n", encoding="utf-8")
    print(json.dumps(info))
    spark.stop()


if __name__ == "__main__":
    main()
