"""Spark session and metrics helpers shared by both jobs."""
from __future__ import annotations

import json
import os
import sys
import urllib.request


def session(master: str = "local[4]", app: str = "chip-scale", extra: dict | None = None):
    """A SparkSession whose Python workers use this interpreter.  ``master`` is local[n] or yarn."""
    os.environ.setdefault("PYSPARK_PYTHON", sys.executable)
    os.environ.setdefault("PYSPARK_DRIVER_PYTHON", sys.executable)
    if os.name == "nt" and not os.environ.get("HADOOP_HOME"):
        # Spark's file utilities on Windows need winutils.exe (tools/hadoop/bin, see run_streaming)
        from .run_streaming import REPO, short
        home = REPO / "tools" / "hadoop"
        if (home / "bin" / "winutils.exe").exists():
            os.environ["HADOOP_HOME"] = short(home)
            os.environ["PATH"] = short(home / "bin") + os.pathsep + os.environ["PATH"]
    from pyspark.sql import SparkSession
    b = (SparkSession.builder.master(master).appName(app)
         .config("spark.ui.showConsoleProgress", "false")
         .config("spark.driver.memory", os.environ.get("CHIP_SPARK_DRIVER_MEM", "8g"))
         .config("spark.sql.shuffle.partitions", "16")
         .config("spark.python.worker.reuse", "true"))
    for k, v in (extra or {}).items():
        b = b.config(k, v)
    spark = b.getOrCreate()
    spark.sparkContext.setLogLevel("ERROR")
    return spark


class StageMetrics:
    """Shuffle / input totals of the stages run between ``start()`` and ``stop()``, from the Spark REST API."""

    def __init__(self, sc):
        self.sc = sc
        self.base = f"{sc.uiWebUrl}/api/v1/applications/{sc.applicationId}"
        self.seen: set[int] = set()

    def _stages(self) -> list[dict]:
        try:
            with urllib.request.urlopen(f"{self.base}/stages?status=complete", timeout=10) as r:
                return json.loads(r.read())
        except Exception:                       # UI disabled or unreachable: metrics are optional
            return []

    def start(self) -> None:
        self.seen = {s["stageId"] for s in self._stages()}

    def stop(self) -> dict:
        import time
        time.sleep(0.5)                         # the listener updates the REST store asynchronously
        new = [s for s in self._stages() if s["stageId"] not in self.seen]
        keys = ("shuffleWriteBytes", "shuffleReadBytes", "shuffleWriteRecords", "inputBytes",
                "executorRunTime")
        return {k: int(sum(s.get(k, 0) for s in new)) for k in keys} | {"stages": len(new)}
