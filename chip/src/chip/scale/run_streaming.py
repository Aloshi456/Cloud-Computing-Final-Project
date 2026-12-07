"""Run Job A with Hadoop Streaming and return its runtime and counters.

Local mode (default) uses the Hadoop install in ``tools/hadoop`` with the local job runner
and the local file system; ``--maps`` sets how many map tasks run at once.  On EMR the
same mapper/combiner/reducer are submitted by ``emr/steps.json`` instead.

    python -m chip.scale.run_streaming cases.tsv out_dir [--no-combiner] [--maps 4]
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

from .stats_local import read_table

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[3]                       # .../CLM
STREAMING = HERE / "streaming"


def short(path: str | Path) -> str:
    """Windows 8.3 path: Hadoop's .cmd scripts break on spaces."""
    p = str(path)
    if os.name != "nt" or " " not in p:
        return p
    import ctypes
    buf = ctypes.create_unicode_buffer(1024)
    ctypes.windll.kernel32.GetShortPathNameW(p, buf, 1024)
    return buf.value or p


def uri(path: str | Path) -> str:
    """file:/// URI with forward slashes, the form Hadoop's option parser accepts on Windows."""
    p = short(Path(path).resolve()).replace("\\", "/")
    return f"file:///{p}" if os.name == "nt" else f"file://{p}"


def hadoop_env() -> tuple[dict, str]:
    home = Path(os.environ.get("CHIP_HADOOP_HOME", REPO / "tools" / "hadoop"))
    env = dict(os.environ)
    env["HADOOP_HOME"] = short(home)
    if env.get("JAVA_HOME"):
        env["JAVA_HOME"] = short(env["JAVA_HOME"].rstrip("\\/"))
    env["PATH"] = short(home / "bin") + os.pathsep + env["PATH"]
    exe = home / "bin" / ("hadoop.cmd" if os.name == "nt" else "hadoop")
    return env, short(exe)


_COUNTERS = {"Map input records": "map_in", "Map output records": "map_out",
             "Map output bytes": "map_out_bytes", "Map output materialized bytes": "map_materialized_bytes",
             "Combine input records": "combine_in", "Combine output records": "combine_out",
             "Reduce input records": "reduce_in", "Reduce shuffle bytes": "shuffle_bytes",
             "Reduce output records": "reduce_out"}


def _java_cmd(env: dict, hadoop: str) -> list[str]:
    """``java -cp <hadoop classpath> RunJar``: bypasses hadoop.cmd, whose batch parsing splits ',' and '='."""
    cp = subprocess.run([hadoop, "classpath"], env=env, capture_output=True, text=True).stdout.strip()
    java = str(Path(env["JAVA_HOME"]) / "bin" / "java") if env.get("JAVA_HOME") else "java"
    home = env["HADOOP_HOME"]
    return [java, "-Xmx2g", f"-Dhadoop.home.dir={home}", f"-Djava.library.path={home}{os.sep}bin",
            "-cp", cp, "org.apache.hadoop.util.RunJar"]


def _stage() -> Path:
    """Copy the job's scripts into one folder (on EMR, ``-files`` ships the same folder to every task)."""
    d = REPO / "tools" / "stage" / "chipjob"
    d.mkdir(parents=True, exist_ok=True)
    for f in ("mapper.py", "combiner.py", "reducer.py", "_common.py"):
        shutil.copy2(STREAMING / f, d / f)
    shutil.copy2(HERE / "stats_local.py", d / "stats_local.py")
    return d


def split_input(tsv: str | Path, parts: int) -> Path:
    """Lay the input out as ``parts`` files of whole lines (cached next to it).

    In local mode Hadoop's split settings do not take effect on the old-API streaming
    input format, so one file per worker plays the role HDFS blocks play on a cluster:
    Hadoop makes one split per file.  Done once, outside the timed run.
    """
    tsv = Path(tsv)
    if parts <= 1:
        return tsv
    d = tsv.parent / f"{tsv.stem}_split{parts}"
    if (d / "_DONE").exists():
        return d
    shutil.rmtree(d, ignore_errors=True)
    d.mkdir()
    size = tsv.stat().st_size
    with open(tsv, "rb") as f:
        for i in range(parts):
            chunk = f.read(size // parts) if i < parts - 1 else f.read()
            if i < parts - 1:
                chunk += f.readline()                 # finish the line so no case is cut in two
            (d / f"part-{i:05d}.tsv").write_bytes(chunk)
    (d / "_DONE").write_text("")
    return d


def run(tsv: str | Path, out_dir: str | Path, combiner: bool = True, maps: int = 4, reducers: int = 1) -> tuple[list[str], dict]:
    env, hadoop = hadoop_env()
    jar = next((Path(env["HADOOP_HOME"]) / "share" / "hadoop" / "tools" / "lib").glob("hadoop-streaming-*.jar"))
    out_dir = Path(out_dir)
    shutil.rmtree(out_dir, ignore_errors=True)
    py = short(sys.executable).replace("\\", "/")
    stage = short(_stage()).replace("\\", "/")   # local mode: one machine, so absolute script paths
    src = split_input(tsv, maps)
    cmd = _java_cmd(env, hadoop) + [short(jar),
           "-D", "mapreduce.framework.name=local", "-D", "fs.defaultFS=file:///",
           "-D", f"mapreduce.local.map.tasks.maximum={maps}",
           "-D", f"mapreduce.job.reduces={reducers}",
           "-D", "fs.local.block.size=1073741824",   # one split per input file
           "-D", "mapreduce.map.output.compress=false",
           "-input", uri(src) + ("/part-*" if src.is_dir() else ""), "-output", uri(out_dir.parent) + "/" + out_dir.name,
           "-mapper", f"{py} {stage}/mapper.py", "-reducer", f"{py} {stage}/reducer.py"]
    if combiner:
        cmd += ["-combiner", f"{py} {stage}/combiner.py"]
    t0 = time.perf_counter()
    proc = subprocess.run(cmd, env=env, capture_output=True, text=True, cwd=str(STREAMING))
    seconds = time.perf_counter() - t0
    log = proc.stdout + proc.stderr
    if proc.returncode != 0 or not (out_dir / "_SUCCESS").exists():
        raise RuntimeError(f"hadoop streaming failed ({proc.returncode}):\n{log[-4000:]}")
    counters = {}
    for name, key in _COUNTERS.items():
        m = re.search(rf"\b{re.escape(name)}=(\d+)", log)
        if m:
            counters[key] = int(m.group(1))
    m = re.search(r"number of splits:(\d+)", log)
    counters["map_tasks"] = int(m.group(1)) if m else None
    return read_table(out_dir), {"seconds": round(seconds, 4), **counters}


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("tsv"); ap.add_argument("out_dir")
    ap.add_argument("--no-combiner", action="store_true")
    ap.add_argument("--maps", type=int, default=4)
    a = ap.parse_args(argv)
    rows, info = run(a.tsv, a.out_dir, not a.no_combiner, a.maps)
    print(json.dumps({"keys": len(rows), **info}))


if __name__ == "__main__":
    main()
