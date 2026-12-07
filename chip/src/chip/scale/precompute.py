"""Encode every closed case's initial state once (GPU if present) -> embeddings.parquet.

Columns: idx (int64), vec (binary, 768 float32), written as a dataset directory of part
files (older runs wrote a single file; both are read the same way).  Row groups are small so Spark can split
the file into as many partitions as there are workers.  The wall time of this run is also
the "single machine with a GPU" baseline for Job B's embedding phase.

    python -m chip.scale.precompute data_scale/100000/export [--cache data/embedding_cache.sqlite]
"""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np

from .knn import state_text

ROW_GROUP = 8192


def precompute(export_dir: str | Path, model: str = "BAAI/bge-base-en-v1.5", batch: int = 128,
               cache: str | None = None, chunk: int = 32768, log=print) -> dict:
    import pyarrow as pa
    import pyarrow.parquet as pq
    from ..encoder import CachedEncoder, LocalEncoder

    export_dir = Path(export_dir)
    table = pq.read_table(export_dir / "cases.parquet",
                          columns=["idx", "platform", "firmware", "test_stage", "failure_code", "log_text"])
    enc = LocalEncoder(model, batch=batch)
    t_load = time.perf_counter()
    enc._load()
    t_load = time.perf_counter() - t_load
    if cache:
        enc = CachedEncoder(enc, cache)
    schema = pa.schema([("idx", pa.int64()), ("vec", pa.binary(768 * 4))])
    # One part file per chunk inside embeddings.parquet/ (a parquet dataset directory), so an
    # interrupted run resumes at the first missing chunk.  Per-chunk GPU seconds are kept so
    # the total embed time is still known after a resume.
    out = export_dir / "embeddings.parquet"
    if out.is_file():
        out.unlink()
    out.mkdir(exist_ok=True)
    timing_path = out / "_timing.json"
    timing = json.loads(timing_path.read_text()) if timing_path.exists() else {}
    n = table.num_rows
    t0 = time.perf_counter()
    for start in range(0, n, chunk):
        part = out / f"part-{start // chunk:05d}.parquet"
        if part.exists() and str(start) in timing:
            if _part_ok(part, min(chunk, n - start)):
                continue
            log(f"[precompute] {part.name} is damaged (crash?), encoding it again")
            part.unlink()
        rows = table.slice(start, chunk).to_pylist()
        s = time.perf_counter()
        vecs = enc.embed([state_text(r) for r in rows]).astype(np.float32)
        timing[str(start)] = time.perf_counter() - s
        tmp = out / f".{part.name}.tmp"                     # dot prefix: ignored by pyarrow and Spark
        pq.write_table(pa.table({"idx": [r["idx"] for r in rows], "vec": [v.tobytes() for v in vecs]},
                                schema=schema), str(tmp), row_group_size=ROW_GROUP)
        # fsync before the rename: after an OS crash (not just a killed process) NTFS can keep
        # the rename but not the data, leaving a NUL-filled part that looks finished.
        _fsync(tmp)
        tmp.replace(part)
        _write_durable(timing_path, json.dumps(timing))
        log(f"[precompute] {min(n, start + chunk)}/{n}  {len(rows) / timing[str(start)]:.0f}/s")
    info = {"rows": n, "model": model, "device": getattr(enc, "inner", enc)._device, "cached": bool(cache),
            "model_load_seconds": round(t_load, 2), "embed_seconds": round(sum(timing.values()), 2),
            "bytes": sum(f.stat().st_size for f in out.glob("part-*.parquet")),
            "wall_seconds_this_run": round(time.perf_counter() - t0, 2)}
    (export_dir / "embeddings.json").write_text(json.dumps(info, indent=1), encoding="utf-8")
    log(f"[precompute] {json.dumps(info)}")
    return info


def _fsync(path: Path) -> None:
    with open(path, "rb+") as f:
        os.fsync(f.fileno())


def _write_durable(path: Path, text: str) -> None:
    tmp = path.with_name(f".{path.name}.tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        f.write(text)
        f.flush()
        os.fsync(f.fileno())
    tmp.replace(path)


def _part_ok(path: Path, rows: int) -> bool:
    """A finished part has a readable parquet footer with the expected row count."""
    import pyarrow.parquet as pq
    try:
        return pq.ParquetFile(path).metadata.num_rows == rows
    except Exception:
        return False


def read_vectors(path: str | Path) -> tuple[np.ndarray, np.ndarray]:
    """-> (idx [n] int64, vecs [n, 768] float32) in idx order."""
    import pyarrow.parquet as pq
    t = pq.read_table(path)
    idx = t.column("idx").to_numpy()
    vecs = np.frombuffer(b"".join(t.column("vec").to_pylist()), dtype=np.float32).reshape(len(idx), -1)
    order = np.argsort(idx, kind="stable")
    return idx[order], vecs[order]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("export_dir")
    ap.add_argument("--cache", default=None, help="reuse an embedding_cache.sqlite (CachedEncoder)")
    ap.add_argument("--batch", type=int, default=128)
    a = ap.parse_args()
    precompute(a.export_dir, batch=a.batch, cache=a.cache)
