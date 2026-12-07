"""Job B, single-node reference: the same retrieval ``Ranker._neighbors`` does, over one export.

Modes
  encoder       encode the index with bge-base in this process (CPU by default; all cores)
  precomputed   read ``embeddings.parquet`` (from ``precompute``) and run only the head + top-k

The output (neighbors.json) is what the Spark job must reproduce.

    python -m chip.scale.knn_local data_scale/10000/export out.json --ckpt data/chip_head.pt --mode encoder
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from .knn import K, MAX_QUERIES, Projector, save_neighbors, select_queries, state_text
from .precompute import read_vectors


def load_rows(export_dir: Path) -> list[dict]:
    import pyarrow.parquet as pq
    return pq.read_table(export_dir / "cases.parquet",
                         columns=["idx", "case_id", "split", "platform", "firmware", "test_stage",
                                  "failure_code", "log_text", "final_disposition"]).to_pylist()


def run(export_dir: str | Path, ckpt: str | Path, mode: str = "encoder", device: str = "cpu",
        k: int = K, max_q: int = MAX_QUERIES, batch: int = 32) -> tuple[list[str], list, dict]:
    export_dir = Path(export_dir)
    t_all = time.perf_counter()
    rows = load_rows(export_dir)
    index = [r for r in rows if r["split"] in ("train", "val")]
    qrows = select_queries(rows, max_q)
    t = {}
    s = time.perf_counter()
    proj = Projector(ckpt)
    if mode == "encoder":
        from ..encoder import LocalEncoder
        enc = LocalEncoder(batch=batch, device=device)
        enc._load()
        t["model_load"] = time.perf_counter() - s
        s = time.perf_counter()
        xq = enc.embed([state_text(r) for r in qrows])
        xs = enc.embed([state_text(r) for r in index])
        t["embed"] = time.perf_counter() - s
    elif mode == "precomputed":
        idx, vecs = read_vectors(export_dir / "embeddings.parquet")
        t["model_load"] = time.perf_counter() - s           # head only + reading the vectors
        s = time.perf_counter()
        pos = {int(i): j for j, i in enumerate(idx)}
        xs = vecs[[pos[r["idx"]] for r in index]]
        xq = vecs[[pos[r["idx"]] for r in qrows]]
        t["embed"] = time.perf_counter() - s                # a lookup, no model
    else:
        raise ValueError("mode must be encoder or precomputed")
    s = time.perf_counter()
    zs, zq = proj(xs), proj(xq)
    t["project"] = time.perf_counter() - s
    s = time.perf_counter()
    ids = np.array([r["idx"] for r in index], dtype=np.int64)
    lists = []
    for q0 in range(0, len(qrows), 64):                     # 64 queries at a time bounds memory at 1M
        sims = zq[q0:q0 + 64] @ zs.T                        # float32, as in Ranker
        order = np.argsort(-sims, axis=1, kind="stable")[:, :k]
        lists += [[(-float(sims[q, j]), int(ids[j])) for j in order[q]] for q in range(sims.shape[0])]
    t["topk"] = time.perf_counter() - s
    t["total"] = time.perf_counter() - t_all
    info = {"mode": mode, "device": device, "index": len(index), "queries": len(qrows), "k": k,
            **{f"{a}_s": round(b, 4) for a, b in t.items()}}
    return [r["case_id"] for r in qrows], lists, info


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("export_dir"); ap.add_argument("out")
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--mode", default="encoder", choices=("encoder", "precomputed"))
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--max-queries", type=int, default=MAX_QUERIES)
    a = ap.parse_args(argv)
    qids, lists, info = run(a.export_dir, a.ckpt, a.mode, a.device, max_q=a.max_queries)
    save_neighbors(a.out, qids, lists, info)
    print(json.dumps(info))


if __name__ == "__main__":
    main()
