"""Pieces of Job B (similar-case retrieval) shared by the single-node reference and the Spark job.

Retrieval follows ``Ranker._neighbors`` exactly:

* index   every closed case of the train + val split, by its *initial* state text
          (``build_state(..., tried=())``), encoded with bge-base, L2-normalised (768-d),
          then passed through the trained state head (256-d, L2-normalised)
* query   the initial state of a test case, encoded the same way
* score   dot product in float32, top-k by (-similarity, global index): the same order as
          ``np.argsort(-sims, kind="stable")`` over the index in time order

Per-partition top-k lists merge associatively (``merge``), which is what makes this a
Selection job: each partition keeps k candidates per query and one reduce merges them.
"""
from __future__ import annotations

import heapq
import json
from pathlib import Path

import numpy as np

from ..text import build_state

K = 15                      # Settings.k_neighbors: what Ranker.score uses
MAX_QUERIES = 1000


def state_text(row: dict) -> str:
    return build_state(row["platform"], row["firmware"], row["test_stage"], row["failure_code"],
                       row["log_text"], ())


def select_queries(rows: list[dict], max_q: int = MAX_QUERIES) -> list[dict]:
    """Fixed test cases (the replay queries), evenly spaced down to ``max_q``."""
    test = [r for r in rows if r["split"] == "test" and r["final_disposition"] == "fixed"]
    if len(test) <= max_q:
        return test
    step = len(test) / max_q
    return [test[int(i * step)] for i in range(max_q)]


class Projector:
    """The trained state head, in numpy: [n, 768] -> [n, 256] L2-normalised float32."""

    def __init__(self, ckpt: str | Path):
        from clm.heads import HeadPair
        self.pair = HeadPair("chip", str(ckpt), "cpu").ensure()

    def __call__(self, x: np.ndarray) -> np.ndarray:
        return self.pair.project_states(np.ascontiguousarray(x, dtype=np.float32)).cpu().numpy().astype(np.float32)


def local_topk(zs: np.ndarray, idx: np.ndarray, zq: np.ndarray, k: int = K) -> list[list[tuple[float, int]]]:
    """Top-k per query over one block of the index -> per query [(-sim, idx)] ascending."""
    sims = zq @ zs.T                                       # [Q, n] float32
    n = sims.shape[1]
    out = []
    for q in range(sims.shape[0]):
        row = sims[q]
        if n > k:
            # cut at the k-th largest value, keeping every tie at the boundary
            kth = np.partition(row, n - k)[n - k]
            cand = np.nonzero(row >= kth)[0]
        else:
            cand = np.arange(n)
        best = sorted(zip((-row[cand]).tolist(), idx[cand].tolist()))[:k]
        out.append(best)
    return out


def merge(a: list[tuple[float, int]], b: list[tuple[float, int]], k: int = K) -> list[tuple[float, int]]:
    """Merge two sorted top-k lists: commutative and associative, so it is a valid reduce."""
    return list(heapq.merge(a, b))[:k]


def save_neighbors(path: str | Path, query_ids: list[str], lists: list[list[tuple[float, int]]], meta: dict) -> None:
    Path(path).write_text(json.dumps({"meta": meta, "queries": [
        {"case_id": c, "neighbors": [[int(i), float(-ns)] for ns, i in lst]}
        for c, lst in zip(query_ids, lists)]}), encoding="utf-8")


def load_neighbors(path: str | Path) -> dict[str, list[tuple[int, float]]]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    return {q["case_id"]: [(int(i), float(s)) for i, s in q["neighbors"]] for q in data["queries"]}


def compare(ref: dict[str, list[tuple[int, float]]], got: dict[str, list[tuple[int, float]]],
            tol: float = 1e-5) -> dict:
    """Same top-k?  ``exact``: identical id lists.  ``tie_ok``: differences only between
    cases whose similarities are within ``tol`` (float noise from a different BLAS order)."""
    exact = tie_ok = 0
    bad: list[str] = []
    for cid, r in ref.items():
        g = got.get(cid)
        if g is None:
            bad.append(cid)
            continue
        if [i for i, _ in r] == [i for i, _ in g]:
            exact += 1
            continue
        if len(r) == len(g) and all(abs(a[1] - b[1]) <= tol for a, b in zip(r, g)):
            boundary = r[-1][1]
            diff = {i for i, _ in r} ^ {i for i, _ in g}
            sims = {i: s for i, s in r + g}
            if all(abs(sims[i] - boundary) <= tol for i in diff):
                tie_ok += 1
                continue
        bad.append(cid)
    return {"queries": len(ref), "exact": exact, "tie_equivalent": tie_ok, "mismatched": len(bad),
            "mismatched_ids": bad[:10]}
