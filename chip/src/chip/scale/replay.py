"""Replay accuracy with neighbours supplied by Job B.

Runs the served ranking (``clm_calibrated``: CLM score + nearest resolved cases -> p_success)
over the replay queries of ``chip.evaluate``, but takes each query's k nearest cases from a
neighbors.json written by ``knn_local`` or ``job_b_spark`` instead of the in-process index.
If the distributed retrieval is right, top-1 / top-3 equal the numbers in eval_report.json.

    python -m chip.scale.replay neighbors.json [--data-dir chip/data]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from ..calibrate import Calibration
from ..config import Settings
from ..encoder import make_encoder
from ..service import Heads, Ranker
from ..store import CaseStore
from ..train import queries
from .knn import load_neighbors


class InjectedRanker(Ranker):
    """A Ranker whose neighbour search is replaced by precomputed (index, similarity) lists."""

    def __init__(self, *a, injected: dict[str, list[tuple[int, float]]], **kw):
        super().__init__(*a, **kw)
        self.injected, self._current, self.used = injected, None, 0

    def score(self, state, exclude=None):
        self._current = state.get("case_id")
        return super().score(state, exclude)

    def _neighbors(self, zq, k, exclude=None):
        if self._current in self.injected:
            self.used += 1
            return self.injected[self._current][:k]
        return super()._neighbors(zq, k, exclude)


def replay(neighbors_path: str | Path, settings: Settings | None = None) -> dict:
    settings = settings or Settings()
    split = json.loads(settings.split_path.read_text(encoding="utf-8"))
    store = CaseStore(settings.db_path)
    cases = {c["case_id"]: c for c in store.cases(closed_only=True)}
    older = [cases[i] for i in split["train"] + split["val"] if i in cases]
    test = [cases[i] for i in split["test"] if i in cases]
    encoder = make_encoder(settings)
    injected = load_neighbors(neighbors_path)
    ranker = InjectedRanker(encoder, Heads(settings.ckpt_path), store.actions(), store.sop_chunks(), older,
                            settings, Calibration.load(settings.calib_path), injected=injected)
    # Job B's global index is the time-ordered position over all closed cases; train + val come first,
    # so it equals the Ranker's row number.  Check that instead of assuming it.
    for lst in injected.values():
        for i, _ in lst:
            assert i < len(ranker.case_ids), f"neighbour index {i} is outside the train+val index"
    hits = {"first": [0, 0, 0], "all": [0, 0, 0]}
    for q in queries(test):
        ranked = [a["action_id"] for a in ranker.rank_actions(q["state"])["actions"]]
        t1, t3 = int(ranked[:1] == [q["fix"]]), int(q["fix"] in ranked[:3])
        for b in ("all",) + (("first",) if q["position"] == 0 else ()):
            hits[b][0] += t1; hits[b][1] += t3; hits[b][2] += 1

    def rates(h):
        return {"top1": round(h[0] / h[2], 4), "top3": round(h[1] / h[2], 4), "n": h[2]}

    out = {"first_attempt": rates(hits["first"]), "all_states": rates(hits["all"]),
           "neighbor_lookups_injected": ranker.used}
    if settings.eval_path.exists():
        ref = json.loads(settings.eval_path.read_text(encoding="utf-8"))["ranking"]["clm_calibrated"]
        out["eval_report"] = ref
        out["matches_eval_report"] = ref == {"first_attempt": out["first_attempt"], "all_states": out["all_states"]}
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("neighbors")
    ap.add_argument("--data-dir", default=None)
    a = ap.parse_args()
    s = Settings(data_dir=Path(a.data_dir)) if a.data_dir else Settings()
    print(json.dumps(replay(a.neighbors, s), indent=1))
