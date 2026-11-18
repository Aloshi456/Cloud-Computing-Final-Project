"""Turn ranking scores into ``p_success`` and choose the confidence-gate thresholds.

``p_success`` is a logistic model (Platt scaling) over three features of a
(state, action) pair: the log of the CLM softmax probability, the smoothed success
fraction of that action among the nearest resolved cases, and log(1 + support).
It is fitted on the validation split, never on the cases the heads were trained on.
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

FEATURES = ("log_clm_prob", "neighbor_success", "log1p_support")


@dataclass
class Calibration:
    weights: list[float]
    bias: float
    min_top_similarity: float
    min_neighbor_agreement: float
    meta: dict = field(default_factory=dict)

    def p(self, feats: np.ndarray) -> np.ndarray:
        z = feats @ np.asarray(self.weights, dtype=np.float64) + self.bias
        return 1.0 / (1.0 + np.exp(-z))

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(asdict(self), indent=1), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "Calibration":
        return cls(**json.loads(Path(path).read_text(encoding="utf-8")))


def fit_platt(X: np.ndarray, y: np.ndarray, l2: float = 1e-2) -> tuple[list[float], float]:
    """Logistic regression by L-BFGS -> (weights, bias)."""
    import torch
    Xt = torch.tensor(X, dtype=torch.float64)
    yt = torch.tensor(y, dtype=torch.float64)
    w = torch.zeros(X.shape[1], dtype=torch.float64, requires_grad=True)
    b = torch.zeros(1, dtype=torch.float64, requires_grad=True)
    opt = torch.optim.LBFGS([w, b], lr=0.5, max_iter=300, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        loss = torch.nn.functional.binary_cross_entropy_with_logits(Xt @ w + b, yt) + l2 * (w ** 2).sum()
        loss.backward()
        return loss

    opt.step(closure)
    return w.detach().tolist(), float(b.detach())


def tune_gate(rows: list[dict], target_precision: float = 0.90, min_share: float = 0.10) -> dict:
    """Pick (min_top_similarity, min_neighbor_agreement) on validation queries.

    ``rows``: one per query with ``top_similarity``, ``neighbor_agreement``,
    ``sop_covered`` and ``correct`` (the top action was the real fix).  Choose the
    thresholds that send the most queries down the fast path while the fast path's
    top-1 accuracy stays at or above ``target_precision``.  If no setting reaches the
    target, take the most accurate one that still covers ``min_share`` of queries and
    say so in the result.
    """
    n = len(rows)
    if n == 0:
        return {"min_top_similarity": 0.8, "min_neighbor_agreement": 0.6, "met_target": False,
                "val_fast_share": 0.0, "val_fast_top1": None, "n": 0}
    sims = sorted({round(float(q), 3) for q in np.quantile([r["top_similarity"] for r in rows],
                                                             np.linspace(0, 0.9, 19))})
    agrees = [0.0, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
    best = fallback = None
    for s in sims:
        for a in agrees:
            fast = [r for r in rows if r["sop_covered"] and r["top_similarity"] >= s
                    and r["neighbor_agreement"] >= a]
            if len(fast) < max(1, min_share * n):
                continue
            prec, share = sum(r["correct"] for r in fast) / len(fast), len(fast) / n
            cand = {"min_top_similarity": s, "min_neighbor_agreement": a, "val_fast_share": share,
                    "val_fast_top1": prec, "n": n}
            if prec >= target_precision and (best is None or share > best["val_fast_share"]):
                best = cand
            if fallback is None or prec > fallback["val_fast_top1"]:
                fallback = cand
    chosen = best or fallback or {"min_top_similarity": 0.8, "min_neighbor_agreement": 0.6,
                                  "val_fast_share": 0.0, "val_fast_top1": None, "n": n}
    return {**chosen, "met_target": best is not None, "target_precision": target_precision}
