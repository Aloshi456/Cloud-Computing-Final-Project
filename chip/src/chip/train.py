"""Train the CHIP projection heads on a frozen encoder, then calibrate.

Positives: for every case that was fixed, each state along the way (before attempt 1,
after the first failure, ...) is paired with the action that finally fixed it.
Hard negatives: the actions that were tried on that case and did not fix it.

Loss, following ``_clm_loss`` in this repo's ``train/finetune.py`` and the README's
hard-negative term:

* state -> action cross-entropy over the whole action taxonomy (it is a closed set of
  about 30, so every other action is a negative on every step),
* action -> state InfoNCE inside the batch, with all states that share an action
  treated as positives rather than false negatives,
* the hard-negative term: the fix against only that case's failed actions.

Cases are split by ``opened_at``: oldest 70% train, next 15% validation, newest 15% test.
The checkpoint uses the repo's format, so ``clm.heads.HeadPair`` loads it.
"""
from __future__ import annotations

import json
import math
import random

import numpy as np

from .calibrate import Calibration, fit_platt, tune_gate
from .config import Settings
from .service import Heads, Ranker, action_text, fix_of, plain_name
from .store import CaseStore
from .text import case_state

HEAD_CFG = dict(width=512, depth=3, activation="gelu", layernorm=True, residual=False)
PROJ_DIM = 256


def split_cases(cases: list[dict]) -> dict[str, list[str]]:
    """Time-ordered split over closed cases."""
    ids = [c["case_id"] for c in sorted(cases, key=lambda c: (c["opened_at"], c["case_id"]))
           if c.get("final_disposition")]
    n = len(ids)
    a, b = int(round(0.70 * n)), int(round(0.85 * n))
    return {"train": ids[:a], "val": ids[a:b], "test": ids[b:]}


def queries(cases: list[dict]) -> list[dict]:
    """One query per state of a fixed case: {case, state, fix, failed (hard negatives), position}."""
    out = []
    for c in cases:
        fix = fix_of(c)
        if not fix:
            continue                              # escalated: no known fix to learn from
        failed = [a["action_id"] for a in c["attempts"] if a["outcome"] != "fixed"]
        for pos in range(len(failed) + 1):
            out.append({"case": c, "fix": fix, "tried": failed[:pos], "failed": failed, "position": pos,
                        "state": {"case_id": c["case_id"], "platform": c["platform"],
                                  "firmware": c["firmware"], "test_stage": c["test_stage"],
                                  "failure_code": c["failure_code"], "log_text": c["log_text"],
                                  "slot": c.get("slot"), "tried": failed[:pos]}})
    return out


def train(settings: Settings, store: CaseStore, encoder, epochs: int = 200, batch: int = 64,
          lr: float = 2e-4, patience: int = 30, seed: int = 0, log=print) -> dict:
    import torch
    import torch.nn.functional as F
    from clm.heads import make_head

    torch.manual_seed(seed)
    random.seed(seed)
    cases = {c["case_id"]: c for c in store.cases(closed_only=True)}
    if len(cases) < 20:
        raise ValueError("need at least 20 closed cases to train; run `chip synth` first")
    split = split_cases(list(cases.values()))
    actions, sop_chunks = store.actions(), store.sop_chunks()
    action_ids = [a["action_id"] for a in actions]
    col = {a: i for i, a in enumerate(action_ids)}
    names = {a["action_id"]: plain_name(a["name"]) for a in actions}

    def tensors(case_ids):
        qs = queries([cases[i] for i in case_ids])
        texts = [case_state(q["case"], names, upto=q["position"]) for q in qs]
        S = torch.tensor(encoder.embed(texts), dtype=torch.float32)
        y = torch.tensor([col[q["fix"]] for q in qs], dtype=torch.long)
        hard = torch.zeros(len(qs), len(action_ids), dtype=torch.bool)
        for r, q in enumerate(qs):
            for a in q["failed"]:
                hard[r, col[a]] = True
        return S, y, hard

    A = torch.tensor(encoder.embed([action_text(a, sop_chunks) for a in actions]), dtype=torch.float32)
    S_tr, y_tr, h_tr = tensors(split["train"])
    S_va, y_va, h_va = tensors(split["val"])
    hidden = int(A.shape[1])
    log(f"[train] cases train {len(split['train'])} / val {len(split['val'])} / test {len(split['test'])}; "
        f"pairs train {len(y_tr)} / val {len(y_va)}; {len(action_ids)} actions; encoder {encoder.name} ({hidden}-d)")

    # States share one template, so their raw embeddings are nearly parallel.  Standardise
    # each input dimension on the training set; the affine map is folded into the first
    # linear layer when saving, so the checkpoint still takes raw encoder embeddings.
    def stats(X):
        return X.mean(0), X.std(0).clamp(min=1e-4)
    (mu_s, sd_s), (mu_a, sd_a) = stats(S_tr), stats(A)
    S_tr, S_va, A = (S_tr - mu_s) / sd_s, (S_va - mu_s) / sd_s, (A - mu_a) / sd_a

    def folded(head, mu, sd):
        sd_ = {k: v.detach().clone() for k, v in head.state_dict().items()}
        w = sd_["inp.weight"] / sd
        sd_["inp.bias"] = sd_["inp.bias"] - w @ mu
        sd_["inp.weight"] = w
        return sd_

    state_head = make_head(proj=PROJ_DIM, hidden=hidden, **HEAD_CFG)
    action_head = make_head(proj=PROJ_DIM, hidden=hidden, **HEAD_CFG)
    logit_scale = torch.nn.Parameter(torch.tensor(math.log(1 / 0.07)))
    params = list(state_head.parameters()) + list(action_head.parameters()) + [logit_scale]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.01)

    def losses(S, y, hard, train_mode: bool):
        zs = F.normalize(state_head(F.dropout(S, 0.1, train_mode)), dim=-1)
        za = F.normalize(action_head(A), dim=-1)
        logits = logit_scale.exp().clamp(max=100.0) * zs @ za.t()             # [B, n_actions]
        forward = F.cross_entropy(logits, y)
        # action -> state, multi-positive: every state in the batch with that fix is a positive
        present = torch.unique(y)
        target = (y.unsqueeze(0) == present.unsqueeze(1)).float()             # [P, B]
        target = target / target.sum(1, keepdim=True)
        backward = -(target * F.log_softmax(logits.t()[present], dim=1)).sum(1).mean()
        # hard negatives: the fix against only this case's failed actions
        rows = hard.any(1)
        if rows.any():
            keep = hard[rows].clone()
            keep[torch.arange(int(rows.sum())), y[rows]] = True
            hard_term = F.cross_entropy(logits[rows].masked_fill(~keep, float("-inf")), y[rows])
        else:
            hard_term = logits.new_zeros(())
        return (forward + backward) / 2 + 0.5 * hard_term, logits

    @torch.no_grad()
    def evaluate(S, y, hard):
        state_head.eval(); action_head.eval()
        loss, logits = losses(S, y, hard, False)
        state_head.train(); action_head.train()
        return {"loss": float(loss), "top1": float((logits.argmax(1) == y).float().mean())}

    def blob(epoch, metrics):
        return {"state_head": folded(state_head, mu_s, sd_s), "action_head": folded(action_head, mu_a, sd_a),
                "logit_scale": logit_scale.detach().clone(),
                "cfg": {**HEAD_CFG, "projection_dim": PROJ_DIM, "hidden_size": hidden,
                        "encoder_model": encoder.name, "epoch": epoch, "val_top1": metrics["top1"],
                        "val_loss": metrics["loss"]}}

    settings.data_dir.mkdir(parents=True, exist_ok=True)
    m0 = evaluate(S_va, y_va, h_va)
    best, best_epoch, stale, history = (m0["top1"], -m0["loss"]), 0, 0, [{"epoch": 0, **m0}]
    torch.save(blob(0, m0), settings.ckpt_path)
    g = torch.Generator().manual_seed(seed)
    for epoch in range(1, epochs + 1):
        total = n = 0
        for idx in torch.randperm(len(y_tr), generator=g).split(batch):
            if len(idx) < 2:
                continue
            loss, _ = losses(S_tr[idx], y_tr[idx], h_tr[idx], True)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            total += loss.item(); n += 1
        m = evaluate(S_va, y_va, h_va)
        history.append({"epoch": epoch, "train_loss": total / max(1, n), **m})
        score = (m["top1"], -m["loss"])
        if score > best:
            best, best_epoch, stale = score, epoch, 0
            torch.save(blob(epoch, m), settings.ckpt_path)
        else:
            stale += 1
        if epoch % 10 == 0 or stale == 0:
            log(f"[train] epoch {epoch:3d} train loss {total / max(1, n):.4f} "
                f"val loss {m['loss']:.4f} val top1 {m['top1']:.3f}")
        if stale >= patience:
            log(f"[train] early stop at epoch {epoch} (best {best_epoch})")
            break

    settings.split_path.write_text(json.dumps(split), encoding="utf-8")
    calibration = calibrate(settings, cases, split, actions, sop_chunks, encoder, log)
    return {"checkpoint": str(settings.ckpt_path), "best_epoch": best_epoch, "val_top1": best[0],
            "val_top1_before_training": m0["top1"], "pairs_train": len(y_tr), "pairs_val": len(y_va),
            "calibration": calibration.meta, "history": history}


def calibrate(settings: Settings, cases: dict[str, dict], split: dict, actions, sop_chunks, encoder,
              log=print) -> Calibration:
    """Fit ``p_success`` and the gate on validation queries, retrieving from training cases only."""
    ranker = Ranker(encoder, Heads(settings.ckpt_path), actions, sop_chunks,
                    [cases[i] for i in split["train"]], settings)
    X, y, scored = [], [], []
    for q in queries([cases[i] for i in split["val"]]):
        s = ranker.score(q["state"])
        X.append(s["features"])
        y.append(np.array([a == q["fix"] for a in s["candidates"]], dtype=np.float64))
        scored.append((q, s))
    X, y = np.concatenate(X), np.concatenate(y)
    weights, bias = fit_platt(X, y)
    ranker.calibration = Calibration(weights, bias, settings.min_top_similarity,
                                     settings.min_neighbor_agreement)
    rows = []
    for q, _ in scored:
        r = ranker.rank_actions(q["state"])
        rows.append({**r["signals"], "correct": r["actions"][0]["action_id"] == q["fix"]})
    gate = tune_gate(rows)
    cal = Calibration(weights, bias, gate["min_top_similarity"], gate["min_neighbor_agreement"],
                      meta={"fitted_on": "validation split, retrieval from training cases",
                            "n_pairs": int(len(y)), "n_queries": len(rows), "features": ["log_clm_prob",
                            "neighbor_success", "log1p_support"], "gate": gate})
    cal.save(settings.calib_path)
    log(f"[calibrate] {len(y)} (state, action) pairs from {len(rows)} validation queries; "
        f"gate: similarity >= {gate['min_top_similarity']}, agreement >= {gate['min_neighbor_agreement']} "
        f"-> fast path {gate['val_fast_share']:.0%} of validation queries at top-1 "
        f"{gate['val_fast_top1'] if gate['val_fast_top1'] is None else round(gate['val_fast_top1'], 3)}"
        f"{'' if gate['met_target'] else ' (TARGET NOT MET)'}")
    return cal
