"""Replay evaluation on the newest cases (the test split), which training never saw.

For every state of every fixed test case, each method ranks the untried actions and we
check whether the action that really fixed the case is ranked first / in the top three.

Methods
  frequency      most common fix for that failure code in the older cases
  raw_encoder    cosine between state and SOP text in the encoder's own space (no heads)
  clm            trained heads, softmax over ``scale * cosine``
  clm_calibrated the served ranking: CLM score + nearest resolved cases -> ``p_success``

Also reported: what the technicians did on the same cases, a reliability table for
``p_success``, and how the confidence gate splits the queries.
"""
from __future__ import annotations

import json
from collections import Counter, defaultdict

import numpy as np

from .calibrate import Calibration
from .config import Settings
from .service import Heads, Ranker
from .store import CaseStore
from .train import queries


def _hits(ranked_ids: list[str], fix: str) -> tuple[int, int]:
    return int(ranked_ids[:1] == [fix]), int(fix in ranked_ids[:3])


def evaluate(settings: Settings, store: CaseStore, encoder, llm_sample: int = 0, orchestrator=None,
             log=print) -> dict:
    if not settings.split_path.exists() or not settings.ckpt_path.exists():
        raise ValueError("no trained model: run `chip train` first")
    split = json.loads(settings.split_path.read_text(encoding="utf-8"))
    cases = {c["case_id"]: c for c in store.cases(closed_only=True)}
    older = [cases[i] for i in split["train"] + split["val"] if i in cases]
    test = [cases[i] for i in split["test"] if i in cases]
    actions, sop_chunks = store.actions(), store.sop_chunks()
    calibration = Calibration.load(settings.calib_path)

    raw = Ranker(encoder, Heads(None), actions, sop_chunks, [], settings)
    heads = Heads(settings.ckpt_path)
    clm = Ranker(encoder, heads, actions, sop_chunks, [], settings)
    full = Ranker(encoder, heads, actions, sop_chunks, older, settings, calibration)

    freq: dict[str, Counter] = defaultdict(Counter)
    for c in older:
        for a in c["attempts"]:
            if a["outcome"] == "fixed":
                freq[c["failure_code"]][a["action_id"]] += 1
    overall = Counter()
    for counter in freq.values():
        overall.update(counter)

    qs = queries(test)
    methods = ("frequency", "raw_encoder", "clm", "clm_calibrated")
    hits = {m: {"all": [0, 0, 0], "first": [0, 0, 0]} for m in methods}     # top1, top3, n
    reliability, gate = [], {"high": [0, 0], "low": [0, 0]}
    for q in qs:
        tried, fix = set(q["tried"]), q["fix"]
        by_freq = [a for a, _ in freq[q["state"]["failure_code"]].most_common() if a not in tried]
        by_freq += [a for a, _ in overall.most_common() if a not in tried and a not in by_freq]
        r_full = full.rank_actions(q["state"])
        ranked = {
            "frequency": by_freq,
            "raw_encoder": [a["action_id"] for a in raw.rank_actions(q["state"])["actions"]],
            "clm": [a["action_id"] for a in clm.rank_actions(q["state"])["actions"]],
            "clm_calibrated": [a["action_id"] for a in r_full["actions"]],
        }
        for m in methods:
            t1, t3 = _hits(ranked[m], fix)
            for bucket in ("all",) + (("first",) if q["position"] == 0 else ()):
                h = hits[m][bucket]
                h[0] += t1; h[1] += t3; h[2] += 1
        for a in r_full["actions"][:3]:
            reliability.append((a["p_success"], a["action_id"] == fix))
        g = gate[r_full["confidence"]]
        g[0] += r_full["actions"][0]["action_id"] == fix; g[1] += 1

    def rates(h):
        return {"top1": round(h[0] / h[2], 4) if h[2] else None,
                "top3": round(h[1] / h[2], 4) if h[2] else None, "n": h[2]}

    fixed_test = [c for c in test if c["final_disposition"] == "fixed"]
    first_try = sum(c["attempts"][0]["outcome"] == "fixed" for c in fixed_test)
    bins = []
    for lo in np.arange(0.0, 1.0, 0.2):
        sel = [(p, ok) for p, ok in reliability if lo <= p < lo + 0.2 or (lo == 0.8 and p == 1.0)]
        if sel:
            bins.append({"bin": f"{lo:.1f}-{lo + 0.2:.1f}", "n": len(sel),
                         "mean_p_success": round(float(np.mean([p for p, _ in sel])), 3),
                         "observed": round(float(np.mean([ok for _, ok in sel])), 3)})
    ece = sum(b["n"] * abs(b["mean_p_success"] - b["observed"]) for b in bins) / max(1, len(reliability))

    # escalated test cases have no known fix; report only how the gate treats them
    esc = [c for c in test if c["final_disposition"] == "escalated"]
    esc_low = 0
    for c in esc:
        state = {"platform": c["platform"], "firmware": c["firmware"], "test_stage": c["test_stage"],
                 "failure_code": c["failure_code"], "log_text": c["log_text"], "tried": []}
        esc_low += full.rank_actions(state)["confidence"] == "low"

    n_q = gate["high"][1] + gate["low"][1]
    report = {
        "data": "SYNTHETIC cases from chip.synth; these numbers do not describe real failures",
        "encoder": encoder.name,
        "cases": {"indexed_older": len(older), "test": len(test), "test_fixed": len(fixed_test),
                  "test_escalated": len(esc)},
        "queries": {"all_states": len(qs), "first_attempt": sum(q["position"] == 0 for q in qs)},
        "ranking": {m: {"first_attempt": rates(hits[m]["first"]), "all_states": rates(hits[m]["all"])}
                    for m in methods},
        "technician": {"first_attempt_fixed": round(first_try / len(fixed_test), 4) if fixed_test else None,
                       "n": len(fixed_test),
                       "note": "share of fixed test cases where the technician's first action was the fix"},
        "p_success_reliability": {"bins": bins, "ece": round(ece, 4), "n": len(reliability),
                                  "scope": "top-3 actions of clm_calibrated, all states"},
        "confidence_gate": {
            "thresholds": {"min_top_similarity": calibration.min_top_similarity,
                           "min_neighbor_agreement": calibration.min_neighbor_agreement},
            "fast_path_share": round(gate["high"][1] / n_q, 4) if n_q else None,
            "fast_path_top1": round(gate["high"][0] / gate["high"][1], 4) if gate["high"][1] else None,
            "low_confidence_top1": round(gate["low"][0] / gate["low"][1], 4) if gate["low"][1] else None,
            "n_high": gate["high"][1], "n_low": gate["low"][1],
            "escalated_cases_flagged_low": f"{esc_low}/{len(esc)}"},
    }

    if llm_sample and orchestrator is not None:
        report["llm_path"] = _llm_sample(orchestrator, full, qs, llm_sample, log)

    settings.eval_path.write_text(json.dumps(report, indent=1), encoding="utf-8")
    return report


def _llm_sample(orchestrator, ranker: Ranker, qs: list[dict], n: int, log) -> dict:
    """Run the LLM handoff on the first ``n`` low-confidence queries and compare top-1 with the CLM's."""
    low = [q for q in qs if ranker.rank_actions(q["state"])["confidence"] == "low"][:n]
    out = {"n": len(low), "llm_valid": 0, "llm_top1": 0, "clm_top1": 0, "llm_escalate": 0, "retries": 0}
    for i, q in enumerate(low):
        res = orchestrator.handoff(q["state"], ranker=ranker)
        clm_first = ranker.rank_actions(q["state"])["actions"][0]["action_id"]
        out["clm_top1"] += clm_first == q["fix"]
        out["retries"] += res["attempts"] - 1
        if res["path"] == "llm":
            out["llm_valid"] += 1
            out["llm_escalate"] += bool(res.get("escalate"))
            out["llm_top1"] += bool(res["actions"]) and res["actions"][0]["action_id"] == q["fix"]
        log(f"[eval] llm sample {i + 1}/{len(low)}: path {res['path']}")
    out["model"] = orchestrator.llm.model
    out["note"] = "llm_top1 counts only outputs that passed validation; invalid outputs fall back to the CLM list"
    return out


def format_report(r: dict) -> str:
    lines = [f"REPLAY EVALUATION  ({r['data']})",
             f"encoder {r['encoder']}; {r['cases']['indexed_older']} older cases indexed; "
             f"{r['cases']['test']} test cases ({r['cases']['test_fixed']} fixed, "
             f"{r['cases']['test_escalated']} escalated)", "",
             f"{'method':<16}{'first attempt':>26}{'all states':>26}",
             f"{'':<16}{'top1':>10}{'top3':>8}{'n':>8}{'top1':>10}{'top3':>8}{'n':>8}"]
    for m, v in r["ranking"].items():
        f, a = v["first_attempt"], v["all_states"]
        lines.append(f"{m:<16}{f['top1']:>10.3f}{f['top3']:>8.3f}{f['n']:>8}{a['top1']:>10.3f}{a['top3']:>8.3f}{a['n']:>8}")
    t = r["technician"]
    lines += ["", f"technician first action was the fix: {t['first_attempt_fixed']:.3f} (n={t['n']})", "",
              f"p_success reliability (ECE {r['p_success_reliability']['ece']}, "
              f"{r['p_success_reliability']['scope']}):"]
    for b in r["p_success_reliability"]["bins"]:
        lines.append(f"  {b['bin']}  n={b['n']:<5} predicted {b['mean_p_success']:.3f}  observed {b['observed']:.3f}")
    g = r["confidence_gate"]
    lines += ["", f"confidence gate (similarity >= {g['thresholds']['min_top_similarity']}, "
                  f"agreement >= {g['thresholds']['min_neighbor_agreement']}):",
              f"  fast path: {g['fast_path_share']:.1%} of queries (n={g['n_high']}), top-1 {g['fast_path_top1']}",
              f"  low confidence: n={g['n_low']}, CLM top-1 {g['low_confidence_top1']}",
              f"  escalated test cases flagged low: {g['escalated_cases_flagged_low']}"]
    if "llm_path" in r:
        l = r["llm_path"]
        lines += ["", f"LLM handoff sample ({l['model']}, {l['n']} low-confidence queries): "
                      f"{l['llm_valid']} valid outputs, LLM top-1 {l['llm_top1']}, CLM top-1 {l['clm_top1']}, "
                      f"{l['llm_escalate']} escalations, {l['retries']} retries"]
    return "\n".join(lines)
