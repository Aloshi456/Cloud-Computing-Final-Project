"""The CLM service: ``embed``, ``similar_cases``, ``rank_actions``, ``confidence``.

``Ranker`` holds the maths over a fixed set of indexed cases, so the replay evaluation
can build one on the training cases only.  ``ClmService`` is a Ranker over every closed
case in the store, kept current as cases close.

Scoring a (state, action) pair is the CLM primitive from this repo: the state goes
through the state head, the action's SOP text through the action head, and the score is
``scale * cosine``.  ``p_success`` then combines that score with what happened in the
nearest resolved cases (see ``calibrate.py``).
"""
from __future__ import annotations

import threading
from pathlib import Path

import numpy as np

from .calibrate import Calibration
from .config import Settings
from .store import CaseStore
from .text import build_state, case_state, render_name

RAW_SCALE = 20.0


class Heads:
    """Projection heads from a checkpoint in this repo's format, or the identity (raw encoder space)."""

    def __init__(self, path: str | Path | None = None):
        self.pair = None
        if path is not None:
            from clm.heads import HeadPair
            self.pair = HeadPair("chip", str(path), "cpu").ensure()

    @property
    def scale(self) -> float:
        return self.pair.ensure().scale if self.pair else RAW_SCALE

    def states(self, x: np.ndarray) -> np.ndarray:
        return self.pair.project_states(x).cpu().numpy() if self.pair else x

    def actions(self, x: np.ndarray) -> np.ndarray:
        return self.pair.project_actions(x).cpu().numpy() if self.pair else x


def plain_name(name: str) -> str:
    return render_name(name, None)


def action_text(action: dict, sop_chunks: dict[str, dict]) -> str:
    """What the action head reads: the SOP chunk when there is one, else name + description."""
    chunk = sop_chunks.get(action.get("sop") or "")
    if chunk:
        return chunk["text"]
    return f"{plain_name(action['name'])}. When to apply: {action.get('description') or ''}".strip()


def fix_of(case: dict) -> str | None:
    for a in case.get("attempts") or []:
        if a["outcome"] == "fixed":
            return a["action_id"]
    return None


class Ranker:
    def __init__(self, encoder, heads: Heads, actions: list[dict], sop_chunks: dict[str, dict],
                 cases: list[dict], settings: Settings, calibration: Calibration | None = None):
        self.encoder, self.heads, self.settings, self.calibration = encoder, heads, settings, calibration
        self.actions = {a["action_id"]: a for a in actions}
        self.action_ids = list(self.actions)
        self.names = {aid: plain_name(a["name"]) for aid, a in self.actions.items()}
        self.sop_chunks = sop_chunks
        self._col = {aid: i for i, aid in enumerate(self.action_ids)}
        self.za = heads.actions(encoder.embed([action_text(self.actions[a], sop_chunks) for a in self.action_ids]))
        self._lock = threading.RLock()
        self.case_ids: list[str] = []
        self.case_meta: list[dict] = []
        self.zs = np.zeros((0, self.za.shape[1]), dtype=np.float32)
        self.add_cases(cases)

    # ------------------------------------------------------------------ index
    def add_cases(self, cases: list[dict]) -> None:
        """Index closed cases by their initial state (symptoms, before any attempt)."""
        known = set(self.case_ids)
        cases = [c for c in cases if c.get("final_disposition") and c["case_id"] not in known]
        if not cases:
            return
        z = self.heads.states(self.encoder.embed([case_state(c, self.names, include_tried=False) for c in cases]))
        with self._lock:
            self.zs = np.concatenate([self.zs, z.astype(np.float32)])
            for c in cases:
                self.case_ids.append(c["case_id"])
                self.case_meta.append({
                    "case_id": c["case_id"], "failure_code": c.get("failure_code"),
                    "platform": c.get("platform"), "firmware": c.get("firmware"),
                    "final_disposition": c["final_disposition"], "fix": fix_of(c),
                    "attempted": {a["action_id"]: a["outcome"] for a in c.get("attempts") or []}})

    # ------------------------------------------------------------------ state
    def state_texts(self, state: dict) -> tuple[str, str]:
        """-> (state with the tried actions, state without them)."""
        tried = [self.names.get(a, a) for a in state.get("tried") or []]
        args = (state.get("platform"), state.get("firmware"), state.get("test_stage"),
                state.get("failure_code"), state.get("log_text"))
        return build_state(*args, tried), build_state(*args, ())

    # ------------------------------------------------------------------ the four endpoints
    def embed(self, text: str) -> list[float]:
        return self.encoder.embed([text])[0].tolist()

    def _neighbors(self, zq: np.ndarray, k: int, exclude: str | None = None) -> list[tuple[int, float]]:
        with self._lock:
            if not len(self.zs):
                return []
            sims = self.zs @ zq
            order = np.argsort(-sims, kind="stable")      # ties -> lower index (older case) first
            out = [(int(i), float(sims[i])) for i in order if self.case_ids[int(i)] != exclude]
        return out[:k]

    def similar_cases(self, state: dict, k: int = 5, exclude: str | None = None) -> list[dict]:
        _, initial = self.state_texts(state)
        zq = self.heads.states(self.encoder.embed([initial]))[0]
        out = []
        for i, sim in self._neighbors(zq, k, exclude):
            m = self.case_meta[i]
            out.append({"case_id": m["case_id"], "similarity": round(sim, 4), "failure_code": m["failure_code"],
                        "fix": m["fix"], "fix_name": self.names.get(m["fix"]) if m["fix"] else None,
                        "outcome": m["final_disposition"],
                        "tried": [{"action_id": a, "outcome": o} for a, o in m["attempted"].items()]})
        return out

    def score(self, state: dict, exclude: str | None = None) -> dict:
        """Every untried action with its features, before calibration."""
        full, initial = self.state_texts(state)
        z = self.heads.states(self.encoder.embed([full, initial]))
        tried = set(state.get("tried") or [])
        cand = [a for a in self.action_ids if a not in tried]
        logits = self.heads.scale * (self.za[[self._col[a] for a in cand]] @ z[0])
        e = np.exp(logits - logits.max())
        clm_prob = e / e.sum()

        nbrs = self._neighbors(z[1], self.settings.k_neighbors, exclude)
        support = {a: 0 for a in cand}
        success = {a: 0 for a in cand}
        for i, _sim in nbrs:
            for a, outcome in self.case_meta[i]["attempted"].items():
                if a in support:
                    support[a] += 1
                    success[a] += outcome == "fixed"
        prior = 1.0 / max(1, len(self.action_ids))
        feats = np.array([[np.log(max(float(p), 1e-6)), (success[a] + prior) / (support[a] + 1.0),
                           np.log1p(support[a])] for a, p in zip(cand, clm_prob)], dtype=np.float64)
        return {"candidates": cand, "features": feats, "clm_prob": clm_prob, "support": support,
                "neighbors": nbrs}

    def rank_actions(self, state: dict, top_n: int | None = None, exclude: str | None = None) -> dict:
        s = self.score(state, exclude)
        cand = s["candidates"]
        p = self.calibration.p(s["features"]) if self.calibration else s["clm_prob"]
        order = np.argsort(-p)
        slot = state.get("slot")
        ranked = [{"action_id": cand[i], "name": render_name(self.actions[cand[i]]["name"], slot),
                   "p_success": round(float(p[i]), 4), "support": int(s["support"][cand[i]]),
                   "sop": self.actions[cand[i]].get("sop")} for i in order]
        nbrs = s["neighbors"]
        fixes = [self.case_meta[i]["fix"] for i, _ in nbrs if self.case_meta[i]["fix"]]
        top = ranked[0] if ranked else None
        signals = {
            "top_similarity": round(nbrs[0][1], 4) if nbrs else 0.0,
            "neighbor_agreement": round(sum(f == top["action_id"] for f in fixes) / len(fixes), 4)
            if fixes and top else 0.0,
            "sop_covered": bool(top and top["sop"]),
        }
        out = {"case_id": state.get("case_id"), "signals": signals,
               "actions": ranked[:top_n] if top_n else ranked}
        out["confidence"] = self.confidence(out)["confidence"]
        return {"case_id": out["case_id"], "confidence": out["confidence"], "signals": signals,
                "actions": out["actions"]}

    def thresholds(self) -> tuple[float, float]:
        if self.calibration:
            return self.calibration.min_top_similarity, self.calibration.min_neighbor_agreement
        return self.settings.min_top_similarity, self.settings.min_neighbor_agreement

    def confidence(self, ranking: dict) -> dict:
        """``high`` only when all three signals clear their thresholds; the reasons say which did not."""
        sig = ranking.get("signals") or {}
        t_sim, t_agree = self.thresholds()
        checks = [
            ("top_similarity", float(sig.get("top_similarity", 0.0)) >= t_sim,
             f"closest resolved case similarity {sig.get('top_similarity', 0.0)} (needs >= {t_sim})"),
            ("neighbor_agreement", float(sig.get("neighbor_agreement", 0.0)) >= t_agree,
             f"{sig.get('neighbor_agreement', 0.0):.0%} of similar resolved cases were fixed by the top action "
             f"(needs >= {t_agree:.0%})"),
            ("sop_covered", bool(sig.get("sop_covered")),
             "top action maps to an approved SOP" if sig.get("sop_covered")
             else "top action has no approved SOP"),
        ]
        return {"confidence": "high" if all(ok for _, ok, _ in checks) else "low",
                "signals": sig,
                "reasons": [{"signal": name, "passed": ok, "detail": detail} for name, ok, detail in checks]}


class ClmService(Ranker):
    """A Ranker over every closed case in the store."""

    def __init__(self, settings: Settings, store: CaseStore, encoder, heads: Heads | None = None,
                 calibration: Calibration | None = None):
        if heads is None:
            heads = Heads(settings.ckpt_path if settings.ckpt_path.exists() else None)
        if calibration is None and settings.calib_path.exists():
            calibration = Calibration.load(settings.calib_path)
        self.store = store
        self.trained = heads.pair is not None
        super().__init__(encoder, heads, store.actions(), store.sop_chunks(), store.cases(closed_only=True),
                         settings, calibration)

    def state_of_case(self, case_id: str) -> dict:
        c = self.store.get_case(case_id)
        return {"case_id": c["case_id"], "platform": c["platform"], "firmware": c["firmware"],
                "test_stage": c["test_stage"], "failure_code": c["failure_code"], "log_text": c["log_text"],
                "slot": c.get("slot"),
                "tried": [a["action_id"] for a in c["attempts"] if a["outcome"] != "fixed"]}

    def resolve_state(self, case_id: str | None = None, state: dict | None = None) -> dict:
        """A state comes either from a stored case or inline from the caller."""
        if case_id:
            return self.state_of_case(case_id)
        if not state:
            raise ValueError("give a case_id or a state object")
        unknown = [a for a in state.get("tried") or [] if a not in self.actions]
        if unknown:
            raise ValueError(f"tried actions not in the taxonomy: {unknown}")
        return state

    def refresh_case(self, case_id: str) -> None:
        """Add a newly closed case to the retrieval index (the heads retrain on a schedule).

        A case already in the index (an escalated case an engineer has since resolved) keeps
        its vector, which depends only on the initial state, and gets its fix and attempts updated."""
        case = self.store.get_case(case_id)
        with self._lock:
            if case_id in self.case_ids:
                m = self.case_meta[self.case_ids.index(case_id)]
                m["fix"] = fix_of(case)
                m["attempted"] = {a["action_id"]: a["outcome"] for a in case.get("attempts") or []}
                return
        self.add_cases([case])
