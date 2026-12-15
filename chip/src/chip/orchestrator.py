"""The orchestrator: the sequence run on every failure.

1. Clean the log and build state X from the log, system context and prior actions.
2. Call ``similar_cases`` and ``rank_actions`` on the CLM.
3. Call ``confidence``.  If high, render the CLM list with a templated reason.  No LLM call.
4. If low, or the case already has two failed attempts, package the handoff and call the LLM.
5. Validate the LLM output: every action must be an allowed ``action_id`` and every
   citation must be one of the SOP chunks or cases it was given.  Reject and retry once.
6. Render the list, tag each item with its source, and log it.

If the LLM is unreachable or fails validation twice, the technician still gets the CLM
list, marked as unreviewed.  The LLM can reorder, explain, cite or recommend escalation.
It cannot add an action.
"""
from __future__ import annotations

import json

from .config import Settings
from .llm import ChatClient, LLMError
from .service import ClmService, Ranker
from .store import CaseStore
from .text import clean_log

BADGES = {"clm": "Fast path", "llm": "Reviewed with evidence", "clm_unreviewed": "Unreviewed: LLM unavailable"}

SYSTEM_PROMPT = (
    "You help a test technician choose the next debug action for a failed server test. "
    "You receive one JSON object. Rank actions for the failure using only the evidence in it.\n"
    "Rules:\n"
    "- Use only action_id values listed in allowed_actions. Never invent an action.\n"
    "- Every action needs a one-sentence reason and at least one entry in cites.\n"
    "- cites may contain only ids that appear in sop_chunks (the id field) or similar_cases "
    "(the case_id field), copied exactly.\n"
    "- Do not include actions listed under state.tried.\n"
    "- If no allowed action is supported by the evidence, return an empty actions list and set escalate to true.\n"
    "Reply with one JSON object matching output_schema and nothing else."
)


def validate_llm_output(out: dict, payload: dict) -> list[str]:
    """-> list of problems; empty means the output may be shown."""
    errors: list[str] = []
    allowed = set(payload["allowed_actions"])
    evidence = {c["id"] for c in payload["sop_chunks"]} | {c["case_id"] for c in payload["similar_cases"]}
    actions = out.get("actions")
    escalate = out.get("escalate", False)
    if not isinstance(actions, list):
        return ["'actions' must be a list"]
    if not isinstance(escalate, bool):
        errors.append("'escalate' must be true or false")
    if not actions and escalate is not True:
        errors.append("no actions were returned and escalate is not true")
    seen: set[str] = set()
    for i, a in enumerate(actions):
        if not isinstance(a, dict):
            errors.append(f"actions[{i}] is not an object")
            continue
        aid = a.get("action_id")
        if aid not in allowed:
            errors.append(f"actions[{i}].action_id {aid!r} is not in allowed_actions {sorted(allowed)}")
        elif aid in seen:
            errors.append(f"action {aid} is listed twice")
        seen.add(aid)
        if not isinstance(a.get("reason"), str) or not a["reason"].strip():
            errors.append(f"actions[{i}] has no reason")
        cites = a.get("cites")
        if not isinstance(cites, list) or not cites:
            errors.append(f"actions[{i}] has no citation")
        else:
            bad = [c for c in cites if c not in evidence]
            if bad:
                errors.append(f"actions[{i}] cites {bad}, which are not among the provided evidence ids "
                              f"{sorted(evidence)}")
    return errors


class Orchestrator:
    def __init__(self, settings: Settings, store: CaseStore, service: ClmService, llm: ChatClient | None):
        self.settings, self.store, self.service, self.llm = settings, store, service, llm

    # ------------------------------------------------------------------ steps 4-5
    def build_payload(self, state: dict, ranking: dict, similar: list[dict], ranker: Ranker) -> dict:
        allowed = ranking["actions"][: self.settings.handoff_actions]
        chunks = ranker.sop_chunks
        return {
            "task": "Rank the allowed actions for this failure. Cite only the provided evidence.",
            "state": {"failure_code": state.get("failure_code"), "slot": state.get("slot"),
                      "test_stage": state.get("test_stage"), "firmware": state.get("firmware"),
                      "platform": state.get("platform"), "log": clean_log(state.get("log_text")),
                      "tried": [{"action_id": a, "name": ranker.names.get(a, a), "outcome": "not_fixed"}
                                for a in state.get("tried") or []]},
            "clm_ranking": [{"action_id": a["action_id"], "name": a["name"], "p_success": a["p_success"],
                             "support": a["support"], "sop": a["sop"]} for a in allowed],
            "similar_cases": [{"case_id": c["case_id"], "similarity": c["similarity"], "fix": c["fix"],
                               "note": (f"{c['failure_code']}: fixed by {c['fix_name']}" if c["fix"]
                                        else f"{c['failure_code']}: escalated, no fix recorded")}
                              for c in similar],
            "sop_chunks": [{"id": a["sop"], "text": chunks[a["sop"]]["text"]}
                           for a in allowed if a["sop"] and a["sop"] in chunks],
            "allowed_actions": [a["action_id"] for a in allowed],
            "output_schema": {"actions": [{"action_id": "", "rank": 0, "reason": "", "cites": [""]}],
                              "escalate": False},
        }

    def handoff(self, state: dict, ranker: Ranker | None = None, ranking: dict | None = None) -> dict:
        """Steps 4 and 5.  Writes nothing; returns the validated LLM list or the CLM fallback."""
        ranker = ranker or self.service
        exclude = state.get("case_id")
        ranking = ranking or ranker.rank_actions(state, exclude=exclude)
        similar = ranker.similar_cases(state, self.settings.handoff_cases, exclude=exclude)
        payload = self.build_payload(state, ranking, similar, ranker)
        by_id = {a["action_id"]: a for a in ranking["actions"]}
        errors: list[str] = []
        attempts = 0
        if self.llm is None:
            errors = ["no LLM configured"]
        else:
            user = json.dumps(payload, ensure_ascii=False)
            for attempts in (1, 2):                           # reject and retry once
                prompt = user if not errors else (
                    user + "\n\nYour previous reply was rejected:\n- " + "\n- ".join(errors) +
                    "\nReply again with one corrected JSON object.")
                try:
                    out = self.llm.complete_json(SYSTEM_PROMPT, prompt)
                except LLMError as e:
                    errors = [str(e)]
                    if not e.retryable:
                        break
                    continue
                errors = validate_llm_output(out, payload)
                if not errors:
                    ordered = sorted(enumerate(out["actions"]),
                                     key=lambda p: (p[1].get("rank") if isinstance(p[1].get("rank"), int)
                                                    else 10 ** 6, p[0]))
                    actions = [{**by_id[a["action_id"]], "source": "llm", "reason": a["reason"].strip(),
                                "cites": list(a["cites"])} for _, a in ordered]
                    return {"path": "llm", "actions": actions[: self.settings.top_n],
                            "escalate": bool(out.get("escalate", False)), "attempts": attempts,
                            "payload": payload, "errors": []}
        return {"path": "clm_unreviewed", "actions": self._clm_actions(ranking, similar),
                "escalate": not ranking["actions"], "attempts": attempts, "payload": payload,
                "errors": errors}

    def _clm_actions(self, ranking: dict, similar: list[dict]) -> list[dict]:
        cases = [c["case_id"] for c in similar[:2]]
        out = []
        for a in ranking["actions"][: self.settings.top_n]:
            where = f" See {a['sop']}." if a["sop"] else " No approved SOP: needs engineering sign-off."
            reason = (f"Tried in {a['support']} of the most similar resolved cases; "
                      f"estimated success {a['p_success']:.0%}.{where}")
            out.append({**a, "source": "clm", "reason": reason, "cites": ([a["sop"]] if a["sop"] else []) + cases})
        return out

    # ------------------------------------------------------------------ the full sequence
    def triage(self, case_id: str) -> dict:
        case = self.store.get_case(case_id)
        if case["final_disposition"]:
            raise ValueError(f"case {case_id} is closed ({case['final_disposition']})")
        state = self.service.state_of_case(case_id)                                   # step 1
        ranking = self.service.rank_actions(state, exclude=case_id)                   # step 2
        conf = self.service.confidence(ranking)                                       # step 3
        failed = len(state["tried"])
        use_llm = conf["confidence"] == "low" or failed >= self.settings.failed_attempts_for_llm
        llm_errors: list[str] = []
        if not ranking["actions"]:
            path, actions, escalate = "clm", [], True
        elif not use_llm:
            similar = self.service.similar_cases(state, self.settings.handoff_cases, exclude=case_id)
            path, actions, escalate = "clm", self._clm_actions(ranking, similar), False
        else:
            res = self.handoff(state, ranking=ranking)                                # steps 4-5
            path, actions, escalate, llm_errors = res["path"], res["actions"], res["escalate"], res["errors"]
        names = self.service.names
        result = {                                                                    # step 6
            "case_id": case_id, "path": path, "badge": BADGES[path],
            "confidence": conf["confidence"], "signals": conf["signals"],
            "confidence_reasons": conf["reasons"],
            "llm_reason": None if not use_llm else (
                "low confidence" if conf["confidence"] == "low" else f"{failed} failed attempts"),
            "failure": {k: case[k] for k in ("serial", "platform", "firmware", "test_stage",
                                             "failure_code", "slot", "opened_at")},
            "tried": [{"action_id": a["action_id"], "name": names.get(a["action_id"], a["action_id"]),
                       "outcome": a["outcome"], "source": a["source"]} for a in case["attempts"]],
            "actions": actions, "escalate": escalate, "llm_errors": llm_errors,
            "also_open_for_serial": self.store.open_cases_for_serial(case["serial"], exclude=case_id),
        }
        self.store.log_triage(case_id, path, {
            "confidence": conf["confidence"], "signals": conf["signals"], "escalate": escalate,
            "actions": [{"action_id": a["action_id"], "source": a["source"]} for a in actions],
            "llm_errors": llm_errors})
        return result

    # ------------------------------------------------------------------ feedback loop
    def record_outcome(self, case_id: str, action_id: str, outcome: str, source: str | None = None,
                       time_min: float | None = None, parts: str | None = None,
                       retest_result: str | None = None, at: str | None = None) -> dict:
        """One button press = one row.  ``source`` defaults to whoever proposed the action last.

        ``at`` overrides the recorded time (simulations replay their own clock)."""
        if source is None:
            last = self.store.last_triage(case_id) or {}
            proposed = {a["action_id"]: a["source"] for a in last.get("actions", [])}
            source = proposed.get(action_id, "technician")
        row = self.store.record_action(case_id, action_id, source, outcome, retest_result, time_min, parts, at)
        if outcome == "fixed":
            self.service.refresh_case(case_id)
            return {"recorded": row, "case_closed": True, "next": None}
        return {"recorded": row, "case_closed": False, "next": self.triage(case_id)}

    def resolve_escalation(self, case_id: str, action_id: str, time_min: float | None = None,
                           parts: str | None = None, at: str | None = None) -> dict:
        """An engineer found the fix for an escalated case: record it so CHIP can learn from it."""
        row = self.store.resolve_escalation(case_id, action_id, time_min, parts, at)
        self.service.refresh_case(case_id)
        return {"recorded": row, "final_disposition": "escalated", "fix": action_id}

    def escalate(self, case_id: str, at: str | None = None) -> dict:
        """Close the case as escalated and return a pre-filled ticket.  Nothing is sent to Jira."""
        case = self.store.get_case(case_id)
        self.store.escalate(case_id, at=at)
        self.service.refresh_case(case_id)
        names = self.service.names
        tried = [f"{i}. {names.get(a['action_id'], a['action_id'])} ({a['action_id']}, proposed by "
                 f"{a['source']}): {a['outcome']}" for i, a in enumerate(case["attempts"], 1)]
        return {"case_id": case_id, "final_disposition": "escalated", "jira_draft": {
            "sent": False,
            "summary": f"[{case['failure_code']}] {case['platform']} {case['serial']}: unresolved after "
                       f"{len(case['attempts'])} actions",
            "description": "\n".join([
                f"Serial: {case['serial']}", f"Platform: {case['platform']}  Firmware: {case['firmware']}",
                f"Test stage: {case['test_stage']}  Failure code: {case['failure_code']}",
                "", "Actions tried:", *(tried or ["none"]), "", "Log:", clean_log(case["log_text"])])}}
