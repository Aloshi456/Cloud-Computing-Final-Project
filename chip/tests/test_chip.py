"""Tests run on the hash encoder with untrained heads: no download, no GPU, no LLM."""
from __future__ import annotations

import random

import pytest

from chip.config import Settings
from chip.encoder import HashEncoder
from chip.llm import LLMError, parse_json
from chip.orchestrator import Orchestrator, validate_llm_output
from chip.service import ClmService, Heads
from chip.store import VIEW_COLUMNS, CaseStore
from chip.synth import generate, new_failure
from chip.text import build_state, clean_log


class FakeLLM:
    """Returns queued replies; a callable reply receives the parsed payload."""
    model, base_url = "fake", "fake://"

    def __init__(self, *replies):
        self.replies, self.calls = list(replies), []

    def complete_json(self, system, user):
        self.calls.append(user)
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return reply(user) if callable(reply) else reply


@pytest.fixture()
def rig(tmp_path):
    settings = Settings(data_dir=tmp_path, encoder_backend="hash")
    store = CaseStore(settings.db_path)
    generate(store, n_cases=120, seed=3)
    service = ClmService(settings, store, HashEncoder(), Heads(None))
    return settings, store, service


def _open(store, seed=1):
    f = new_failure(random.Random(seed))
    f.pop("_truth"); f.pop("opened_at")
    return store.open_case(store.next_case_id(), **f)


def test_store_view_matches_mock_schema_and_serial_is_text(rig):
    _, store, _ = rig
    rows = store.view_rows()
    assert tuple(rows[0].keys()) == VIEW_COLUMNS
    assert len(rows) == store.counts()["action_rows"]
    assert all(isinstance(r["serial"], str) for r in rows)
    with pytest.raises(TypeError):
        store.open_case("C-99999", 12345678, "p", "f", "s", "c", "log")


def test_generator_is_deterministic(tmp_path):
    a, b = CaseStore(tmp_path / "a.sqlite"), CaseStore(tmp_path / "b.sqlite")
    generate(a, 40, seed=5); generate(b, 40, seed=5)
    assert a.view_rows() == b.view_rows()
    with pytest.raises(ValueError):
        generate(a, 40, seed=5)


def test_every_closed_case_ends_in_one_fix_or_escalation(rig):
    _, store, _ = rig
    for c in store.cases():
        fixed = [a for a in c["attempts"] if a["outcome"] == "fixed"]
        assert c["final_disposition"] in ("fixed", "escalated")
        assert len(fixed) == (1 if c["final_disposition"] == "fixed" else 0)
        if fixed:
            assert c["attempts"][-1] is fixed[0]


def test_clean_log_drops_info_timestamps_and_control_chars():
    log = "[2026-07-01 10:00:00] INFO  all good\n[2026-07-01 10:00:05] ERROR DIMM B2 \x07failed\n"
    assert clean_log(log) == "ERROR DIMM B2 failed"
    assert "Already tried" in build_state("p", "f", "s", "c", log, ["Reseat DIMM"])


def test_clean_log_reads_short_level_tags():
    v1 = ("[2026-07-01 10:00:00] INFO  MTT run 4711 start\n"
          "[2026-07-01 10:00:05] WARN  fan 3 rpm low\n"
          "[2026-07-01 10:00:09] ERROR DIMM B2 failed memory training\n"
          "[2026-07-01 10:00:12] FAIL  TEST RESULT: FAIL code=DIMM_INIT_FAIL")
    v2 = ("2026-07-01 10:00:00.120 <I> mtt2: MTT run 4711 start\n"
          "2026-07-01 10:00:05.481 <W> mtt2: fan 3 rpm low\n"
          "2026-07-01 10:00:09.007 <E> mtt2: DIMM B2 failed memory training\n"
          "2026-07-01 10:00:12.930 <F> mtt2: TEST RESULT: FAIL code=DIMM_INIT_FAIL")
    assert clean_log(v2) == clean_log(v1)
    assert "MTT run" not in clean_log(v2)              # <I> lines are INFO chatter
    assert clean_log("[E] DIMM B2 failed") == "ERROR DIMM B2 failed"
    # Text that only looks like a tag is left alone.
    assert clean_log("<EOF> reached") == "<EOF> reached"


def test_rank_actions_shape_and_tried_actions_excluded(rig):
    _, store, service = rig
    case_id = _open(store)
    r = service.rank_actions(service.state_of_case(case_id), top_n=3)
    assert set(r) == {"case_id", "confidence", "signals", "actions"}
    assert set(r["signals"]) == {"top_similarity", "neighbor_agreement", "sop_covered"}
    assert len(r["actions"]) == 3
    assert set(r["actions"][0]) == {"action_id", "name", "p_success", "support", "sop"}
    first = r["actions"][0]["action_id"]
    store.record_action(case_id, first, "clm", "not_fixed")
    again = service.rank_actions(service.state_of_case(case_id))
    assert first not in [a["action_id"] for a in again["actions"]]
    assert len(again["actions"]) == len(service.action_ids) - 1


def test_confidence_gate_needs_all_three_signals(rig):
    _, _, service = rig
    t_sim, t_agree = service.thresholds()
    ok = {"top_similarity": t_sim + 0.01, "neighbor_agreement": t_agree + 0.01, "sop_covered": True}
    assert service.confidence({"signals": ok})["confidence"] == "high"
    for key, bad in (("top_similarity", 0.0), ("neighbor_agreement", 0.0), ("sop_covered", False)):
        out = service.confidence({"signals": {**ok, key: bad}})
        assert out["confidence"] == "low"
        assert [r["signal"] for r in out["reasons"] if not r["passed"]] == [key]


def _payload(rig, case_id):
    settings, store, service = rig
    orch = Orchestrator(settings, store, service, None)
    state = service.state_of_case(case_id)
    ranking = service.rank_actions(state, exclude=case_id)
    return orch.build_payload(state, ranking, service.similar_cases(state, 5), service)


def test_validator_rejects_unapproved_action_and_bad_citation(rig):
    _, store, _ = rig
    p = _payload(rig, _open(store))
    good_cite = p["sop_chunks"][0]["id"]
    ok = {"actions": [{"action_id": p["allowed_actions"][0], "rank": 1, "reason": "r", "cites": [good_cite]}],
          "escalate": False}
    assert validate_llm_output(ok, p) == []
    invented = {"actions": [{"action_id": "A-999", "rank": 1, "reason": "r", "cites": [good_cite]}]}
    assert "not in allowed_actions" in validate_llm_output(invented, p)[0]
    bad_cite = {"actions": [{**ok["actions"][0], "cites": ["SOP-MADE-UP"]}]}
    assert "not among the provided evidence" in validate_llm_output(bad_cite, p)[0]
    assert validate_llm_output({"actions": [{**ok["actions"][0], "cites": []}]}, p)
    assert validate_llm_output({"actions": [], "escalate": False}, p)
    assert validate_llm_output({"actions": [], "escalate": True}, p) == []


def _force_low(service):
    service.settings.min_top_similarity = 2.0          # cosine can never reach it


def test_llm_path_retries_once_then_uses_valid_output(rig):
    settings, store, service = rig
    _force_low(service)
    case_id = _open(store)
    p = _payload(rig, case_id)
    second = p["allowed_actions"][1]
    good = {"actions": [{"action_id": second, "rank": 1, "reason": "Matches the SOP.",
                         "cites": [p["similar_cases"][0]["case_id"]]}], "escalate": False}
    llm = FakeLLM({"actions": [{"action_id": "A-999", "reason": "x", "cites": ["nope"]}]}, good)
    t = Orchestrator(settings, store, service, llm).triage(case_id)
    assert t["path"] == "llm" and t["badge"] == "Reviewed with evidence"
    assert [a["action_id"] for a in t["actions"]] == [second]
    assert t["actions"][0]["source"] == "llm"
    assert len(llm.calls) == 2 and "rejected" in llm.calls[1]


def test_two_invalid_outputs_fall_back_to_unreviewed_clm_list(rig):
    settings, store, service = rig
    _force_low(service)
    case_id = _open(store)
    bad = {"actions": [{"action_id": "A-999", "reason": "x", "cites": ["nope"]}]}
    t = Orchestrator(settings, store, service, FakeLLM(bad, bad)).triage(case_id)
    assert t["path"] == "clm_unreviewed" and t["llm_errors"]
    assert all(a["source"] == "clm" for a in t["actions"]) and len(t["actions"]) == 3


def test_unreachable_llm_is_not_retried(rig):
    settings, store, service = rig
    _force_low(service)
    llm = FakeLLM(LLMError("down", retryable=False))
    t = Orchestrator(settings, store, service, llm).triage(_open(store))
    assert t["path"] == "clm_unreviewed" and len(llm.calls) == 1


def test_high_confidence_makes_no_llm_call_until_two_failures(rig):
    settings, store, service = rig
    service.settings.min_top_similarity = -1.0
    service.settings.min_neighbor_agreement = 0.0
    llm = FakeLLM()
    orch = Orchestrator(settings, store, service, llm)
    case_id = _open(store)
    t = orch.triage(case_id)
    if not t["signals"]["sop_covered"]:
        pytest.skip("top action has no SOP for this seed")
    assert t["path"] == "clm" and llm.calls == []
    llm.replies = [LLMError("down", retryable=False)] * 3
    for a in ("A-091", "A-092"):                       # two failed attempts force the LLM step
        store.record_action(case_id, a, "technician", "not_fixed")
    t2 = orch.triage(case_id)
    assert t2["llm_reason"] == "2 failed attempts" and len(llm.calls) == 1


def test_outcome_writes_one_row_with_source_and_closes_on_fix(rig):
    settings, store, service = rig
    orch = Orchestrator(settings, store, service, None)
    case_id = _open(store)
    indexed = len(service.case_ids)
    t = orch.triage(case_id)
    first = t["actions"][0]
    res = orch.record_outcome(case_id, first["action_id"], "not_fixed", time_min=9)
    assert res["recorded"]["source"] == "clm" and res["recorded"]["action_seq"] == 1
    assert first["action_id"] not in [a["action_id"] for a in res["next"]["actions"]]
    off_list = orch.record_outcome(case_id, "A-091", "not_fixed")
    assert off_list["recorded"]["source"] in ("technician", "clm")
    nxt = off_list["next"]["actions"][0]["action_id"]
    done = orch.record_outcome(case_id, nxt, "fixed")
    case = store.get_case(case_id)
    assert done["case_closed"] and case["final_disposition"] == "fixed" and len(case["attempts"]) == 3
    assert len(service.case_ids) == indexed + 1        # the closed case joins the retrieval index
    with pytest.raises(ValueError):
        orch.record_outcome(case_id, nxt, "fixed")


def test_escalate_drafts_ticket_with_history(rig):
    settings, store, service = rig
    orch = Orchestrator(settings, store, service, None)
    case_id = _open(store)
    store.record_action(case_id, "A-017", "technician", "not_fixed")
    out = orch.escalate(case_id)
    assert out["jira_draft"]["sent"] is False and "A-017" in out["jira_draft"]["description"]
    assert store.get_case(case_id)["final_disposition"] == "escalated"


def test_engineer_fix_for_an_escalated_case_is_recorded_indexed_and_trained_on(rig):
    from chip.train import queries
    settings, store, service = rig
    orch = Orchestrator(settings, store, service, None)
    case_id = _open(store)
    store.record_action(case_id, "A-017", "technician", "not_fixed")
    with pytest.raises(ValueError):                    # only an escalated case can be resolved
        orch.resolve_escalation(case_id, "A-018")
    orch.escalate(case_id)
    assert not [q for q in queries([store.get_case(case_id)])], "no fix yet: nothing to learn"

    out = orch.resolve_escalation(case_id, "A-018", time_min=45)
    case = store.get_case(case_id)
    assert out["recorded"]["source"] == "engineer" and out["recorded"]["action_seq"] == 2
    assert case["final_disposition"] == "escalated"   # the bench did not fix it
    assert [(a["action_id"], a["outcome"], a["source"]) for a in case["attempts"]] == [
        ("A-017", "not_fixed", "technician"), ("A-018", "fixed", "engineer")]
    qs = queries([case])
    assert [q["fix"] for q in qs] == ["A-018", "A-018"] and qs[1]["tried"] == ["A-017"]
    meta = service.case_meta[service.case_ids.index(case_id)]
    assert meta["fix"] == "A-018" and meta["attempted"]["A-018"] == "fixed"   # the index sees it at once
    assert service.case_ids.count(case_id) == 1
    assert store.counts()["escalated_resolved"] == 1

    with pytest.raises(ValueError):                    # resolved once
        orch.resolve_escalation(case_id, "A-019")
    with pytest.raises(ValueError):                    # not in the taxonomy
        orch.resolve_escalation(orch.escalate(_open(store, seed=2))["case_id"], "A-999")
    with pytest.raises(ValueError):                    # engineer rows only through resolve_escalation
        store.record_action(_open(store, seed=3), "A-017", "engineer", "fixed")


def test_parse_json_tolerates_fences_and_prose():
    assert parse_json('```json\n{"a": 1}\n```') == {"a": 1}
    assert parse_json('Here you go: {"a": 1} hope it helps') == {"a": 1}
    with pytest.raises(LLMError):
        parse_json("no json here")
