"""Simulation 3: a more realistic world (``chip.world``) and the closed loop (``chip.simulate``).

One test per behaviour a real repair bench has and ``synth.py`` leaves out: intermittent
faults and temporary fixes that earn false credit and come back, second faults, a bad part
batch, a new failure code, messy logs and mislabelled outcomes.  Then the whole loop with
retraining, and the same loop over the REST API (how an Azure deployment is driven).

Hash encoder: no GPU, no LLM, no download.  Run it any time:

    python -m pytest chip/tests/test_sim_realistic.py -v -s
"""
from __future__ import annotations

import json
import random
from collections import Counter
from dataclasses import replace
from datetime import datetime

from fastapi.testclient import TestClient

from chip.api import create_app
from chip.config import Settings
from chip.encoder import HashEncoder
from chip.runtime import build_runtime
from chip.simulate import (SIM_START, DirectBench, HttpBench, LocalBench, format_report, run_days, run_http,
                           run_local)
from chip.store import CaseStore
from chip.synth import ACTIONS, generate, taxonomy
from chip.train import queries
from chip.world import (NEW_FAMILY, NEW_FIRMWARE, TEMPORARY_FIX, BatchEvent, WorldConfig, new_failure, retest,
                        taxonomy_ok)

QUIET = dict(log=lambda *a: None)
OFF = WorldConfig.simple(p_follow_chip=0.8)       # every effect off; each test turns one on


def _store(tmp_path) -> CaseStore:
    store = CaseStore(tmp_path / "case_store.sqlite")
    actions, chunks = taxonomy()
    store.put_actions(actions)
    store.put_sop_chunks(chunks)
    return store


def _closed_and_consistent(store: CaseStore, records) -> None:
    cases = {c["case_id"]: c for c in store.cases()}
    assert len(cases) == len(records)
    assert all(c["final_disposition"] in ("fixed", "escalated") for c in cases.values()), "an open case remains"
    for r in records:
        c = cases[r.case_id]
        assert (c["final_disposition"] == "fixed") == r.recorded_fixed, r
        bench_rows = [a for a in c["attempts"] if a["source"] != "engineer"]
        assert len(bench_rows) == r.attempts, r
        assert (len(bench_rows) < len(c["attempts"])) == r.engineer_resolved, r


# ---------------------------------------------------------------------------- the world itself
def test_world_is_deterministic_and_its_truth_is_consistent():
    cfg = WorldConfig()
    assert taxonomy_ok()

    def draw(seed):
        rng = random.Random(seed)
        return [new_failure(rng, cfg, day, SIM_START) for day in range(30) for _ in range(20)]

    a, b = draw(5), draw(5)
    assert [f["log_text"] for f in a] == [f["log_text"] for f in b]
    for f in a:
        t = f["_truth"]
        assert t.fix in ACTIONS and t.fix in {c.fix for c in _family(f["failure_code"]).causes} | {"A-054"}
        if "truncated" in t.tags:
            assert "TEST RESULT" not in f["log_text"] and "truncated" in f["log_text"]
        else:
            assert f"code={f['failure_code']}" in f["log_text"]
        assert ("log_v2" in t.tags) == ("mtt2:" in f["log_text"])
    days = [d for d in range(30) for _ in range(20)]
    tags = lambda tag: {d for d, f in zip(days, a) if tag in f["_truth"].tags}  # noqa: E731
    assert min(tags("log_v2")) >= cfg.log_v2_day
    assert min(tags("new_firmware")) >= cfg.drift_day
    assert min(tags("new_code")) >= cfg.new_code_day
    assert all(f["firmware"] == NEW_FIRMWARE for f in a if "new_firmware" in f["_truth"].tags)


def _family(code):
    from chip.world import FAMILY_BY_CODE
    return FAMILY_BY_CODE[code]


def test_simple_world_retests_never_lie():
    cfg, rng = WorldConfig.simple(), random.Random(0)
    for _ in range(300):
        t = new_failure(rng, cfg, 0, SIM_START)["_truth"]
        assert retest(rng, cfg, t, t.fix) == "real"
        assert all(retest(rng, cfg, t, a) == "fail" for a in ACTIONS if a != t.fix)
        assert not t.tags and t.second is None


# ---------------------------------------------------------------------------- one behaviour each
def test_intermittent_faults_and_temporary_fixes_earn_false_credit_and_units_come_back(tmp_path):
    store = _store(tmp_path)
    cfg = replace(OFF, cases_per_day=30, p_intermittent=0.3, p_temporary=0.8, p_return=1.0, return_days=(0.5, 2))
    records = run_days(DirectBench(store), cfg, random.Random(3), 0, 10, **QUIET)
    _closed_and_consistent(store, records)

    false = [r for r in records if r.recorded_fixed and not r.real_fixed]
    assert len(false) >= 10, "the world should hand out false credit"
    # a temporary fix is recorded against the look-alike reseat, not the true replace
    cases = {c["case_id"]: c for c in store.cases()}
    temp = [r for r in false if "intermittent" not in r.tags and r.true_fix in TEMPORARY_FIX]
    assert temp and all(cases[r.case_id]["attempts"][-1]["action_id"] == TEMPORARY_FIX[r.true_fix] for r in temp)
    # every returning unit was falsely fixed before, under the same serial and failure code
    returns = [r for r in records if "return" in r.tags]
    assert returns
    by_serial: dict[str, list[dict]] = {}
    for c in sorted(cases.values(), key=lambda c: (c["opened_at"], c["case_id"])):
        by_serial.setdefault(c["serial"], []).append(c)
    for r in returns:
        history = by_serial[cases[r.case_id]["serial"]]
        earlier = history[:history.index(cases[r.case_id])]
        assert earlier and earlier[-1]["final_disposition"] == "fixed"
        assert earlier[-1]["failure_code"] == cases[r.case_id]["failure_code"]
    assert sum(r.came_back for r in false) >= len(returns) - 1     # the last few may land after the run
    print(f"\n[sim 3] false credit on {len(false)} of {len(records)} cases; {len(returns)} units came back")


def test_fixing_one_fault_uncovers_a_second_on_the_same_unit(tmp_path):
    store = _store(tmp_path)
    cfg = replace(OFF, cases_per_day=20, p_second_fault=1.0)
    records = run_days(DirectBench(store), cfg, random.Random(4), 0, 3, **QUIET)
    _closed_and_consistent(store, records)
    cases = {c["case_id"]: c for c in store.cases()}
    seconds = [r for r in records if "second_fault" in r.tags]
    assert seconds
    serials = Counter(c["serial"] for c in cases.values())
    for r in seconds:
        c = cases[r.case_id]
        assert serials[c["serial"]] >= 2
        unit = sorted((o for o in cases.values() if o["serial"] == c["serial"]),
                      key=lambda o: (o["opened_at"], o["case_id"]))
        assert unit.index(c) == 1                      # the uncovered fault never uncovers a third
        assert unit[0]["failure_code"] != c["failure_code"] and unit[0]["final_disposition"] == "fixed"


def test_bad_batch_spikes_one_cause_on_one_platform(tmp_path):
    store = _store(tmp_path)
    batch = BatchEvent(start_day=5, end_day=10, extra_per_day=12)
    cfg = replace(OFF, cases_per_day=30, batch=batch)
    records = run_days(DirectBench(store), cfg, random.Random(5), 0, 15, **QUIET)
    _closed_and_consistent(store, records)

    def psu_g5_fixed_by_a022(days):
        # Job A's statistic for one key: cases where A-022 fixed PSU_FAULT on Atlas-G5, per day
        rs = [r for r in records if r.day in days and r.family == batch.family]
        cases = {c["case_id"]: c for c in store.cases()}
        hits = [r for r in rs if cases[r.case_id]["platform"] == batch.platform and r.real_fixed
                and r.true_fix == batch.fix]
        return len(hits) / len(days)

    inside, outside = psu_g5_fixed_by_a022(range(5, 10)), psu_g5_fixed_by_a022([*range(0, 5), *range(10, 15)])
    assert inside > 4 * max(outside, 0.5), (inside, outside)
    print(f"\n[sim 3] batch: A-022 fixes on Atlas-G5 PSU_FAULT {inside:.1f}/day inside the window, "
          f"{outside:.1f}/day outside")


def test_a_new_failure_code_starts_on_low_confidence(tmp_path):
    settings = Settings(data_dir=tmp_path, encoder_backend="hash")
    generate(CaseStore(settings.db_path), n_cases=200, seed=3)     # history has never seen the new code
    rt = build_runtime(settings, encoder=HashEncoder(), llm=None)
    cfg = replace(OFF, cases_per_day=20, new_code_day=0, p_new_code=0.5)
    records = run_days(LocalBench(rt), cfg, random.Random(6), 0, 2, **QUIET)

    novel = [r for r in records if "new_code" in r.tags]
    assert len(novel) >= 5
    assert novel[0].confidence == "low" and novel[0].path != "clm", "the first unseen code must not fast-path"
    assert all(r.recorded_fixed or r.escalated for r in records)
    assert {r.family for r in novel} == {NEW_FAMILY.code}
    print(f"\n[sim 3] new code: first {len(novel)} cases, fast path on "
          f"{sum(r.path == 'clm' for r in novel)}, CHIP top-1 on {sum(bool(r.chip_top1) for r in novel)}")


def test_messy_logs_and_mislabels_keep_the_store_consistent(tmp_path):
    settings = Settings(data_dir=tmp_path, encoder_backend="hash")
    generate(CaseStore(settings.db_path), n_cases=150, seed=4)
    rt = build_runtime(settings, encoder=HashEncoder(), llm=None)
    cfg = replace(OFF, cases_per_day=25, log_v2_day=0, p_log_v2=0.6, p_truncated=0.3, p_mislabel=0.3,
                  p_intermittent=0.1, p_temporary=0.3, p_return=1.0, return_days=(0.2, 1))
    records = run_days(LocalBench(rt), cfg, random.Random(7), 0, 3, **QUIET)

    new = [c for c in rt.store.cases() if c["case_id"] in {r.case_id for r in records}]
    assert len(new) == len(records) and all(c["final_disposition"] for c in new)
    assert any(r.mislabeled for r in records) and any("truncated" in r.tags for r in records)
    cases = {c["case_id"]: c for c in new}
    for r in records:
        ids = [a["action_id"] for a in cases[r.case_id]["attempts"]]
        assert len(ids) == len(set(ids)) == r.attempts, r          # nothing recorded twice
        assert all(a in ACTIONS for a in ids)
        if r.mislabeled:
            assert cases[r.case_id]["attempts"][-1]["source"] == "technician"


# ---------------------------------------------------------------------------- the whole loop
def test_engineers_resolve_escalations_and_the_fix_reaches_training(tmp_path):
    cfg = replace(WorldConfig(), p_engineer_resolves=1.0, engineer_days=(0.05, 0.2))
    store = _store(tmp_path)
    records = run_days(DirectBench(store), cfg, random.Random(4), 0, 6, **QUIET)
    _closed_and_consistent(store, records)
    escalated = [r for r in records if r.escalated]
    resolved = [r for r in escalated if r.engineer_resolved]
    assert len(escalated) >= 3, "the world should escalate a few cases in six days"
    # only an escalation in the last hours of the run can still be waiting for its engineer
    assert len(resolved) >= len(escalated) - 2
    cases = {c["case_id"]: c for c in store.cases(closed_only=True)}
    for r in resolved:
        c = cases[r.case_id]
        eng = c["attempts"][-1]
        assert c["final_disposition"] == "escalated"
        assert (eng["source"], eng["outcome"], eng["action_id"]) == ("engineer", "fixed", r.true_fix)
    learned = {q["case"]["case_id"]: q["fix"] for q in queries(list(cases.values()))}
    assert all(learned[r.case_id] == r.true_fix for r in resolved), "resolved escalations must become training data"
    assert store.counts()["escalated_resolved"] == len(resolved)

    # Engineers draw from their own random stream: switching them off leaves the failures unchanged.
    off = run_days(DirectBench(_store(tmp_path / "off")), replace(cfg, p_engineer_resolves=0.0),
                   random.Random(4), 0, 6, **QUIET)
    assert [(r.day, r.family, r.true_fix) for r in off] == [(r.day, r.family, r.true_fix) for r in records]
    assert not any(r.engineer_resolved for r in off)


def test_closed_loop_with_retraining_writes_a_full_report(tmp_path):
    settings = Settings(data_dir=tmp_path, encoder_backend="hash")
    report = run_local(settings, "realistic", days=6, history_days=6, cases_per_day=15, retrain_every=3,
                       epochs=3, seed=2, encoder=HashEncoder(), **QUIET)
    store = CaseStore(settings.db_path)
    assert store.counts()["open"] == 0
    assert store.counts()["cases"] == report["history_cases"] + len(report["cases"])
    assert [r["day"] for r in report["retrains"]] == [-1, 3]
    assert settings.ckpt_path.exists() and (tmp_path / "sim_report.json").exists()
    s = report["summary"]
    assert s["overall"]["n"] == len(report["cases"]) and set(s["by_week"]) == {"week 1"}
    assert 0 <= s["overall"]["real_fixed"] <= s["overall"]["recorded_fixed"] <= 1
    assert json.loads((tmp_path / "sim_report.json").read_text())["summary"] == s
    print("\n" + format_report(report))


def test_the_same_loop_drives_chip_over_rest(tmp_path):
    settings = Settings(data_dir=tmp_path, encoder_backend="hash", api_key="sim-key", allowed_hosts=["testserver"])
    generate(CaseStore(settings.db_path), n_cases=120, seed=8)
    rt = build_runtime(settings, encoder=HashEncoder(), llm=None)
    with TestClient(create_app(rt)) as client:
        report = run_http("http://testserver", "sim-key", "realistic", days=1, cases_per_day=8, seed=9,
                          session=client, **QUIET)
    assert report["cases"], "no failures arrived"
    assert {"/v1/cases", "/v1/triage", "/v1/outcome"} <= set(report["latency"])
    assert rt.store.counts()["open"] == 0
    assert rt.store.counts()["cases"] == 120 + len(report["cases"])

    # an engineer's fix for an escalated case goes in over REST as well
    with TestClient(create_app(rt)) as client:
        bench = HttpBench("http://testserver", "sim-key", session=client)
        failure = new_failure(random.Random(5), WorldConfig.simple(), 0, SIM_START)
        failure.pop("_truth")
        cid = bench.open(failure)
        bench.escalate(cid, SIM_START)
        bench.resolve(cid, "A-017", SIM_START)
        case = client.get(f"/v1/cases/{cid}", headers={"authorization": "Bearer sim-key"}).json()
        assert case["final_disposition"] == "escalated"
        assert case["attempts"][-1]["source"] == "engineer" and case["attempts"][-1]["action_id"] == "A-017"
        again = client.post("/v1/resolve", json={"case_id": cid, "action_id": "A-017"},
                            headers={"authorization": "Bearer sim-key"})
        assert again.status_code == 422, "a case is resolved only once"
    print(f"\n[sim 3 api] {len(report['cases'])} cases over REST; latency {report['latency']}")
