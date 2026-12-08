"""Simulation 1: a failed system goes through CHIP end to end.

Each simulated failure comes from ``chip.synth.new_failure``, which knows the hidden root
cause. A simulated technician works the case: take the first untried action from the panel,
check it against the hidden cause, record the outcome, and escalate after three attempts.
Every case must end closed (fixed or escalated), and the store must match what happened.

The last test drives one case through the REST API, so the HTTP path is covered too.

Run it any time, on a copy of the data, with no GPU, no LLM and no download:

    python -m pytest chip/tests/test_sim_failed_system.py -v -s

``-s`` prints the summary. Set SIM_FAILURES to change how many failures run (default 40).
"""
from __future__ import annotations

import os
import random

from fastapi.testclient import TestClient

from chip.api import create_app
from chip.config import Settings
from chip.encoder import HashEncoder
from chip.orchestrator import Orchestrator
from chip.runtime import build_runtime
from chip.service import ClmService, Heads
from chip.store import CaseStore
from chip.synth import MAX_ATTEMPTS, generate, new_failure

N_FAILURES = int(os.environ.get("SIM_FAILURES", "40"))
SEED = int(os.environ.get("SIM_SEED", "21"))


def _world(tmp_path):
    settings = Settings(data_dir=tmp_path, encoder_backend="hash")
    store = CaseStore(settings.db_path)
    generate(store, n_cases=120, seed=3)          # history the panel can learn from
    service = ClmService(settings, store, HashEncoder(), Heads(None))
    return settings, store, service


def _open_failure(store, rng):
    f = new_failure(rng)
    truth = f.pop("_truth")["fix"]
    f.pop("opened_at")
    return store.open_case(store.next_case_id(), **f), truth


def _work_case(orch, store, case_id, truth):
    """The simulated technician: act on the panel until the case closes."""
    for _ in range(MAX_ATTEMPTS):
        panel = orch.triage(case_id)
        tried = {a["action_id"] for a in store.get_case(case_id)["attempts"]}
        choice = next(a["action_id"] for a in panel["actions"] if a["action_id"] not in tried)
        outcome = "fixed" if choice == truth else "not_fixed"
        res = orch.record_outcome(case_id, choice, outcome, time_min=5)
        if res["case_closed"]:
            return
    orch.escalate(case_id)


def test_every_simulated_failure_ends_closed_and_is_consistent(tmp_path):
    settings, store, service = _world(tmp_path)
    orch = Orchestrator(settings, store, service, None)
    rng = random.Random(SEED)
    summary = {"fixed": 0, "escalated": 0, "first_try_fixed": 0, "attempts": 0}

    for _ in range(N_FAILURES):
        case_id, truth = _open_failure(store, rng)
        _work_case(orch, store, case_id, truth)
        case = store.get_case(case_id)

        # the case is closed, and by one of the two allowed ways
        assert case["final_disposition"] in ("fixed", "escalated"), case_id
        attempts = case["attempts"]
        assert 1 <= len(attempts) <= MAX_ATTEMPTS, case_id

        # no action is tried twice, and every attempt names who proposed it
        ids = [a["action_id"] for a in attempts]
        assert len(ids) == len(set(ids)), case_id
        assert all(a["source"] in ("clm", "llm", "technician") for a in attempts), case_id

        # a fix means the last attempt was the hidden cause; no fix means it was never tried
        if case["final_disposition"] == "fixed":
            assert attempts[-1]["action_id"] == truth and attempts[-1]["outcome"] == "fixed", case_id
            summary["fixed"] += 1
            summary["first_try_fixed"] += len(attempts) == 1
        else:
            assert truth not in ids and case["final_disposition"] == "escalated", case_id
            summary["escalated"] += 1
        summary["attempts"] += len(attempts)

    # nothing is left open after the run
    assert all(c["final_disposition"] for c in store.cases()), "an open case remains"
    print(f"\n[sim 1] {N_FAILURES} simulated failures: fixed {summary['fixed']}, "
          f"escalated {summary['escalated']}, fixed on first action {summary['first_try_fixed']}, "
          f"mean actions {summary['attempts'] / N_FAILURES:.2f}")


def test_one_failure_through_the_rest_api(tmp_path):
    settings, store, _ = _world(tmp_path)
    rng = random.Random(SEED + 1)
    case_id, truth = _open_failure(store, rng)
    key = "sim-key-123"
    settings.api_key = key
    settings.allowed_hosts = ["testserver"]
    runtime = build_runtime(settings, encoder=HashEncoder(), llm=None)
    headers = {"authorization": f"Bearer {key}"}

    with TestClient(create_app(runtime)) as api:
        assert api.get("/health").status_code == 200
        assert api.post("/v1/triage", json={"case_id": case_id}).status_code == 401   # locked without the key

        panel = api.post("/v1/triage", json={"case_id": case_id}, headers=headers)
        assert panel.status_code == 200, panel.text
        first = panel.json()["actions"][0]["action_id"]

        miss = api.post("/v1/outcome", headers=headers,
                        json={"case_id": case_id, "action_id": first, "outcome": "not_fixed"})
        assert miss.status_code == 200, miss.text
        assert first not in [a["action_id"] for a in miss.json()["next"]["actions"]]

        after = api.post("/v1/outcome", headers=headers,
                         json={"case_id": case_id, "action_id": truth, "outcome": "fixed"})
        assert after.status_code == 200, after.text
        body = after.json()
        assert body["case_closed"] is True
        assert store.get_case(case_id)["final_disposition"] == "fixed"
    print(f"\n[sim 1 api] {case_id}: rejected without key, first action {first} not fixed, "
          f"fixed by {truth}; case closed")
