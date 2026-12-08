"""Simulation 2: train CHIP on simulated history and replay it on held-out failures.

It builds a synthetic store, trains the heads and calibration, then runs the evaluation
replay on the newest 15% of cases, which training never saw. It checks that the report is
complete and that the numbers are consistent, and that trained heads rank better than the
raw encoder. The data is synthetic, so the numbers show the pipeline works, not how it
performs on real failures.

Run it any time, with no GPU, no LLM and no download:

    python -m pytest chip/tests/test_sim_replay.py -v -s

``-s`` prints the report. Set SIM_CASES and SIM_EPOCHS to make it bigger or slower.
"""
from __future__ import annotations

import os

from chip.config import Settings
from chip.encoder import HashEncoder
from chip.evaluate import evaluate, format_report
from chip.store import CaseStore
from chip.synth import generate
from chip.train import train

N_CASES = int(os.environ.get("SIM_CASES", "300"))
EPOCHS = int(os.environ.get("SIM_EPOCHS", "30"))


def test_train_then_replay_on_held_out_cases(tmp_path):
    settings = Settings(data_dir=tmp_path, encoder_backend="hash")
    store = CaseStore(settings.db_path)
    generate(store, n_cases=N_CASES, seed=5)
    encoder = HashEncoder()

    train(settings, store, encoder, epochs=EPOCHS, seed=0, log=lambda *_: None)
    report = evaluate(settings, store, encoder, log=lambda *_: None)
    print("\n" + format_report(report))

    # the report has every part, and the replay used held-out cases
    assert report["data"].startswith("SYNTHETIC")
    first = report["ranking"]["clm_calibrated"]["first_attempt"]
    assert first["n"] > 0
    assert report["cases"]["test"] > 0

    # rates are proportions, and top-3 can never be below top-1
    for name in ("frequency", "raw_encoder", "clm", "clm_calibrated"):
        for scope in ("first_attempt", "all_states"):
            block = report["ranking"][name][scope]
            if block["top1"] is None:
                continue
            assert 0.0 <= block["top1"] <= block["top3"] <= 1.0, (name, scope, block)

    ece = report["p_success_reliability"]["ece"]
    assert 0.0 <= ece <= 1.0

    # the trained heads rank better than the raw encoder on the same held-out first attempts
    raw = report["ranking"]["raw_encoder"]["first_attempt"]["top1"]
    assert first["top1"] > raw, f"trained top-1 {first['top1']} did not beat raw encoder {raw}"

    # the technician baseline is reported alongside, for comparison
    assert 0.0 <= report["technician"]["first_attempt_fixed"] <= 1.0
