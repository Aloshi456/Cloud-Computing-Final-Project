"""Scheduled retrain: snapshot, promote only if no worse, and the server's hot reload.  Hash encoder."""
from __future__ import annotations

import json

import pytest

from chip.config import Settings
from chip.encoder import HashEncoder
from chip.retrain import REPORT, retrain
from chip.runtime import build_runtime
from chip.store import CaseStore
from chip.synth import generate


@pytest.fixture()
def live(tmp_path):
    s = Settings(data_dir=tmp_path, encoder_backend="hash")
    generate(CaseStore(s.db_path), n_cases=120, seed=5)
    return s


def run(settings, **kw):
    return retrain(settings, encoder=HashEncoder(), epochs=5, log=lambda *a: None, **kw)


def test_first_retrain_promotes_and_leaves_the_store_alone(live):
    before = CaseStore(live.db_path).counts()
    report = run(live)
    assert report["promoted"] and report["val_top1"]["live"] is None
    assert live.ckpt_path.exists() and live.calib_path.exists()
    assert json.loads((live.data_dir / REPORT).read_text())["promoted"] is True
    assert CaseStore(live.db_path).counts() == before
    assert not list(live.data_dir.glob("*.new"))


def test_worse_model_is_kept_out_unless_forced(live):
    run(live)
    promoted = live.ckpt_path.read_bytes()
    # a tolerance of -1 asks the new heads to beat the live ones by a whole point of top-1
    report = run(live, seed=1, tolerance=-1.0)
    assert not report["promoted"] and live.ckpt_path.read_bytes() == promoted

    report = run(live, seed=1, tolerance=-1.0, force=True)
    assert report["promoted"] and report["forced"]
    assert live.ckpt_path.with_name(live.ckpt_path.name + ".prev").read_bytes() == promoted


def test_server_reloads_a_promoted_model_once_files_settle(live):
    rt = build_runtime(live, encoder=HashEncoder(), llm=None)
    assert not rt.service.trained and rt.health()["model_updated"] is None
    assert not rt.reload_if_changed()                 # nothing new

    run(live)
    assert not rt.reload_if_changed()                 # first sight of the new files: wait
    assert rt.reload_if_changed()                     # unchanged since: load
    assert rt.service.trained and rt.orchestrator.service is rt.service
    assert rt.health()["model_updated"]
    assert not rt.reload_if_changed()                 # already loaded
