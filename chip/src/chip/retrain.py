"""Scheduled retrain: train on a snapshot, promote the new heads only if they are no worse.

``chip retrain`` is what the scheduled job runs, on the same data directory as ``chip serve``
(on Azure, an Azure Files share mounted with ``nobrl``, so SQLite's locks do nothing there):

1. Snapshot the case store and the embedding cache into a private temporary directory, with
   SQLite's backup API, and check the snapshot's integrity. Training never touches the live
   database, which the API keeps writing to.
2. Train and calibrate in that directory (``train.train``).
3. Score the live heads and the new heads on the same validation split (top-1, the newest
   cases by ``opened_at``). Promote only if the new top-1 is at least the live one minus
   ``tolerance`` (default 0: no worse).
4. Promote by copying the checkpoint and calibration next to the live ones and renaming them
   into place, so a reader never sees a half-written file. The previous pair is kept as
   ``*.prev``. A running ``chip serve`` picks the new pair up on its own (``Runtime.reload_if_changed``).

Every run writes ``retrain_report.json`` in the data directory, promoted or not.
"""
from __future__ import annotations

import dataclasses
import json
import os
import shutil
import sqlite3
import tempfile
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from .config import Settings
from .encoder import make_encoder
from .service import Heads, action_text, plain_name
from .store import CaseStore
from .text import case_state
from .train import queries, train

REPORT = "retrain_report.json"


def snapshot(src: Path, dst: Path, attempts: int = 3) -> bool:
    """Copy a SQLite file with the backup API; False if there is nothing to copy.

    Without working locks a concurrent write can tear the copy, so check it and try again.
    """
    if not src.exists():
        return False
    for _ in range(attempts):
        dst.unlink(missing_ok=True)
        s, d = sqlite3.connect(f"file:{src}?mode=ro", uri=True), sqlite3.connect(dst)
        try:
            s.backup(d)
            ok = d.execute("PRAGMA integrity_check").fetchone()[0] == "ok"
        finally:
            s.close()
            d.close()
        if ok:
            return True
    raise RuntimeError(f"could not take a consistent snapshot of {src} in {attempts} attempts")


def heads_top1(heads: Heads, store: CaseStore, case_ids: list[str], encoder) -> float | None:
    """Top-1 of the heads alone (state -> action) on the given cases, as in training."""
    if heads.pair is None:
        return None
    cases = {c["case_id"]: c for c in store.cases(closed_only=True)}
    actions, sop_chunks = store.actions(), store.sop_chunks()
    ids = [a["action_id"] for a in actions]
    names = {a["action_id"]: plain_name(a["name"]) for a in actions}
    qs = queries([cases[i] for i in case_ids if i in cases])
    if not qs:
        return None
    za = heads.actions(encoder.embed([action_text(a, sop_chunks) for a in actions]))
    zs = heads.states(encoder.embed([case_state(q["case"], names, upto=q["position"]) for q in qs]))
    picked = np.asarray(zs @ za.T).argmax(1)
    return float(np.mean([ids[p] == q["fix"] for p, q in zip(picked, qs)]))


def _promote(src: Path, dst: Path) -> None:
    """Copy ``src`` beside ``dst``, keep the old ``dst`` as ``.prev``, then rename into place."""
    tmp = dst.with_name(dst.name + ".new")
    shutil.copyfile(src, tmp)
    if dst.exists():
        shutil.copyfile(dst, dst.with_name(dst.name + ".prev"))
    os.replace(tmp, dst)


def retrain(settings: Settings | None = None, encoder=None, epochs: int = 200, seed: int = 0,
            tolerance: float = 0.0, force: bool = False, log=print) -> dict:
    live = settings or Settings()
    with tempfile.TemporaryDirectory(prefix="chip-retrain-") as tmp:
        work = dataclasses.replace(live, data_dir=Path(tmp))
        if not snapshot(live.db_path, work.db_path):
            raise ValueError(f"no case store at {live.db_path}")
        snapshot(live.emb_cache_path, work.emb_cache_path)      # saves re-encoding every case
        store = CaseStore(work.db_path)
        enc = encoder or make_encoder(work)
        log(f"[retrain] snapshot of {live.db_path}: {json.dumps(store.counts())}")

        out = train(work, store, enc, epochs=epochs, seed=seed, log=log)
        split = json.loads(work.split_path.read_text(encoding="utf-8"))
        new_top1 = heads_top1(Heads(work.ckpt_path), store, split["val"], enc)
        live_top1 = heads_top1(Heads(live.ckpt_path if live.ckpt_path.exists() else None),
                               store, split["val"], enc)
        better = live_top1 is None or new_top1 >= live_top1 - tolerance
        promoted = better or force
        if promoted:
            _promote(work.calib_path, live.calib_path)
            _promote(work.split_path, live.split_path)
            _promote(work.ckpt_path, live.ckpt_path)             # last: the reload watches it
        store.close()

    verdict = ("promoted" if better else "promoted (forced)") if promoted else "kept the live model"
    report = {"at": datetime.now(timezone.utc).isoformat(timespec="seconds"), "promoted": promoted,
              "forced": force and not better, "tolerance": tolerance,
              "val_top1": {"new": new_top1, "live": live_top1}, "best_epoch": out["best_epoch"],
              "pairs_train": out["pairs_train"], "pairs_val": out["pairs_val"],
              "cases": {k: len(v) for k, v in split.items()}, "gate": out["calibration"].get("gate")}
    (live.data_dir / REPORT).write_text(json.dumps(report, indent=2), encoding="utf-8")
    fmt = lambda x: "none" if x is None else f"{x:.3f}"  # noqa: E731
    log(f"[retrain] validation top-1: new {fmt(new_top1)}, live {fmt(live_top1)} "
        f"(tolerance {tolerance}) -> {verdict}")
    return report
