"""Live demo: the Spark path returns the same ranked actions as the single-node path.

1. Job B runs on Spark (local[n]) over the 600-case store and writes each test case's 15
   nearest resolved cases.
2. For a few test cases, the served ranking (CLM score + neighbours -> p_success) is computed
   twice: with the Ranker's own in-process index, and with Spark's neighbours injected.
3. The two top-3 lists are printed side by side, and the full replay must match eval_report.json.

    chip scale-demo [--workers 4] [--cases 3]
"""
from __future__ import annotations

import json
import shutil
import time
from pathlib import Path

from ..calibrate import Calibration
from ..config import Settings
from ..encoder import make_encoder
from ..service import Heads, Ranker
from ..store import CaseStore
from .knn import load_neighbors, save_neighbors
from .replay import InjectedRanker, replay
from .run_scaling import CHIP, CKPT, export_dir, out_dir


def _replay_settings() -> Settings:
    """A scratch copy of chip/data, so the embedding cache of the committed data is never written to."""
    src, dst = CHIP / "data", CHIP / "data_scale" / "600" / "replay_data"
    dst.mkdir(parents=True, exist_ok=True)
    for f in ("chip_head.pt", "calibration.json", "split.json", "embedding_cache.sqlite", "case_store.sqlite",
              "eval_report.json"):
        if not (dst / f).exists():
            shutil.copy2(src / f, dst / f)
    return Settings(data_dir=dst)


def run(workers: int = 4, n_show: int = 3, log=print) -> dict:
    from .job_b_spark import run as job_b
    from .sparkutil import session
    if not (export_dir(600) / "embeddings.parquet").exists():
        raise SystemExit("run the 600-case export and `python -m chip.scale.precompute` first (see chip/SCALING.md)")
    log(f"[demo] Job B on Spark local[{workers}] over 600 SYNTHETIC cases ...")
    spark = session(f"local[{workers}]", "chip-demo")
    t0 = time.perf_counter()
    qids, lists, info = job_b(spark, export_dir(600), CKPT, "precomputed", partitions=workers)
    spark.stop()
    path = out_dir(600) / "knn_spark_demo.json"
    save_neighbors(path, qids, lists, info)
    log(f"[demo] {info['queries']} queries x {info['index']} indexed cases in {time.perf_counter() - t0:.1f}s "
        f"(map {info['map_s']:.1f}s, merge {info['merge_s']:.1f}s)")

    settings = _replay_settings()
    split = json.loads(settings.split_path.read_text(encoding="utf-8"))
    store = CaseStore(settings.db_path)
    cases = {c["case_id"]: c for c in store.cases(closed_only=True)}
    older = [cases[i] for i in split["train"] + split["val"]]
    enc, heads, cal = make_encoder(settings), Heads(settings.ckpt_path), Calibration.load(settings.calib_path)
    args = (enc, heads, store.actions(), store.sop_chunks(), older, settings, cal)
    single, spark_r = Ranker(*args), InjectedRanker(*args, injected=load_neighbors(path))
    same = 0
    shown = [cases[c] for c in qids[:n_show]]
    for c in shown:
        state = {k: c[k] for k in ("case_id", "platform", "firmware", "test_stage", "failure_code", "log_text",
                                   "slot")} | {"tried": []}
        a = single.rank_actions(state, top_n=3)
        b = spark_r.rank_actions(state, top_n=3)
        fix = next(x["action_id"] for x in c["attempts"] if x["outcome"] == "fixed")
        ok = [x["action_id"] for x in a["actions"]] == [x["action_id"] for x in b["actions"]]
        same += ok
        log(f"\n  {c['case_id']}  {c['failure_code']}  {c['platform']} fw {c['firmware']}   (real fix {fix})")
        log(f"  {'single node':<44}{'spark':<44}")
        for x, y in zip(a["actions"], b["actions"]):
            log(f"  {x['action_id']} {x['name'][:28]:<28} p={x['p_success']:.3f}   "
                f"{y['action_id']} {y['name'][:28]:<28} p={y['p_success']:.3f}")
        log(f"  confidence: {a['confidence']} / {b['confidence']}   {'SAME' if ok else 'DIFFERENT'}")
    r = replay(path, settings)
    log(f"\n[demo] replay with Spark neighbours: first-attempt top-1 {r['first_attempt']['top1']}, "
        f"top-3 {r['first_attempt']['top3']}; matches eval_report.json: {r.get('matches_eval_report')}")
    return {"shown_same": same, "shown": len(shown), "replay": r}
