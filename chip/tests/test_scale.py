"""The scaling-study jobs agree with their single-node references (no download, no GPU)."""
from __future__ import annotations

import random
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from chip.scale.export import export
from chip.scale.knn import K, compare, local_topk, merge
from chip.scale.stats_local import case_pairs, compute, format_row, table
from chip.store import CaseStore
from chip.synth import generate

STREAMING = Path(__file__).resolve().parents[1] / "src" / "chip" / "scale" / "streaming"


@pytest.fixture(scope="module")
def exported(tmp_path_factory):
    d = tmp_path_factory.mktemp("scale")
    store = CaseStore(d / "case_store.sqlite")
    generate(store, n_cases=120, seed=3)
    store.close()
    export(d / "case_store.sqlite", d / "export", log=lambda *a: None)
    return d


def test_bulk_generation_is_deterministic_and_ids_sort_numerically(tmp_path):
    a, b = CaseStore(tmp_path / "a.sqlite"), CaseStore(tmp_path / "b.sqlite")
    generate(a, 40, seed=5); generate(b, 40, seed=5)
    assert a.view_rows() == b.view_rows()
    ids = [c["case_id"] for c in a.cases()]
    assert ids == sorted(ids) and ids[0] == "C-00001"           # width 5 kept below 100 000 cases


def test_case_pairs_counts_each_action_once_per_case_last_outcome_wins():
    pairs = case_pairs("C-1\tMEM\tAtlas\t4.3\tA-017:not_fixed,A-018:not_fixed,A-017:fixed\n")
    assert sorted(pairs) == [("MEM|Atlas|4.3|A-017", 1), ("MEM|Atlas|4.3|A-018", 0)]
    assert format_row("MEM|Atlas|4.3|A-017", 1, 2, n_actions=31).split("\t")[4:] == \
        ["1", "2", "0.500000", f"{(1 + 1 / 31) / 3:.6f}"]


def test_export_matches_store(exported):
    lines = (exported / "export" / "cases.tsv").read_text().splitlines()
    store = CaseStore(exported / "case_store.sqlite")
    assert len(lines) == store.counts()["fixed"] + store.counts()["escalated"]
    attempts = sum(ln.split("\t")[4].count(",") + 1 for ln in lines)
    assert attempts == store.counts()["action_rows"]


def test_streaming_pipeline_equals_local_reference(exported):
    """mapper | sort | combiner | sort | reducer, as Hadoop runs it, with and without the combiner."""
    tsv = exported / "export" / "cases.tsv"
    ref = table(compute(tsv))
    py = sys.executable

    def step(script, data):
        return subprocess.run([py, str(STREAMING / script)], input=data, capture_output=True, text=True,
                              check=True).stdout

    mapped = step("mapper.py", tsv.read_text())
    srt = lambda s: "".join(sorted(s.splitlines(keepends=True)))        # noqa: E731
    with_comb = step("reducer.py", srt(step("combiner.py", srt(mapped))))
    without = step("reducer.py", srt(mapped))
    assert sorted(with_comb.splitlines()) == ref
    assert sorted(without.splitlines()) == ref


def test_spark_job_a_equals_local_reference(exported):
    pytest.importorskip("pyspark")
    from chip.scale.job_a_spark import VARIANTS, run
    from chip.scale.sparkutil import session
    tsv = exported / "export" / "cases.tsv"
    ref = table(compute(tsv))
    spark = session("local[2]", "chip-test")
    try:
        for v in VARIANTS:
            rows, _ = run(spark, str(tsv), v, partitions=4)
            assert rows == ref, v
    finally:
        spark.stop()


def test_per_partition_topk_merge_equals_brute_force():
    rng = np.random.default_rng(0)
    zs = rng.normal(size=(500, 16)).astype(np.float32)
    zs[100] = zs[7]                                   # an exact tie: lower index must win
    zq = rng.normal(size=(5, 16)).astype(np.float32)
    idx = np.arange(500)
    sims = zq @ zs.T
    brute = [[(-float(sims[q, j]), int(j)) for j in np.argsort(-sims[q], kind="stable")[:K]] for q in range(5)]
    parts = [(zs[i:i + 77], idx[i:i + 77]) for i in range(0, 500, 77)]
    random.Random(1).shuffle(parts)                    # merge order must not matter
    merged = [[] for _ in range(5)]
    for z, ix in parts:
        for q, lst in enumerate(local_topk(z, ix, zq)):
            merged[q] = merge(merged[q], lst)
    assert [[i for _, i in m] for m in merged] == [[i for _, i in b] for b in brute]


def test_compare_accepts_only_boundary_ties():
    ref = {"q": [(1, 0.9), (2, 0.8), (3, 0.7)]}
    assert compare(ref, {"q": [(1, 0.9), (2, 0.8), (4, 0.7)]})["tie_equivalent"] == 1
    assert compare(ref, {"q": [(1, 0.9), (4, 0.8), (3, 0.7)]})["mismatched"] == 1


def test_crash_damage_is_detected_and_repaired(tmp_path, monkeypatch):
    """An OS crash (BSOD) leaves files extended with NUL bytes; the sweep and the precompute
    resume must not trust them."""
    pa = pytest.importorskip("pyarrow")
    pq = pytest.importorskip("pyarrow.parquet")
    from chip.scale import precompute, run_scaling

    # scaling.csv with a NUL tail: the next append lands on a clean line and done() sees it
    monkeypatch.setattr(run_scaling, "RESULTS", tmp_path)
    row = dict(job="A", impl="local", variant="v", size=10, workers=1, rep=0, seconds=1.0,
               shuffle_bytes=0, correct=True, detail={})
    run_scaling.record(row)
    with open(tmp_path / "scaling.csv", "ab") as f:
        f.write(b"\x00" * 1323)
    run_scaling.record({**row, "rep": 1})
    assert b"\x00" not in (tmp_path / "scaling.csv").read_bytes()
    assert run_scaling.done("A", "local", "v", 10, 1, 0) and run_scaling.done("A", "local", "v", 10, 1, 1)

    # a parquet part that is all NULs, or has the wrong row count, is not accepted as finished
    good = tmp_path / "good.parquet"
    pq.write_table(pa.table({"idx": list(range(5))}), str(good))
    bad = tmp_path / "bad.parquet"
    bad.write_bytes(b"\x00" * good.stat().st_size)
    assert precompute._part_ok(good, 5)
    assert not precompute._part_ok(good, 6)
    assert not precompute._part_ok(bad, 5)
