"""Export a case store to the files the Hadoop and Spark jobs read.

    cases.tsv        one line per closed case (Hadoop Streaming / Job A input):
                     case_id  failure_code  platform  firmware  attempts
                     where attempts = "A-017:not_fixed,A-018:fixed" in action_seq order.
                     One line per case means a Hadoop input split never cuts a case in two,
                     so the mapper can apply the per-case dedupe on its own.
    cases.parquet    one row per closed case, for Job B: idx (global time order), case_id,
                     split (train / val / test), context fields, log_text, attempts.
    taxonomy.json    actions and SOP chunks.

Rows are read with a streaming cursor, so a 1M-case store never sits in memory as dicts.
"""
from __future__ import annotations

import json
import sqlite3
import time
from pathlib import Path

from ..store import CaseStore

_SQL = """
SELECT c.case_id, c.serial, c.platform, c.firmware, c.test_stage, c.failure_code, c.log_text, c.slot,
       c.final_disposition, c.opened_at,
       (SELECT GROUP_CONCAT(action_id || ':' || outcome, ',')
          FROM (SELECT action_id, outcome FROM case_actions a
                 WHERE a.case_id = c.case_id ORDER BY action_seq)) AS attempts
FROM cases c
WHERE c.final_disposition IS NOT NULL
ORDER BY c.opened_at, c.case_id
"""

PARQUET_COLUMNS = ("idx", "case_id", "split", "platform", "firmware", "test_stage", "failure_code",
                   "log_text", "slot", "final_disposition", "opened_at", "attempts")


def split_bounds(n: int) -> tuple[int, int]:
    """Same arithmetic as ``chip.train.split_cases``: oldest 70% train, next 15% val, newest 15% test."""
    return int(round(0.70 * n)), int(round(0.85 * n))


def export(db_path: str | Path, out_dir: str | Path, batch: int = 50_000, log=print) -> dict:
    import pyarrow as pa
    import pyarrow.parquet as pq

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    store = CaseStore(db_path)
    (out / "taxonomy.json").write_text(json.dumps({"actions": store.actions(),
                                                   "sop_chunks": store.sop_chunks()}), encoding="utf-8")
    store.close()

    db = sqlite3.connect(str(db_path))
    n = db.execute("SELECT COUNT(*) FROM cases WHERE final_disposition IS NOT NULL").fetchone()[0]
    a, b = split_bounds(n)
    schema = pa.schema([("idx", pa.int64())] + [(c, pa.string()) for c in PARQUET_COLUMNS[1:]])
    writer = pq.ParquetWriter(str(out / "cases.parquet"), schema, compression="snappy")
    cur = db.execute(_SQL)
    i = 0
    with open(out / "cases.tsv", "w", encoding="utf-8", newline="\n") as tsv:
        while True:
            rows = cur.fetchmany(batch)
            if not rows:
                break
            cols: dict[str, list] = {c: [] for c in PARQUET_COLUMNS}
            for (case_id, _serial, platform, firmware, stage, code, log_text, slot, disp, opened,
                 attempts) in rows:
                tsv.write(f"{case_id}\t{code}\t{platform}\t{firmware}\t{attempts or ''}\n")
                split = "train" if i < a else "val" if i < b else "test"
                for c, v in zip(PARQUET_COLUMNS, (i, case_id, split, platform, firmware, stage, code,
                                                  log_text, slot, disp, opened, attempts or "")):
                    cols[c].append(v)
                i += 1
            writer.write_table(pa.table(cols, schema=schema))
    writer.close()
    db.close()
    info = {"cases": i, "train": a, "val": b - a, "test": i - b,
            "tsv_bytes": (out / "cases.tsv").stat().st_size,
            "parquet_bytes": (out / "cases.parquet").stat().st_size,
            "seconds": round(time.perf_counter() - t0, 2)}
    (out / "export.json").write_text(json.dumps(info, indent=1), encoding="utf-8")
    log(f"[export] {json.dumps(info)}")
    return info
