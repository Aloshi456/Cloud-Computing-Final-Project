"""The case store (SQLite for the prototype).

Two base tables, ``cases`` (one row per failure) and ``case_actions`` (one row per
attempted action), and a view ``case_store`` that joins them into the flat schema the
mock architecture specifies:

    case_id, serial, platform, firmware, test_stage, failure_code, log_text, action_seq,
    action_id, source, outcome, retest_result, time_min, parts, final_disposition,
    opened_at, closed_at

A case with no attempt yet has no row in the view; that is the only reason the header
lives in its own table.  ``serial`` is TEXT everywhere.

Nothing else in the package touches SQL, so a Delta / Databricks backend can replace
this class without changing callers.
"""
from __future__ import annotations

import json
import sqlite3
import threading
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

SOURCES = ("technician", "clm", "llm", "engineer")   # engineer: resolved an escalated case
OUTCOMES = ("fixed", "not_fixed")
VIEW_COLUMNS = ("case_id", "serial", "platform", "firmware", "test_stage", "failure_code", "log_text",
                "action_seq", "action_id", "source", "outcome", "retest_result", "time_min", "parts",
                "final_disposition", "opened_at", "closed_at")

_SCHEMA = """
CREATE TABLE IF NOT EXISTS cases (
    case_id TEXT PRIMARY KEY,
    serial TEXT NOT NULL,
    platform TEXT, firmware TEXT, test_stage TEXT, failure_code TEXT, log_text TEXT,
    slot TEXT,
    final_disposition TEXT,           -- NULL while open, else 'fixed' / 'escalated'
    opened_at TEXT NOT NULL, closed_at TEXT
);
CREATE TABLE IF NOT EXISTS case_actions (
    case_id TEXT NOT NULL REFERENCES cases(case_id),
    action_seq INTEGER NOT NULL,
    action_id TEXT NOT NULL,
    source TEXT NOT NULL,             -- who proposed it: technician / clm / llm / engineer
    outcome TEXT NOT NULL,            -- fixed / not_fixed
    retest_result TEXT, time_min REAL, parts TEXT, recorded_at TEXT,
    PRIMARY KEY (case_id, action_seq)
);
CREATE TABLE IF NOT EXISTS actions (
    action_id TEXT PRIMARY KEY, name TEXT NOT NULL, sop TEXT, description TEXT
);
CREATE TABLE IF NOT EXISTS sop_chunks (
    id TEXT PRIMARY KEY, page_id TEXT, version TEXT, text TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS triage_log (
    id INTEGER PRIMARY KEY AUTOINCREMENT, case_id TEXT NOT NULL, at TEXT NOT NULL,
    path TEXT NOT NULL, payload TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_cases_serial ON cases(serial);
DROP VIEW IF EXISTS case_store;
CREATE VIEW case_store AS
SELECT c.case_id, c.serial, c.platform, c.firmware, c.test_stage, c.failure_code, c.log_text,
       a.action_seq, a.action_id, a.source, a.outcome, a.retest_result, a.time_min, a.parts,
       c.final_disposition, c.opened_at, c.closed_at
FROM cases c JOIN case_actions a ON a.case_id = c.case_id
ORDER BY c.opened_at, c.case_id, a.action_seq;
"""


def now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S")


class CaseStore:
    def __init__(self, path: str | Path):
        self.path = str(path)
        if self.path != ":memory:":
            Path(self.path).parent.mkdir(parents=True, exist_ok=True)
        self._db = sqlite3.connect(self.path, check_same_thread=False)
        self._db.row_factory = sqlite3.Row
        self._lock = threading.RLock()
        self._defer = 0
        with self._lock:
            self._db.executescript(_SCHEMA)
            self._db.commit()

    def _commit(self) -> None:
        if not self._defer:
            self._db.commit()

    @contextmanager
    def bulk(self):
        """Defer commits to the end of the block: one transaction for a large synthetic load."""
        with self._lock:
            self._defer += 1
            try:
                yield self
            finally:
                self._defer -= 1
                if not self._defer:
                    self._db.commit()

    def close(self) -> None:
        with self._lock:
            self._db.close()

    def _all(self, sql: str, args: Iterable[Any] = ()) -> list[dict]:
        with self._lock:
            return [dict(r) for r in self._db.execute(sql, tuple(args)).fetchall()]

    # ------------------------------------------------------------------ taxonomy / SOPs
    def put_actions(self, actions: Iterable[dict]) -> None:
        with self._lock:
            self._db.executemany(
                "INSERT OR REPLACE INTO actions(action_id, name, sop, description) VALUES (?,?,?,?)",
                [(a["action_id"], a["name"], a.get("sop"), a.get("description")) for a in actions])
            self._db.commit()

    def put_sop_chunks(self, chunks: Iterable[dict]) -> None:
        with self._lock:
            self._db.executemany(
                "INSERT OR REPLACE INTO sop_chunks(id, page_id, version, text) VALUES (?,?,?,?)",
                [(c["id"], c.get("page_id"), c.get("version"), c["text"]) for c in chunks])
            self._db.commit()

    def actions(self) -> list[dict]:
        return self._all("SELECT * FROM actions ORDER BY action_id")

    def sop_chunks(self) -> dict[str, dict]:
        return {r["id"]: r for r in self._all("SELECT * FROM sop_chunks")}

    # ------------------------------------------------------------------ cases
    def open_case(self, case_id: str, serial: str, platform: str, firmware: str, test_stage: str,
                  failure_code: str, log_text: str, slot: str | None = None,
                  opened_at: str | None = None) -> str:
        if not isinstance(serial, str):
            raise TypeError("serial must be text")
        with self._lock:
            self._db.execute(
                "INSERT INTO cases(case_id, serial, platform, firmware, test_stage, failure_code, log_text,"
                " slot, opened_at) VALUES (?,?,?,?,?,?,?,?,?)",
                (case_id, serial, platform, firmware, test_stage, failure_code, log_text, slot,
                 opened_at or now_iso()))
            self._commit()
        return case_id

    def next_case_id(self) -> str:
        with self._lock:
            n = self._db.execute(
                "SELECT COALESCE(MAX(CAST(SUBSTR(case_id, 3) AS INTEGER)), 0) FROM cases").fetchone()[0]
        return f"C-{n + 1:05d}"

    def record_action(self, case_id: str, action_id: str, source: str, outcome: str,
                      retest_result: str | None = None, time_min: float | None = None,
                      parts: str | None = None, at: str | None = None) -> dict:
        """Write one attempted action.  ``fixed`` closes the case."""
        if source not in SOURCES:
            raise ValueError(f"source must be one of {SOURCES}, got {source!r}")
        if source == "engineer":
            raise ValueError("an engineer's fix is recorded with resolve_escalation, on an escalated case")
        if outcome not in OUTCOMES:
            raise ValueError(f"outcome must be one of {OUTCOMES}, got {outcome!r}")
        at = at or now_iso()
        with self._lock:
            case = self._db.execute("SELECT final_disposition FROM cases WHERE case_id=?", (case_id,)).fetchone()
            if case is None:
                raise KeyError(f"unknown case {case_id!r}")
            if case["final_disposition"]:
                raise ValueError(f"case {case_id} is closed ({case['final_disposition']})")
            if self._db.execute("SELECT 1 FROM actions WHERE action_id=?", (action_id,)).fetchone() is None:
                raise ValueError(f"{action_id!r} is not in the action taxonomy")
            seq = self._db.execute("SELECT COALESCE(MAX(action_seq), 0) + 1 FROM case_actions WHERE case_id=?",
                                   (case_id,)).fetchone()[0]
            self._db.execute(
                "INSERT INTO case_actions(case_id, action_seq, action_id, source, outcome, retest_result,"
                " time_min, parts, recorded_at) VALUES (?,?,?,?,?,?,?,?,?)",
                (case_id, seq, action_id, source, outcome,
                 retest_result or ("pass" if outcome == "fixed" else "fail"), time_min, parts, at))
            if outcome == "fixed":
                self._db.execute("UPDATE cases SET final_disposition='fixed', closed_at=? WHERE case_id=?",
                                 (at, case_id))
            self._commit()
        return {"case_id": case_id, "action_seq": seq, "action_id": action_id, "source": source,
                "outcome": outcome}

    def escalate(self, case_id: str, at: str | None = None) -> None:
        with self._lock:
            cur = self._db.execute(
                "UPDATE cases SET final_disposition='escalated', closed_at=? "
                "WHERE case_id=? AND final_disposition IS NULL", (at or now_iso(), case_id))
            self._commit()
            if cur.rowcount == 0:
                raise ValueError(f"case {case_id} is unknown or already closed")

    def resolve_escalation(self, case_id: str, action_id: str, time_min: float | None = None,
                           parts: str | None = None, at: str | None = None) -> dict:
        """Record the fix an engineer found for an escalated case.

        It is one more action row (source ``engineer``, outcome ``fixed``).  The case stays
        ``escalated``, since the bench did not fix it, but now has a known fix, so training
        and the neighbour index can learn from it.  A case is resolved at most once."""
        at = at or now_iso()
        with self._lock:
            case = self._db.execute("SELECT final_disposition FROM cases WHERE case_id=?", (case_id,)).fetchone()
            if case is None:
                raise KeyError(f"unknown case {case_id!r}")
            if case["final_disposition"] != "escalated":
                raise ValueError(f"case {case_id} is not escalated ({case['final_disposition'] or 'open'})")
            if self._db.execute("SELECT 1 FROM case_actions WHERE case_id=? AND outcome='fixed'",
                                (case_id,)).fetchone():
                raise ValueError(f"case {case_id} is already resolved")
            if self._db.execute("SELECT 1 FROM actions WHERE action_id=?", (action_id,)).fetchone() is None:
                raise ValueError(f"{action_id!r} is not in the action taxonomy")
            seq = self._db.execute("SELECT COALESCE(MAX(action_seq), 0) + 1 FROM case_actions WHERE case_id=?",
                                   (case_id,)).fetchone()[0]
            self._db.execute(
                "INSERT INTO case_actions(case_id, action_seq, action_id, source, outcome, retest_result,"
                " time_min, parts, recorded_at) VALUES (?,?,?,?,?,?,?,?,?)",
                (case_id, seq, action_id, "engineer", "fixed", "pass", time_min, parts, at))
            self._commit()
        return {"case_id": case_id, "action_seq": seq, "action_id": action_id, "source": "engineer",
                "outcome": "fixed"}

    def get_case(self, case_id: str) -> dict:
        rows = self._all("SELECT * FROM cases WHERE case_id=?", (case_id,))
        if not rows:
            raise KeyError(f"unknown case {case_id!r}")
        case = rows[0]
        case["attempts"] = self._all(
            "SELECT action_seq, action_id, source, outcome, retest_result, time_min, parts, recorded_at "
            "FROM case_actions WHERE case_id=? ORDER BY action_seq", (case_id,))
        return case

    def cases(self, closed_only: bool = False) -> list[dict]:
        """Every case with its attempts, oldest first."""
        where = "WHERE final_disposition IS NOT NULL" if closed_only else ""
        cases = self._all(f"SELECT * FROM cases {where} ORDER BY opened_at, case_id")
        by_case: dict[str, list[dict]] = {c["case_id"]: [] for c in cases}
        for a in self._all("SELECT * FROM case_actions ORDER BY case_id, action_seq"):
            if a["case_id"] in by_case:
                by_case[a["case_id"]].append(a)
        for c in cases:
            c["attempts"] = by_case[c["case_id"]]
        return cases

    def open_cases_for_serial(self, serial: str, exclude: str | None = None) -> list[str]:
        rows = self._all("SELECT case_id FROM cases WHERE serial=? AND final_disposition IS NULL "
                         "ORDER BY opened_at", (serial,))
        return [r["case_id"] for r in rows if r["case_id"] != exclude]

    def view_rows(self) -> list[dict]:
        """The flat ``case_store`` view: the mock's schema, one row per attempted action."""
        return self._all("SELECT * FROM case_store")

    def counts(self) -> dict:
        with self._lock:
            one = lambda q: self._db.execute(q).fetchone()[0]  # noqa: E731
            return {"cases": one("SELECT COUNT(*) FROM cases"),
                    "open": one("SELECT COUNT(*) FROM cases WHERE final_disposition IS NULL"),
                    "fixed": one("SELECT COUNT(*) FROM cases WHERE final_disposition='fixed'"),
                    "escalated": one("SELECT COUNT(*) FROM cases WHERE final_disposition='escalated'"),
                    "escalated_resolved": one("SELECT COUNT(DISTINCT case_id) FROM case_actions "
                                              "WHERE source='engineer' AND outcome='fixed'"),
                    "action_rows": one("SELECT COUNT(*) FROM case_actions"),
                    "actions": one("SELECT COUNT(*) FROM actions"),
                    "sop_chunks": one("SELECT COUNT(*) FROM sop_chunks")}

    # ------------------------------------------------------------------ triage log
    def log_triage(self, case_id: str, path: str, payload: dict) -> None:
        with self._lock:
            self._db.execute("INSERT INTO triage_log(case_id, at, path, payload) VALUES (?,?,?,?)",
                             (case_id, now_iso(), path, json.dumps(payload)))
            self._db.commit()

    def last_triage(self, case_id: str) -> dict | None:
        rows = self._all("SELECT path, payload FROM triage_log WHERE case_id=? ORDER BY id DESC LIMIT 1",
                         (case_id,))
        return {"path": rows[0]["path"], **json.loads(rows[0]["payload"])} if rows else None
