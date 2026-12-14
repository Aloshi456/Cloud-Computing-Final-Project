"""Log cleaning and the state text the encoder sees.

State X is built from the cleaned log, the system context and the actions already
tried (step 1 of the orchestrator sequence).  The encoder has a 512-token window, so
the context fields come first and the log is reduced to its warning / error lines.
"""
from __future__ import annotations

import re
from typing import Iterable

_CONTROL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_TIMESTAMP = re.compile(r"^\s*\[?\d{4}-\d{2}-\d{2}[ T]\d{2}:\d{2}:\d{2}(?:[.,]\d+)?\]?\s*")
_LEVEL = re.compile(r"^(INFO|DEBUG|TRACE|WARN|WARNING|ERROR|FAIL|FATAL|CRIT)\b\s*", re.I)
# Short level tags (`<E>`, `[W]`) as some testers write them, optionally followed by the
# tester's own name (`<E> mtt2: ...`), which says nothing about the failure.
_SHORT_LEVEL = re.compile(r"^[<\[]([DIWEFC])[>\]]\s*(?:[a-z][a-z0-9_-]*:\s+)?")
_SHORT_NAMES = {"D": "DEBUG", "I": "INFO", "W": "WARN", "E": "ERROR", "F": "FAIL", "C": "CRIT"}
_KEEP = {"WARN", "WARNING", "ERROR", "FAIL", "FATAL", "CRIT"}
MAX_LOG_LINES = 24

QUESTION = "Which approved action will fix this failure?"


def clean_log(log_text: str | None, max_lines: int = MAX_LOG_LINES) -> str:
    """Drop timestamps, control characters, INFO chatter and repeats; keep the tail."""
    kept: list[str] = []
    fallback: list[str] = []
    seen: set[str] = set()
    for raw in (log_text or "").splitlines():
        line = _TIMESTAMP.sub("", _CONTROL.sub("", raw)).strip()
        if not line:
            continue
        line = _SHORT_LEVEL.sub(lambda s: _SHORT_NAMES[s.group(1)] + " ", line)
        m = _LEVEL.match(line)
        level = m.group(1).upper() if m else None
        body = " ".join(line.split())
        if body in seen:
            continue
        seen.add(body)
        fallback.append(body)
        if level is None or level in _KEEP:
            kept.append(body)
    lines = kept or fallback          # a log with no warning/error lines is kept whole
    return "\n".join(lines[-max_lines:])


def build_state(platform: str | None, firmware: str | None, test_stage: str | None,
                failure_code: str | None, log_text: str | None,
                tried: Iterable[str] = (), include_tried: bool = True) -> str:
    """Prose state: context first, question last (the layout CLM heads are trained on)."""
    parts = ["Server failed a manufacturing test.",
             f"Platform: {platform or 'unknown'}",
             f"Firmware: {firmware or 'unknown'}",
             f"Test stage: {test_stage or 'unknown'}",
             f"Failure code: {failure_code or 'unknown'}"]
    log = clean_log(log_text)
    if log:
        parts.append("Log:\n" + log)
    tried = [t for t in tried if t]
    if include_tried and tried:
        parts.append("Already tried without success: " + "; ".join(tried))
    return "\n".join(parts) + "\n\n" + QUESTION


def case_state(case: dict, action_names: dict[str, str], upto: int | None = None,
               include_tried: bool = True) -> str:
    """State of a stored case before attempt number ``upto`` (default: after every recorded failure)."""
    attempts = case.get("attempts") or []
    if upto is not None:
        attempts = attempts[:upto]
    tried = [action_names.get(a["action_id"], a["action_id"]) for a in attempts if a["outcome"] != "fixed"]
    return build_state(case.get("platform"), case.get("firmware"), case.get("test_stage"),
                       case.get("failure_code"), case.get("log_text"), tried, include_tried)


def render_name(name: str, slot: str | None) -> str:
    """Taxonomy names are generic ('Reseat DIMM {slot}'); the panel shows the unit ('Reseat DIMM B2')."""
    return " ".join(name.replace("{slot}", slot or "").split())
