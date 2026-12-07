"""Job A, single-node reference: global success statistics per (failure_code, platform, firmware, action).

Counting rule, the same as ``Ranker.score`` uses over a case's attempts: inside one case an
action counts once and its last outcome wins (``{action_id: outcome}``), so

    tried(key) = number of cases where the action was attempted
    fixed(key) = number of those cases where it fixed the failure

and the output adds the raw rate fixed/tried and the smoothed rate the ranker uses,
(fixed + 1/n_actions) / (tried + 1).

The mapper/combiner/reducer in ``streaming/`` and the Spark job in ``job_a_spark`` import
``case_pairs`` and ``format_row`` from here, so all three implementations share one rule.
"""
from __future__ import annotations

import sys
from collections import defaultdict
from pathlib import Path

N_ACTIONS = 31          # size of the synthetic action taxonomy (chip.synth.ACTIONS)
SEP = "|"


def case_pairs(line: str) -> list[tuple[str, int]]:
    """One ``cases.tsv`` line -> [(key, fixed)] with one entry per distinct action of the case."""
    parts = line.rstrip("\n").split("\t")
    if len(parts) < 5 or not parts[4]:
        return []
    _case_id, code, platform, firmware, attempts = parts[:5]
    last: dict[str, str] = {}
    for item in attempts.split(","):
        action, _, outcome = item.partition(":")
        last[action] = outcome
    prefix = f"{code}{SEP}{platform}{SEP}{firmware}{SEP}"
    return [(prefix + a, int(o == "fixed")) for a, o in last.items()]


def format_row(key: str, fixed: int, tried: int, n_actions: int = N_ACTIONS) -> str:
    """The one output format every implementation writes: key fields, counts, raw and smoothed rate."""
    code, platform, firmware, action = key.split(SEP)
    rate = fixed / tried if tried else 0.0
    smoothed = (fixed + 1.0 / n_actions) / (tried + 1.0)
    return f"{code}\t{platform}\t{firmware}\t{action}\t{fixed}\t{tried}\t{rate:.6f}\t{smoothed:.6f}"


def compute(tsv_path: str | Path) -> dict[str, list[int]]:
    """-> {key: [fixed, tried]} over every case line in the file."""
    acc: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    with open(tsv_path, encoding="utf-8") as f:
        for line in f:
            for key, fixed in case_pairs(line):
                v = acc[key]
                v[0] += fixed
                v[1] += 1
    return dict(acc)


def table(counts: dict[str, list[int]]) -> list[str]:
    """Sorted output lines, the form all implementations are compared in."""
    return sorted(format_row(k, f, t) for k, (f, t) in counts.items())


def read_table(path: str | Path) -> list[str]:
    """Read output lines from a file or a Hadoop/Spark output directory (part-* files)."""
    p = Path(path)
    files = sorted(p.glob("part-*")) if p.is_dir() else [p]
    lines = []
    for f in files:
        lines += [ln.rstrip("\r\n") for ln in f.read_text(encoding="utf-8").splitlines() if ln.strip()]
    return sorted(lines)


if __name__ == "__main__":       # python -m chip.scale.stats_local cases.tsv out.tsv
    rows = table(compute(sys.argv[1]))
    Path(sys.argv[2]).write_text("\n".join(rows) + "\n", encoding="utf-8")
    print(f"{len(rows)} keys")
