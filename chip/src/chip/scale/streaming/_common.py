"""Shared by the streaming scripts.  On a cluster, ship stats_local.py with ``-files`` so it imports from the task's working directory."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.getcwd())
try:
    from chip.scale.stats_local import case_pairs, format_row  # noqa: F401
except ImportError:                                           # Hadoop task: flat files in the cwd
    from stats_local import case_pairs, format_row            # noqa: F401


def sum_sorted(lines):
    """Hadoop hands a combiner / reducer its input sorted by key: yield (key, fixed, tried) per key."""
    key, fixed, tried = None, 0, 0
    for line in lines:
        k, f, t = line.rstrip("\r\n").split("\t")
        if k != key:
            if key is not None:
                yield key, fixed, tried
            key, fixed, tried = k, 0, 0
        fixed += int(f)
        tried += int(t)
    if key is not None:
        yield key, fixed, tried
