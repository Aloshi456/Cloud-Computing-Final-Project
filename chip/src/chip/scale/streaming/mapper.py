#!/usr/bin/env python3
"""Job A mapper.  cases.tsv line -> ``key \t fixed \t 1`` per distinct action in the case."""
import sys

from _common import case_pairs

out = sys.stdout
for line in sys.stdin:
    for key, fixed in case_pairs(line):
        out.write(f"{key}\t{fixed}\t1\n")
