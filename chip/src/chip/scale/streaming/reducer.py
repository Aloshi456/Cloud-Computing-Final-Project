#!/usr/bin/env python3
"""Job A reducer.  Sums (fixed, tried) per key and emits the success rate and support."""
import sys

from _common import format_row, sum_sorted

for key, fixed, tried in sum_sorted(sys.stdin):
    sys.stdout.write(format_row(key, fixed, tried) + "\n")
