#!/usr/bin/env python3
"""Job A combiner.  Sums (fixed, tried) per key on the map side; the sum is commutative and associative."""
import sys

from _common import sum_sorted

for key, fixed, tried in sum_sorted(sys.stdin):
    sys.stdout.write(f"{key}\t{fixed}\t{tried}\n")
