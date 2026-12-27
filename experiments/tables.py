"""Mean and standard error over instances, from result rows.

    python -m experiments.tables results/grid.jsonl
    python -m experiments.tables results/departures.jsonl
"""
from __future__ import annotations

import json
import math
import sys
from collections import defaultdict


def group(row):
    """What identifies a cell: the spec without its instance number."""
    kind, *f = row["key"].split(":")
    if kind == "base":
        return kind, f[1], f[2], f[0]
    if kind == "scale":
        return kind, "20", f[0], "best"
    if kind == "oracle":
        return None
    return kind, f[0], f[1], ":".join(f[3:])


def main(paths):
    cells = defaultdict(list)
    for path in paths:
        for line in open(path):
            row = json.loads(line)
            if "error" not in row and group(row) and "energy" in row:
                cells[group(row)].append(row["energy"])
    print(f"{'kind':8} {'beta':>5} {'n':>6}  {'setting':18} {'energy':>7} {'se':>6} {'N':>3}")
    for (kind, beta, n, setting), v in sorted(cells.items(), key=lambda c: (
            c[0][0], float(c[0][1]), int(c[0][2]), c[0][3])):
        mean = sum(v) / len(v)
        se = math.sqrt(sum((x - mean) ** 2 for x in v) / (len(v) - 1) / len(v)) if len(v) > 1 else 0.0
        print(f"{kind:8} {beta:>5} {n:>6}  {setting:18} {mean:7.4f} {se:6.4f} {len(v):3}")


if __name__ == "__main__":
    main(sys.argv[1:])
