"""Bias of E0 for every compressed vertex against the uncompressed one.

    python3 notebooks/bias.py calcs/systematics/compare calcs/systematics/compare-replica

Each argument is a group of calculations named n<grid>-<vertex>; n<grid>-full
(and n<grid>-full-2, ...) is the reference of that grid. Runs of the same name in
several groups are averaged with weights 1/σ². Printed per vertex: E0, bias,
|bias| + 2σ (the accuracy bar is 1 meV), and the change of the mean order and of
the sign. A bias that is small while the mean order is far off is a cancellation.
σ of a bias contains the error of the reference, which all rows of a grid share.
"""

import json
import re
import sys
from collections import defaultdict
from math import hypot, sqrt
from pathlib import Path


def average(values):
    """Mean with weights 1/σ², its σ, and χ² per degree of freedom (None for one value)."""
    w = [1 / s**2 for _, s in values]
    mean = sum(wi * v for wi, (v, _) in zip(w, values)) / sum(w)
    chi2 = sum(((v - mean) / s) ** 2 for v, s in values)
    return mean, 1 / sqrt(sum(w)), chi2 / (len(values) - 1) if len(values) > 1 else None


def load(groups):
    runs = defaultdict(lambda: defaultdict(list))  # grid -> vertex -> reports
    for group in groups:
        for path in sorted(Path(group).glob("n*/results/merged.json")):
            grid, vertex = re.fullmatch(r"n(\d+)-(.+)", path.parts[-3]).groups()
            vertex = re.sub(r"^full-\d+$", "full", vertex)
            runs[int(grid)][vertex].append(json.loads(path.read_text()))
    return runs


def observable(reports, key):
    return average([(r[key]["mean"], r[key]["stderr"]) for r in reports])


def main(groups):
    for grid, vertices in sorted(load(groups).items()):
        if "full" not in vertices:
            print(f"n = {grid}: no reference yet, {len(vertices)} vertices")
            continue
        ref = {k: observable(vertices["full"], k) for k in ("e0_thermo", "mean_order", "sign")}
        e, s, chi2 = ref["e0_thermo"]
        print(f"\nn = {grid}: reference {e * 1e3:.3f} ± {s * 1e3:.3f} meV from {len(vertices['full'])} runs"
              + (f", χ²/dof {chi2:.1f}" if chi2 is not None else ""))
        print(f"{'vertex':22s} {'E0 [meV]':>18s} {'bias [meV]':>16s} {'|b|+2σ':>7s}  {'Δorder (z)':>14s} {'Δsign (z)':>16s}")
        for vertex, reports in sorted(vertices.items()):
            if vertex == "full":
                continue
            m, sm, _ = observable(reports, "e0_thermo")
            b, sb = (m - e) * 1e3, hypot(sm, s) * 1e3
            row = f"{vertex:22s} {m * 1e3:10.3f} ± {sm * 1e3:.3f} {b:+8.3f} ± {sb:.3f} {abs(b) + 2 * sb:7.2f}{' ' if abs(b) + 2 * sb < 1 else '*'} "
            for key, digits in (("mean_order", 2), ("sign", 4)):
                x, sx, _ = observable(reports, key)
                d = x - ref[key][0]
                row += f" {d:+8.{digits}f} ({d / hypot(sx, ref[key][1]):+4.0f})"
            print(row)
        print("*: misses the bar of 1 meV")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    main(sys.argv[1:])
