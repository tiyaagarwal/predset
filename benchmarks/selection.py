"""Conformal selection: FDR and power versus a naive plug-in rule.

Candidates have a model score mu and an outcome y = mu + N(0, 0.7^2). The goal is to pick
test units with y > 1 while keeping the false-discovery rate below alpha = 0.2. The naive
rule picks every unit with mu above the threshold; BH on conformal p-values calibrates the
cut-off. 2000 calibration / 2000 test units, 200 repeats.

Run: python benchmarks/selection.py
"""

from __future__ import annotations

import numpy as np

from predset import conformal_select

ALPHA, C, REPEATS = 0.2, 1.0, 200
out: dict[str, list[tuple[float, float, int]]] = {"naive (mu > c)": [], "conformal selection": []}

for seed in range(REPEATS):
    rng = np.random.default_rng(seed)
    mu = rng.normal(size=4000)
    y = mu + rng.normal(scale=0.7, size=4000)
    truth = y[2000:] > C
    picks = {
        "naive (mu > c)": mu[2000:] > C,
        "conformal selection": conformal_select(y[:2000], mu[:2000], mu[2000:], C, ALPHA),
    }
    for name, sel in picks.items():
        n = int(sel.sum())
        fdp = float(np.sum(sel & ~truth)) / max(n, 1)
        power = float(np.sum(sel & truth)) / max(int(truth.sum()), 1)
        out[name].append((fdp, power, n))

print(f"| rule | FDR (target {ALPHA}) | power | mean selected |")
print("|---|---|---|---|")
for name, vals in out.items():
    f, p, n = np.mean(vals, axis=0)
    print(f"| {name} | {f:.3f} | {p:.3f} | {n:.1f} |")
