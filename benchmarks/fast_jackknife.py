"""Closed-form leave-one-out jackknife+ versus explicit refitting.

Run: python benchmarks/fast_jackknife.py
"""

from __future__ import annotations

import time

import numpy as np

from predset import CrossConformalRegressor, RidgeJackknifePlus, RidgeRegression
from predset.datasets import heteroscedastic

print("| n | refit (s) | closed form (s) | speedup | max interval difference |")
print("|---|---|---|---|---|")
for n in (200, 500, 1000, 2000):
    d = heteroscedastic(n + 100, n_features=5, seed=0)
    X, y, Xt = d.X[:n], d.y[:n], d.X[n:]
    t0 = time.perf_counter()
    slow = CrossConformalRegressor(lambda: RidgeRegression(1.0)).fit(X, y)
    lo_s, hi_s = slow.predict_interval(Xt, 0.1)
    t_slow = time.perf_counter() - t0
    t0 = time.perf_counter()
    lo_f, hi_f = RidgeJackknifePlus(1.0).fit(X, y).predict_interval(Xt, 0.1)
    t_fast = time.perf_counter() - t0
    diff = max(np.abs(lo_s - lo_f).max(), np.abs(hi_s - hi_f).max())
    print(f"| {n} | {t_slow:.3f} | {t_fast:.4f} | {t_slow / t_fast:.0f}x | {diff:.1e} |")
