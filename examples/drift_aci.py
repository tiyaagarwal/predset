"""Adaptive conformal inference on a drifting stream.

A static interval calibrated on the first 500 points loses coverage once the noise
volatility ramps up; ACI tracks the drift and recovers the long-run target.

Run: python examples/drift_aci.py
"""

from __future__ import annotations

import numpy as np

from predset import conformal_quantile, run_aci_regression
from predset.datasets import drifting_stream

ALPHA = 0.1
y, pred = drifting_stream(5000, drift="volatility", seed=0)

# Static baseline: one conformal quantile from the first 500 points, reused forever.
q = conformal_quantile(np.abs(y[:500] - pred[:500]), ALPHA)
test = slice(500, None)
static_hit = np.abs(y[test] - pred[test]) <= q

lo, hi, _ = run_aci_regression(y, pred, ALPHA, gamma=0.01, window=200, warmup=500)
aci_hit = (y[test] >= lo) & (y[test] <= hi)

print(f"target coverage: {1 - ALPHA:.2f}")
print(f"static split interval, long-run coverage: {static_hit.mean():.3f}")
print(f"ACI,                   long-run coverage: {aci_hit.mean():.3f}")
last = slice(-1000, None)
print(f"last 1000 points  static: {static_hit[last].mean():.3f}   ACI: {aci_hit[last].mean():.3f}")
