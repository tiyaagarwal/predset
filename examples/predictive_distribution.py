"""A calibrated predictive distribution from any point model.

The conformal predictive system turns signed calibration residuals into a CDF for each test
point. Its probability-integral transform of the true target is Uniform(0, 1) whatever the
model; the histogram below should be flat even though the ridge model is badly misspecified.

Run: python examples/predictive_distribution.py
"""

from __future__ import annotations

import numpy as np

from predset import RidgeRegression, SplitConformalPredictiveSystem
from predset.datasets import heteroscedastic

d = heteroscedastic(6000, seed=0)
cps = SplitConformalPredictiveSystem(RidgeRegression(1.0), seed=0)
cps.fit(d.X[:1000], d.y[:1000]).calibrate(d.X[1000:3000], d.y[1000:3000])
X, y = d.X[3000:], d.y[3000:]

pit = cps.cdf(X, y)
counts, _ = np.histogram(pit, bins=10, range=(0.0, 1.0))
print("PIT histogram (10 bins, 3000 test points; flat = 300 each):")
print("  " + " ".join(f"{c:4d}" for c in counts))

for level in (0.5, 0.8, 0.9):
    lo, hi = cps.predict_interval(X, 1.0 - level)
    print(f"equal-tailed {level:.0%} interval: coverage {np.mean((lo <= y) & (y <= hi)):.3f}")
