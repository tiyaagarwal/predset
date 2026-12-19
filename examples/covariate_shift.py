"""Weighted conformal prediction restores coverage under covariate shift.

Plain split conformal calibrated on the source distribution under-covers the shifted
target; weighting calibration points by the density ratio fixes it (here with a learned
logistic density-ratio estimator, no access to the true ratio).

Run: python examples/covariate_shift.py
"""

from __future__ import annotations

import numpy as np

from predset import (
    LogisticDensityRatio,
    RidgeRegression,
    SplitConformalRegressor,
    WeightedConformalRegressor,
    interval_coverage,
)
from predset.datasets import covariate_shift

ALPHA = 0.1
plain_cov, weighted_cov = [], []
for seed in range(30):
    src, tgt = covariate_shift(3000, 3000, shift=1.0, seed=seed)
    fit, cal = slice(0, 1000), slice(1000, 3000)
    base = SplitConformalRegressor(RidgeRegression()).fit(src.X[fit], src.y[fit])
    base.calibrate(src.X[cal], src.y[cal])
    lo, hi = base.predict_interval(tgt.X, ALPHA)
    plain_cov.append(interval_coverage(tgt.y, lo, hi))

    ratio = LogisticDensityRatio().fit(src.X[cal], tgt.X)
    weighted = WeightedConformalRegressor(
        SplitConformalRegressor(RidgeRegression()).fit(src.X[fit], src.y[fit]), ratio
    ).calibrate(src.X[cal], src.y[cal])
    lo, hi = weighted.predict_interval(tgt.X, ALPHA)
    weighted_cov.append(interval_coverage(tgt.y, lo, hi))

print(f"target coverage {1 - ALPHA:.2f}, mean over 30 runs on the shifted target")
print(f"unweighted split conformal: {np.mean(plain_cov):.3f}")
print(f"weighted (estimated ratio): {np.mean(weighted_cov):.3f}")
