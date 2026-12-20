"""Symmetric versus asymmetric CQR under right-skewed noise.

y = x + Exponential(1) noise, 1000 train / 1000 calibration / 2000 test, 30 repeats, target
coverage 0.90. Two bands: a well-fitted pair of quantile regressions, and a deliberately crude
band (ridge mean +/- 0.5) whose two sides are miscalibrated by different amounts.

Run: python benchmarks/skewed.py
"""

from __future__ import annotations

import numpy as np
import numpy.typing as npt

from predset import (
    AsymmetricCQR,
    CQRScore,
    QuantilePair,
    RidgeRegression,
    SplitConformalRegressor,
)

FloatArray = npt.NDArray[np.float64]

ALPHA, REPEATS = 0.1, 30


class CrudeBand:
    """Ridge mean plus/minus a fixed half-width, as a ``(lo, hi)`` column model."""

    def __init__(self) -> None:
        self.mean = RidgeRegression(1.0)

    def fit(self, X: FloatArray, y: FloatArray) -> CrudeBand:
        self.mean.fit(X, y)
        return self

    def predict(self, X: FloatArray) -> FloatArray:
        m = self.mean.predict(X)
        return np.column_stack([m - 0.5, m + 0.5])


bands = {"quantile regression": lambda: QuantilePair(nominal_alpha=ALPHA), "crude band": CrudeBand}
stats: dict[tuple[str, str], list[tuple[float, float, float, float]]] = {}

for seed in range(REPEATS):
    rng = np.random.default_rng(seed)
    X = rng.uniform(-2, 2, size=(4000, 1))
    y = X[:, 0] + rng.exponential(size=4000)
    tr, ca, te = slice(0, 1000), slice(1000, 2000), slice(2000, None)
    for band, make in bands.items():
        sym = SplitConformalRegressor(make(), CQRScore())
        sym.fit(X[tr], y[tr]).calibrate(X[ca], y[ca])
        asym = AsymmetricCQR(make()).fit(X[tr], y[tr]).calibrate(X[ca], y[ca])
        for name, model in (("symmetric CQR", sym), ("asymmetric CQR", asym)):
            lo, hi = model.predict_interval(X[te], ALPHA)
            stats.setdefault((band, name), []).append((
                float(np.mean((y[te] >= lo) & (y[te] <= hi))),
                float(np.mean(y[te] < lo)),
                float(np.mean(y[te] > hi)),
                float(np.mean(hi - lo)),
            ))

print("| base band | method | coverage | below lower | above upper | mean width |")
print("|---|---|---|---|---|---|")
for (band, name), vals in stats.items():
    c, b, a, w = np.mean(vals, axis=0)
    print(f"| {band} | {name} | {c:.3f} | {b:.3f} | {a:.3f} | {w:.3f} |")
