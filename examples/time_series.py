"""One-step-ahead intervals for an AR(2) series whose noise level jumps.

A threshold calibrated on the calm training period loses coverage once volatility rises;
EnbPI's sliding residual window and the O(1)-memory quantile tracker both recover it.

Run: python examples/time_series.py
"""

from __future__ import annotations

import numpy as np

from predset import RidgeRegression, lag_features, run_enbpi, track_regression
from predset.datasets import ar_series

ALPHA, N_TRAIN, LAGS = 0.1, 300, 5
calm, wild = ar_series(700, noise_sd=0.5, seed=0), ar_series(700, noise_sd=3.0, seed=1)
series = np.concatenate([calm, wild])
X, y = lag_features(series, LAGS)
model = RidgeRegression(1.0).fit(X[:N_TRAIN], y[:N_TRAIN])
pred = model.predict(X)
target, forecast = y[N_TRAIN:], pred[N_TRAIN:]
turbulent = slice(700 - LAGS - N_TRAIN, None)


def report(name: str, lo: np.ndarray, hi: np.ndarray) -> None:
    hit = (lo <= target) & (target <= hi)
    print(f"{name:<22} coverage {hit.mean():.3f}   turbulent regime {hit[turbulent].mean():.3f}"
          f"   mean width {np.mean(hi - lo):.2f}")


q = np.quantile(np.abs(y[:N_TRAIN] - pred[:N_TRAIN]), 1 - ALPHA)
report("static split", forecast - q, forecast + q)
lo, hi, _ = run_enbpi(lambda: RidgeRegression(1.0), series, n_lags=LAGS, n_train=N_TRAIN,
                      alpha=ALPHA, window=100)
report("EnbPI (window 100)", lo, hi)
lo, hi, _ = track_regression(target, forecast, ALPHA, eta=0.5)
report("quantile tracker", lo, hi)
