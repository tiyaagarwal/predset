"""Online interval methods on AR(2) series with a volatility regime change.

Each series is 700 calm steps (noise sd 0.5) followed by 700 turbulent ones (sd 3.0). All
methods forecast one step ahead with a ridge AR(5) model trained on the first 300 points and
use scores |y - forecast|. Target coverage 0.90, 20 repeated series.

Run: python benchmarks/timeseries.py
"""

from __future__ import annotations

import numpy as np

from predset import RidgeRegression, lag_features, run_aci_regression, run_enbpi, track_regression
from predset.datasets import ar_series

ALPHA, N_TRAIN, LAGS, REPEATS = 0.1, 300, 5, 20
METHODS = ("static split", "EnbPI (window 100)", "ACI (gamma 0.01)", "tracker (eta 0.5)")
rows: dict[str, list[tuple[float, float, float, float]]] = {name: [] for name in METHODS}


def record(name: str, lo: np.ndarray, hi: np.ndarray, y: np.ndarray) -> None:
    hit = (lo <= y) & (y <= hi)
    half = 700 - LAGS - N_TRAIN  # first forecast target inside the turbulent regime
    rows[name].append((hit.mean(), hit[half:].mean(), (hi - lo).mean(), (hi - lo)[half:].mean()))


for seed in range(REPEATS):
    calm = ar_series(700, noise_sd=0.5, seed=seed)
    s = np.concatenate([calm, ar_series(700, noise_sd=3.0, seed=1000 + seed)])
    X, y = lag_features(s, LAGS)
    model = RidgeRegression(1.0).fit(X[:N_TRAIN], y[:N_TRAIN])
    pred = model.predict(X)
    yt, pt = y[N_TRAIN:], pred[N_TRAIN:]

    q = np.quantile(np.abs(y[:N_TRAIN] - pred[:N_TRAIN]), 1 - ALPHA)
    record("static split", pt - q, pt + q, yt)
    lo, hi, tgt = run_enbpi(
        lambda: RidgeRegression(1.0), s, n_lags=LAGS, n_train=N_TRAIN,
        alpha=ALPHA, window=100, seed=seed,
    )
    record("EnbPI (window 100)", lo, hi, tgt)
    lo, hi, _ = run_aci_regression(y, pred, ALPHA, 0.01, window=100, warmup=N_TRAIN)
    record("ACI (gamma 0.01)", lo, hi, yt)
    lo, hi, _ = track_regression(yt, pt, ALPHA, 0.5)
    record("tracker (eta 0.5)", lo, hi, yt)

print("| method | coverage | coverage, turbulent regime | mean width | width, turbulent regime |")
print("|---|---|---|---|---|")
for name, vals in rows.items():
    c, ch, w, wh = np.mean(vals, axis=0)
    print(f"| {name} | {c:.3f} | {ch:.3f} | {w:.2f} | {wh:.2f} |")
