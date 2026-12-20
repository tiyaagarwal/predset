import numpy as np
import pytest

from predset import RidgeRegression
from predset.datasets import ar_series
from predset.timeseries import EnbPI, lag_features, run_enbpi


def test_lag_features_alignment() -> None:
    X, y = lag_features([1, 2, 3, 4, 5], 2)
    assert X.tolist() == [[1, 2], [2, 3], [3, 4]]
    assert y.tolist() == [3, 4, 5]
    with pytest.raises(ValueError):
        lag_features([1, 2], 2)


def test_ar_series_is_reproducible_and_sized() -> None:
    a = ar_series(200, seed=3)
    assert a.shape == (200,) and np.array_equal(a, ar_series(200, seed=3))


def test_enbpi_covers_stationary_series() -> None:
    covered, total = 0, 0
    for seed in range(6):
        s = ar_series(900, seed=seed)
        lo, hi, y = run_enbpi(lambda: RidgeRegression(1.0), s, n_train=300, alpha=0.1, seed=seed)
        covered += int(np.sum((lo <= y) & (y <= hi)))
        total += y.size
    assert 0.86 <= covered / total <= 0.95


def test_window_tracks_volatility_jump() -> None:
    calm, wild = ar_series(500, noise_sd=0.5, seed=1), ar_series(500, noise_sd=3.0, seed=2)
    s = np.concatenate([calm, wild])
    lo, hi, y = run_enbpi(lambda: RidgeRegression(1.0), s, n_train=300, window=100, seed=0)
    widths = hi - lo
    assert widths[-100:].mean() > 2.5 * widths[:100].mean()
    assert np.mean((lo[-200:] <= y[-200:]) & (y[-200:] <= hi[-200:])) > 0.8


def test_update_extends_and_caps_window() -> None:
    s = ar_series(200, seed=0)
    from predset.timeseries import lag_features as lf

    X, y = lf(s, 3)
    enb = EnbPI(lambda: RidgeRegression(1.0), n_models=5, window=50).fit(X[:100], y[:100])
    assert enb.n_residuals == 50
    enb.update(X[100:110], y[100:110])
    assert enb.n_residuals == 50


def test_errors() -> None:
    with pytest.raises(ValueError):
        EnbPI(lambda: RidgeRegression(), n_models=1)
    with pytest.raises(RuntimeError):
        EnbPI(lambda: RidgeRegression()).predict_interval([[0.0]])
    with pytest.raises(ValueError):
        run_enbpi(lambda: RidgeRegression(), ar_series(50, seed=0), n_train=100)
