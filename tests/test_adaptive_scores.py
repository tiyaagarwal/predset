import math

import numpy as np
import numpy.typing as npt
import pytest

from predset.datasets import heteroscedastic
from predset.interval_models import MeanScale, QuantilePair
from predset.metrics import interval_coverage
from predset.models import RidgeRegression, polynomial_features
from predset.regression import SplitConformalRegressor
from predset.scores import CQRScore, NormalizedResidual

FloatArray = npt.NDArray[np.float64]
BoolArray = npt.NDArray[np.bool_]
ALPHA = 0.1


def _build(kind: str) -> SplitConformalRegressor:
    if kind == "abs":
        return SplitConformalRegressor(RidgeRegression(1.0))
    if kind == "normalized":
        return SplitConformalRegressor(MeanScale(), NormalizedResidual())
    return SplitConformalRegressor(QuantilePair(nominal_alpha=ALPHA), CQRScore())


def _trial(kind: str, seed: int, n_calib: int = 200) -> tuple[FloatArray, BoolArray, FloatArray]:
    data = heteroscedastic(400 + n_calib + 1000, seed=seed)
    X = polynomial_features(data.X, 4)
    y = data.y
    cal = slice(400, 400 + n_calib)
    cp = _build(kind).fit(X[:400], y[:400]).calibrate(X[cal], y[cal])
    Xt, yt = X[400 + n_calib :], y[400 + n_calib :]
    lo, hi = cp.predict_interval(Xt, ALPHA)
    return data.X[400 + n_calib :, 0], (yt >= lo) & (yt <= hi), hi - lo


@pytest.mark.parametrize("kind", ["abs", "normalized", "cqr"])
def test_marginal_coverage_is_valid_for_every_score(kind: str) -> None:
    n_calib = 99
    expected = math.ceil((n_calib + 1) * (1 - ALPHA)) / (n_calib + 1)
    covs = np.array([_trial(kind, s, n_calib)[1].mean() for s in range(200)])
    stderr = covs.std(ddof=1) / math.sqrt(covs.size)
    assert abs(covs.mean() - expected) < 4 * stderr + 1e-3


def _tail_gap(kind: str) -> float:
    """Coverage in the low-noise centre minus coverage in the high-noise tails."""
    centre, tail = [], []
    for s in range(40):
        x0, covered, _ = _trial(kind, s)
        centre.append(covered[np.abs(x0) < 0.5].mean())
        tail.append(covered[np.abs(x0) > 1.5].mean())
    return float(np.mean(centre) - np.mean(tail))


def test_adaptive_scores_reduce_the_centre_tail_coverage_gap() -> None:
    gaps = {k: _tail_gap(k) for k in ("abs", "normalized", "cqr")}
    assert gaps["abs"] > 0.15  # constant width: over-covers the centre, under-covers tails
    assert abs(gaps["normalized"]) < gaps["abs"] / 2
    assert abs(gaps["cqr"]) < gaps["abs"] / 2


def test_adaptive_interval_width_tracks_true_noise_level() -> None:
    x0, _, width_norm = _trial("normalized", 0)
    _, _, width_abs = _trial("abs", 0)
    assert np.corrcoef(np.abs(x0), width_norm)[0, 1] > 0.7
    assert np.ptp(width_abs) < 1e-9


def test_cqr_threshold_can_be_negative_and_intervals_stay_ordered() -> None:
    data = heteroscedastic(3000, seed=2)
    X = polynomial_features(data.X, 4)
    # Deliberately wide nominal quantiles (1% / 99%), then ask for 50% intervals.
    cp = SplitConformalRegressor(QuantilePair(nominal_alpha=0.02), CQRScore())
    cp.fit(X[:1000], data.y[:1000]).calibrate(X[1000:2000], data.y[1000:2000])
    assert cp.threshold(0.5) < 0
    lo, hi = cp.predict_interval(X[2000:], 0.5)
    assert interval_coverage(data.y[2000:], lo, hi) > 0.45


def test_normalized_scale_is_floored_and_models_validate() -> None:
    model = MeanScale(min_scale=0.5).fit(np.linspace(0, 1, 20)[:, None], np.zeros(20))
    assert np.all(model.predict(np.array([[0.3]]))[:, 1] >= 0.5)
    with pytest.raises(ValueError):
        MeanScale(min_scale=0.0)
    with pytest.raises(ValueError):
        QuantilePair(nominal_alpha=1.5)
