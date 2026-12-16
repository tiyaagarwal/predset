import math

import numpy as np
import pytest

from predset.classification import SplitConformalClassifier
from predset.classification_metrics import (
    empty_rate,
    mean_set_size,
    set_coverage,
    singleton_rate,
)
from predset.classification_scores import APS, LAC, RAPS, ClassificationScore
from predset.classifiers import SoftmaxRegression
from predset.datasets import gaussian_blobs

ALPHA = 0.1


def test_aps_matrix_known_values() -> None:
    p = np.array([[0.3, 0.5, 0.2]])
    np.testing.assert_allclose(APS().matrix(p, np.array([0.0])), [[0.5, 0.0, 0.8]])
    np.testing.assert_allclose(APS().matrix(p, np.array([1.0])), [[0.8, 0.5, 1.0]])
    np.testing.assert_allclose(APS(randomized=False).matrix(p, np.array([0.3])), [[0.8, 0.5, 1.0]])
    np.testing.assert_allclose(LAC().matrix(p, np.array([0.3])), [[0.7, 0.5, 0.8]])


def test_raps_penalty_applies_beyond_k_reg_only() -> None:
    p = np.array([[0.4, 0.3, 0.2, 0.1]])
    base = APS().matrix(p, np.array([0.0]))
    pen = RAPS(lam=0.5, k_reg=2).matrix(p, np.array([0.0]))
    np.testing.assert_allclose(pen - base, [[0.0, 0.0, 0.5, 1.0]])
    with pytest.raises(ValueError):
        RAPS(lam=-1.0)


def _fixed_model() -> SoftmaxRegression:
    train = gaussian_blobs(4000, spread=1.0, seed=100)
    return SoftmaxRegression().fit(train.X, train.y)


def _coverage_trials(score_name: str, n_calib: int, trials: int = 300) -> np.ndarray:
    model = _fixed_model()
    scores: dict[str, ClassificationScore] = {
        "lac": LAC(),
        "aps": APS(),
        "raps": RAPS(0.05, 2),
        "aps_det": APS(randomized=False),
    }
    out = []
    for seed in range(trials):
        d = gaussian_blobs(n_calib + 400, spread=1.0, seed=seed)
        cp = SplitConformalClassifier(model, scores[score_name], seed=seed)
        cp.calibrate(d.X[:n_calib], d.y[:n_calib])
        out.append(set_coverage(cp.predict_set(d.X[n_calib:], ALPHA), d.y[n_calib:]))
    return np.array(out)


@pytest.mark.parametrize("name", ["lac", "aps", "raps"])
def test_coverage_matches_exact_finite_sample_value(name: str) -> None:
    n_calib = 99
    expected = math.ceil((n_calib + 1) * (1 - ALPHA)) / (n_calib + 1)
    covs = _coverage_trials(name, n_calib)
    stderr = covs.std(ddof=1) / math.sqrt(covs.size)
    assert abs(covs.mean() - expected) < 4 * stderr + 1e-3


def test_deterministic_aps_is_valid_but_gives_larger_sets() -> None:
    covs = _coverage_trials("aps_det", 99)
    stderr = covs.std(ddof=1) / math.sqrt(covs.size)
    assert covs.mean() > 1 - ALPHA - 4 * stderr
    model = _fixed_model()
    d = gaussian_blobs(3000, spread=1.0, seed=11)
    sizes = []
    for score in (APS(), APS(randomized=False)):
        cp = SplitConformalClassifier(model, score, seed=0).calibrate(d.X[:1500], d.y[:1500])
        sizes.append(mean_set_size(cp.predict_set(d.X[1500:], ALPHA)))
    assert sizes[1] > sizes[0]


def test_lac_sets_are_smaller_than_aps_and_raps_shrinks_aps() -> None:
    model = _fixed_model()
    d = gaussian_blobs(3000, spread=1.0, seed=7)
    sizes = {}
    candidates: list[tuple[str, ClassificationScore]] = [
        ("lac", LAC()),
        ("aps", APS()),
        ("raps", RAPS(0.1, 1)),
    ]
    for name, score in candidates:
        cp = SplitConformalClassifier(model, score, seed=0).calibrate(d.X[:1500], d.y[:1500])
        sizes[name] = mean_set_size(cp.predict_set(d.X[1500:], ALPHA))
    assert sizes["lac"] < sizes["aps"]
    assert sizes["raps"] <= sizes["aps"] + 1e-9


def test_sets_are_nested_in_alpha_for_a_fixed_threshold_rule() -> None:
    model = _fixed_model()
    d = gaussian_blobs(1000, spread=1.0, seed=8)
    cp = SplitConformalClassifier(model, LAC()).calibrate(d.X[:500], d.y[:500])
    big = cp.predict_set(d.X[500:], 0.05)
    small = cp.predict_set(d.X[500:], 0.3)
    assert np.all(small <= big)  # every label kept at 30% miscoverage is kept at 5%


def test_too_few_calibration_points_give_full_sets() -> None:
    model = _fixed_model()
    d = gaussian_blobs(30, seed=9)
    cp = SplitConformalClassifier(model).calibrate(d.X[:5], d.y[:5])
    assert cp.predict_set(d.X[5:], 0.05).all()


def test_wrapper_errors_and_fit_path() -> None:
    d = gaussian_blobs(600, seed=10)
    cp = SplitConformalClassifier(SoftmaxRegression(), APS())
    with pytest.raises(RuntimeError):
        cp.predict_set(d.X)
    cp.fit(d.X[:300], d.y[:300]).calibrate(d.X[300:], d.y[300:])
    assert cp.n_calibration == 300
    assert cp.predict_proba(d.X[:4]).shape == (4, 5)
    with pytest.raises(ValueError):
        cp.calibrate(d.X[:0], d.y[:0])
    with pytest.raises(ValueError):
        cp.calibrate(d.X[:10], np.full(10, 9))


def test_set_metrics() -> None:
    sets = np.array([[1, 0, 0], [1, 1, 0], [0, 0, 0], [1, 1, 1]], dtype=bool)
    assert set_coverage(sets, [0, 2, 1, 2]) == pytest.approx(0.5)
    assert mean_set_size(sets) == pytest.approx(1.5)
    assert singleton_rate(sets) == pytest.approx(0.25)
    assert empty_rate(sets) == pytest.approx(0.25)
    with pytest.raises(ValueError):
        mean_set_size([1, 0])
    with pytest.raises(ValueError):
        set_coverage(sets, [0, 1])
