import numpy as np
import pytest

from predset.risk import MultilabelFNRControl, crc_lambda, false_negative_rate


def _multilabel(n: int, k: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Labels are Bernoulli(p); the 'model' reports a noisy version of p."""
    rng = np.random.default_rng(seed)
    p = rng.beta(0.6, 1.5, size=(n, k))
    truth = rng.random((n, k)) < p
    noisy = np.clip(p + rng.normal(scale=0.1, size=p.shape), 0.001, 0.999)
    return noisy, truth


def test_false_negative_rate() -> None:
    sets = np.array([[1, 0, 1], [0, 0, 0], [1, 1, 1]], dtype=bool)
    truth = np.array([[1, 1, 0], [0, 0, 0], [0, 1, 1]], dtype=bool)
    assert false_negative_rate(sets, truth).tolist() == [0.5, 0.0, 0.0]
    with pytest.raises(ValueError):
        false_negative_rate(sets, truth[:2])


def test_crc_reduces_to_conformal_quantile_for_miscoverage_loss() -> None:
    # Loss 1[score > lambda]; with B = 1 the CRC lambda is the ceil((n+1)(1-alpha))-th score.
    rng = np.random.default_rng(0)
    scores = rng.random(99)
    grid = np.sort(np.concatenate([scores, [2.0]]))
    losses = (scores[:, None] > grid[None, :]).astype(float)
    lam = crc_lambda(losses, grid, alpha=0.1)
    assert lam == np.sort(scores)[89]  # ceil(100 * 0.9) = 90th smallest


def test_crc_validation() -> None:
    grid = np.array([0.0, 0.5, 1.0])
    good = np.array([[1.0, 0.5, 0.0]])
    assert crc_lambda(good, grid, 0.9) == 0.5
    with pytest.raises(ValueError, match="non-increasing"):
        crc_lambda(np.array([[0.0, 0.5, 1.0]]), grid, 0.1)
    with pytest.raises(ValueError, match="ascending"):
        crc_lambda(good, grid[::-1], 0.1)
    with pytest.raises(ValueError, match="lie in"):
        crc_lambda(good * 3, grid, 0.1)
    with pytest.raises(ValueError):
        crc_lambda(good, grid, 1.5)
    assert crc_lambda(good, grid, 0.01) == 1.0  # unattainable: most conservative value


def test_expected_fnr_is_controlled_and_not_wasteful() -> None:
    alpha = 0.1
    rates = []
    for seed in range(60):
        p, t = _multilabel(400, 8, seed)
        ctrl = MultilabelFNRControl(101).calibrate(p, t)
        pt, tt = _multilabel(3000, 8, 1000 + seed)
        rates.append(false_negative_rate(ctrl.predict_set(pt, alpha), tt).mean())
    mean_fnr = float(np.mean(rates))
    assert mean_fnr <= alpha + 0.005
    assert mean_fnr >= alpha - 0.03  # tight: guarantee is at most 1/(n+1) loose


def test_multilabel_requires_calibration() -> None:
    with pytest.raises(RuntimeError):
        MultilabelFNRControl().threshold(0.1)
    with pytest.raises(ValueError):
        MultilabelFNRControl(1)
    with pytest.raises(ValueError):
        MultilabelFNRControl().calibrate(np.zeros((2, 3)), np.zeros((2, 4)))
