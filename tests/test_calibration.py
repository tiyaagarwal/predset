import numpy as np
import pytest

from predset.calibration import (
    brier_score,
    expected_calibration_error,
    log_loss,
    reliability_table,
)


def test_known_values() -> None:
    assert brier_score([1.0, 0.0], [1, 0]) == 0.0
    assert brier_score([0.5, 0.5], [1, 0]) == 0.25
    assert log_loss([0.5, 0.5], [1, 0]) == pytest.approx(np.log(2))
    assert np.isfinite(log_loss([0.0, 1.0], [1, 0]))  # clipping, not -inf


def test_perfectly_calibrated_has_small_ece() -> None:
    rng = np.random.default_rng(0)
    p = rng.uniform(size=50_000)
    y = (rng.uniform(size=p.size) < p).astype(float)
    assert expected_calibration_error(p, y) < 0.01


def test_overconfidence_is_detected() -> None:
    rng = np.random.default_rng(1)
    p_true = rng.uniform(0.3, 0.7, size=20_000)
    y = (rng.uniform(size=p_true.size) < p_true).astype(float)
    sharpened = np.where(p_true > 0.5, 0.95, 0.05)
    assert expected_calibration_error(sharpened, y) > 0.25


def test_reliability_table_counts_sum_to_n() -> None:
    p = np.linspace(0, 1, 101)
    table = reliability_table(p, (p > 0.5).astype(float), n_bins=7)
    assert sum(c for _, _, c in table) == 101
    assert all(0 <= pm <= 1 and 0 <= fr <= 1 for pm, fr, _ in table)


def test_validation() -> None:
    with pytest.raises(ValueError):
        brier_score([1.2], [1])
    with pytest.raises(ValueError):
        brier_score([0.5], [2])
    with pytest.raises(ValueError):
        reliability_table([0.5], [1], n_bins=0)
    with pytest.raises(ValueError):
        log_loss([0.5, 0.5], [1])
