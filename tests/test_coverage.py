import math

import numpy as np
import pytest

from predset.coverage import (
    beta_cdf,
    calibration_size_for,
    coverage_beta_params,
    coverage_cdf,
    coverage_quantile,
    coverage_std,
    expected_coverage,
)


def test_beta_cdf_known_values() -> None:
    assert beta_cdf(0.5, 1.0, 1.0) == pytest.approx(0.5)
    assert beta_cdf(0.3, 2.0, 1.0) == pytest.approx(0.09)  # x^2
    assert beta_cdf(0.5, 2.0, 2.0) == pytest.approx(0.5)  # symmetric
    assert beta_cdf(0.25, 1.0, 3.0) == pytest.approx(1 - 0.75**3)
    assert beta_cdf(0.0, 3.0, 4.0) == 0.0 and beta_cdf(1.0, 3.0, 4.0) == 1.0
    with pytest.raises(ValueError):
        beta_cdf(0.5, 0.0, 1.0)


def test_beta_cdf_matches_binomial_identity() -> None:
    # I_x(k, n-k+1) = P(Binomial(n, x) >= k)
    n, k, x = 40, 33, 0.8
    tail = sum(math.comb(n, j) * x**j * (1 - x) ** (n - j) for j in range(k, n + 1))
    assert beta_cdf(x, k, n - k + 1) == pytest.approx(tail, rel=1e-10)


def test_params_and_moments() -> None:
    assert coverage_beta_params(19, 0.05) == (19, 1)  # k = ceil(20 * 0.95) = 19
    assert expected_coverage(19, 0.05) == pytest.approx(0.95)
    assert expected_coverage(99, 0.1) == pytest.approx(0.9)
    assert 0.9 <= expected_coverage(100, 0.1) < 0.9 + 1 / 101
    assert coverage_std(1000, 0.1) < coverage_std(100, 0.1)
    with pytest.raises(ValueError, match="too small"):
        coverage_beta_params(5, 0.05)


def test_distribution_matches_simulated_conditional_coverage() -> None:
    """Draw calibration sets of uniform scores; conditional coverage is the threshold itself."""
    n, alpha = 50, 0.1
    rng = np.random.default_rng(0)
    cal = np.sort(rng.random((40_000, n)), axis=1)
    k = coverage_beta_params(n, alpha)[0]
    cov = cal[:, k - 1]  # P(U <= q) = q for uniform scores
    assert cov.mean() == pytest.approx(expected_coverage(n, alpha), abs=2e-3)
    assert cov.std() == pytest.approx(coverage_std(n, alpha), rel=0.03)
    for x in (0.8, 0.85, 0.9, 0.95):
        assert np.mean(cov <= x) == pytest.approx(coverage_cdf(x, n, alpha), abs=0.01)


def test_quantile_inverts_cdf() -> None:
    for p in (0.01, 0.1, 0.5, 0.9):
        x = coverage_quantile(p, 200, 0.1)
        assert coverage_cdf(x, 200, 0.1) == pytest.approx(p, abs=1e-9)
    with pytest.raises(ValueError):
        coverage_quantile(1.0, 10, 0.1)


def test_calibration_size_is_minimal_and_sufficient() -> None:
    alpha, eps, delta = 0.1, 0.02, 0.1
    n = calibration_size_for(alpha, eps, delta)
    target = 1 - alpha - eps
    assert 1 - coverage_cdf(target, n, alpha) >= 1 - delta
    assert 1 - coverage_cdf(target, n - 1, alpha) < 1 - delta
    assert 150 < n < 1000


def test_calibration_size_validation_and_limit() -> None:
    with pytest.raises(ValueError):
        calibration_size_for(0.1, 0.95, 0.1)
    with pytest.raises(ValueError, match="n_max"):
        calibration_size_for(0.1, 0.0001, 0.001, n_max=100)
