"""Exact finite-sample coverage theory for split conformal prediction.

For continuous, exchangeable scores the *conditional* coverage given the calibration set,
``C = P(score_test <= q | calibration)``, is distributed exactly as the ``k``-th order
statistic of ``n`` uniforms with ``k = ceil((n + 1)(1 - alpha))``, i.e. ``Beta(k, n + 1 - k)``
(Vovk 2012; Angelopoulos & Bates 2021). This module evaluates that law with a pure-NumPy
regularised incomplete beta function, so the library can state *how many calibration points
it needs* rather than only quoting the marginal bound.
"""

from __future__ import annotations

import math

from predset.quantile import conformal_rank


def coverage_beta_params(n: int, alpha: float) -> tuple[int, int]:
    """``(a, b)`` of the ``Beta(a, b)`` law of conditional coverage for ``n`` calibration points."""
    k = conformal_rank(n, alpha)
    if k > n:
        raise ValueError(f"n={n} is too small for alpha={alpha}: threshold is +inf")
    return k, n + 1 - k


def expected_coverage(n: int, alpha: float) -> float:
    """Marginal coverage ``k / (n + 1)``, in ``[1 - alpha, 1 - alpha + 1/(n + 1))``."""
    a, b = coverage_beta_params(n, alpha)
    return a / (a + b)


def coverage_std(n: int, alpha: float) -> float:
    """Standard deviation of the conditional coverage across calibration draws."""
    a, b = coverage_beta_params(n, alpha)
    return math.sqrt(a * b / ((a + b) ** 2 * (a + b + 1)))


def _betacf(a: float, b: float, x: float) -> float:
    """Continued fraction for the incomplete beta function (modified Lentz)."""
    tiny = 1e-300
    qab, qap, qam = a + b, a + 1.0, a - 1.0
    c, d = 1.0, 1.0 - qab * x / qap
    d = 1.0 / (d if abs(d) > tiny else tiny)
    h = d
    for m in range(1, 1000):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        d = 1.0 / (d if abs(d) > tiny else tiny)
        c = 1.0 + aa / c
        c = c if abs(c) > tiny else tiny
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        d = 1.0 / (d if abs(d) > tiny else tiny)
        c = 1.0 + aa / c
        c = c if abs(c) > tiny else tiny
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < 1e-15:
            break
    return h


def beta_cdf(x: float, a: float, b: float) -> float:
    """Regularised incomplete beta function ``I_x(a, b)``."""
    if a <= 0 or b <= 0:
        raise ValueError("a and b must be positive")
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    log_front = (
        math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b) + a * math.log(x) + b * math.log1p(-x)
    )
    front = math.exp(log_front)
    if x < (a + 1.0) / (a + b + 2.0):
        return front * _betacf(a, b, x) / a
    return 1.0 - front * _betacf(b, a, 1.0 - x) / b


def coverage_cdf(x: float, n: int, alpha: float) -> float:
    """``P(conditional coverage <= x)`` for split conformal with ``n`` calibration points."""
    a, b = coverage_beta_params(n, alpha)
    return beta_cdf(x, a, b)


def coverage_quantile(p: float, n: int, alpha: float) -> float:
    """The ``p``-quantile of the conditional coverage law (bisection on the CDF)."""
    if not 0.0 < p < 1.0:
        raise ValueError(f"p must be in (0, 1), got {p!r}")
    lo, hi = 0.0, 1.0
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if coverage_cdf(mid, n, alpha) < p:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def calibration_size_for(alpha: float, epsilon: float, delta: float, *, n_max: int = 10**7) -> int:
    """Smallest ``n`` with ``P(conditional coverage >= 1 - alpha - epsilon) >= 1 - delta``.

    Answers "how many calibration points do I need so that, with probability ``1 - delta``
    over the calibration draw, my realised coverage is within ``epsilon`` of the target?".
    The probability is nondecreasing in ``n`` along the search used here (doubling then
    bisection) for the settings of practical interest.
    """
    if not (0.0 < alpha < 1.0 and 0.0 < delta < 1.0 and 0.0 < epsilon < 1.0 - alpha):
        raise ValueError("need 0 < alpha, delta < 1 and 0 < epsilon < 1 - alpha")
    target = 1.0 - alpha - epsilon

    def ok(n: int) -> bool:
        if conformal_rank(n, alpha) > n:
            return False
        return 1.0 - coverage_cdf(target, n, alpha) >= 1.0 - delta

    hi = max(2, math.ceil(1.0 / alpha))
    while not ok(hi):
        hi *= 2
        if hi > n_max:
            raise ValueError("no calibration size below n_max achieves the requested accuracy")
    lo = hi // 2
    while lo + 1 < hi:
        mid = (lo + hi) // 2
        if ok(mid):
            hi = mid
        else:
            lo = mid
    return hi
