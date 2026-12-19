"""Finite-sample conformal quantiles.

Given calibration scores ``s_1..s_n`` that are exchangeable with the test score
``s_{n+1}``, the set ``{s : s <= q}`` with

    q = the ceil((n + 1)(1 - alpha))-th smallest calibration score

contains ``s_{n+1}`` with probability at least ``1 - alpha``. If that rank exceeds ``n``
the calibration set is too small for the requested level and ``q = +inf``.
"""

from __future__ import annotations

import math

import numpy as np
import numpy.typing as npt

FloatArray = npt.NDArray[np.float64]


def _check_alpha(alpha: float) -> None:
    if not 0.0 < alpha < 1.0:
        raise ValueError(f"alpha must be in (0, 1), got {alpha!r}")


def conformal_rank(n: int, alpha: float) -> int:
    """1-based rank of the calibration score used as the conformal threshold.

    Returns ``n + 1`` when the calibration set is too small, signalling ``+inf``.
    """
    _check_alpha(alpha)
    if n < 0:
        raise ValueError(f"n must be non-negative, got {n}")
    # Guard against float error, e.g. (19 + 1) * 0.95 = 19.000000000000004.
    rank = math.ceil(round((n + 1) * (1.0 - alpha), 9))
    return min(rank, n + 1)


def conformal_quantile(scores: npt.ArrayLike, alpha: float) -> float:
    """The split-conformal threshold for miscoverage level ``alpha``."""
    s = np.asarray(scores, dtype=np.float64).ravel()
    if np.isnan(s).any():
        raise ValueError("scores contain NaN")
    rank = conformal_rank(s.size, alpha)
    if rank > s.size:
        return math.inf
    return float(np.partition(s, rank - 1)[rank - 1])


def weighted_conformal_quantile(
    scores: npt.ArrayLike,
    weights: npt.ArrayLike,
    test_weight: float,
    alpha: float,
) -> float:
    """Weighted conformal threshold (Tibshirani et al., 2019).

    The test point's score is replaced by a point mass at ``+inf`` carrying
    ``test_weight``. The threshold is the ``1 - alpha`` quantile of the resulting
    normalised weighted distribution. With all weights equal this reduces exactly to
    :func:`conformal_quantile`.
    """
    _check_alpha(alpha)
    s = np.asarray(scores, dtype=np.float64).ravel()
    w = np.asarray(weights, dtype=np.float64).ravel()
    if s.shape != w.shape:
        raise ValueError(f"scores and weights differ in shape: {s.shape} vs {w.shape}")
    if np.isnan(s).any():
        raise ValueError("scores contain NaN")
    if (w < 0).any() or not np.isfinite(w).all() or test_weight < 0:
        raise ValueError("weights must be finite and non-negative")
    total = float(w.sum()) + test_weight
    if total <= 0:
        raise ValueError("weights sum to zero")
    order = np.argsort(s, kind="stable")
    cum = np.cumsum(w[order]) / total
    # First sorted index whose cumulative mass reaches 1 - alpha (with float tolerance).
    idx = int(np.searchsorted(cum, 1.0 - alpha - 1e-12, side="left"))
    if idx >= s.size:
        return math.inf
    return float(s[order][idx])


def weighted_conformal_quantiles(
    scores: npt.ArrayLike,
    weights: npt.ArrayLike,
    test_weights: npt.ArrayLike,
    alpha: float,
) -> FloatArray:
    """Vectorised :func:`weighted_conformal_quantile` for many test weights.

    Sorts the calibration scores once, so ``m`` thresholds cost ``O(n log n + m log n)``
    instead of ``O(m n log n)``.
    """
    _check_alpha(alpha)
    s = np.asarray(scores, dtype=np.float64).ravel()
    w = np.asarray(weights, dtype=np.float64).ravel()
    tw = np.asarray(test_weights, dtype=np.float64).ravel()
    if s.shape != w.shape:
        raise ValueError(f"scores and weights differ in shape: {s.shape} vs {w.shape}")
    if np.isnan(s).any():
        raise ValueError("scores contain NaN")
    if (w < 0).any() or not np.isfinite(w).all() or (tw < 0).any() or not np.isfinite(tw).all():
        raise ValueError("weights must be finite and non-negative")
    total = float(w.sum()) + tw
    if (total <= 0).any():
        raise ValueError("weights sum to zero")
    order = np.argsort(s, kind="stable")
    sorted_scores = s[order]
    cum = np.cumsum(w[order])
    idx = np.searchsorted(cum, (1.0 - alpha - 1e-12) * total, side="left")
    out = np.full(tw.shape, np.inf)
    ok = idx < s.size
    out[ok] = sorted_scores[idx[ok]]
    return out
