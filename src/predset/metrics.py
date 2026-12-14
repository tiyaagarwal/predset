"""Evaluation metrics for prediction intervals."""

from __future__ import annotations

import numpy as np
import numpy.typing as npt


def _interval_arrays(
    y: npt.ArrayLike, lower: npt.ArrayLike, upper: npt.ArrayLike
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64], npt.NDArray[np.float64]]:
    ya = np.asarray(y, dtype=np.float64).ravel()
    lo = np.asarray(lower, dtype=np.float64).ravel()
    hi = np.asarray(upper, dtype=np.float64).ravel()
    if not ya.shape == lo.shape == hi.shape:
        raise ValueError(f"shape mismatch: y {ya.shape}, lower {lo.shape}, upper {hi.shape}")
    if ya.size == 0:
        raise ValueError("empty input")
    return ya, lo, hi


def interval_coverage(y: npt.ArrayLike, lower: npt.ArrayLike, upper: npt.ArrayLike) -> float:
    """Fraction of targets inside their closed interval ``[lower, upper]``."""
    ya, lo, hi = _interval_arrays(y, lower, upper)
    return float(np.mean((lo <= ya) & (ya <= hi)))


def mean_width(lower: npt.ArrayLike, upper: npt.ArrayLike) -> float:
    """Average interval width (``inf`` if any interval is unbounded)."""
    lo = np.asarray(lower, dtype=np.float64).ravel()
    hi = np.asarray(upper, dtype=np.float64).ravel()
    _interval_arrays(lo, lo, hi)
    return float(np.mean(hi - lo))


def interval_score(
    y: npt.ArrayLike, lower: npt.ArrayLike, upper: npt.ArrayLike, alpha: float
) -> float:
    """Mean Winkler / interval score (Gneiting & Raftery, 2007). Lower is better.

    Width plus ``2 / alpha`` times the distance by which the target falls outside. It is
    a proper scoring rule for the central ``1 - alpha`` interval, so it rewards being
    both narrow and calibrated.
    """
    if not 0.0 < alpha < 1.0:
        raise ValueError(f"alpha must be in (0, 1), got {alpha!r}")
    ya, lo, hi = _interval_arrays(y, lower, upper)
    penalty = (2.0 / alpha) * (np.maximum(lo - ya, 0.0) + np.maximum(ya - hi, 0.0))
    return float(np.mean(hi - lo + penalty))
