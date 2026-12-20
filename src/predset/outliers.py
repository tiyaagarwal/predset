"""Conformal p-values and outlier detection with finite-sample false-positive control.

For calibration scores ``s_1..s_n`` of inliers (larger = more anomalous) and a test score
``s``, the conformal p-value is ``(1 + #{i : s_i >= s}) / (n + 1)``. If the test point is
exchangeable with the calibration inliers, ``P(p <= t) <= t`` for every ``t``, so flagging
``p <= alpha`` has false-positive rate at most ``alpha`` whatever the score function.
:class:`ConformalOutlierDetector` also exposes Benjamini-Hochberg selection over a batch,
which controls the false discovery rate when the test points are independent of the
calibration set (Bates et al., 2023).
"""

from __future__ import annotations

import numpy as np
import numpy.typing as npt

from predset.quantile import _check_alpha

FloatArray = npt.NDArray[np.float64]
BoolArray = npt.NDArray[np.bool_]


def conformal_pvalues(calibration_scores: npt.ArrayLike, test_scores: npt.ArrayLike) -> FloatArray:
    """Conformal p-value of each test score against inlier calibration scores."""
    cal = np.sort(np.asarray(calibration_scores, dtype=np.float64).ravel())
    test = np.asarray(test_scores, dtype=np.float64).ravel()
    if cal.size == 0:
        raise ValueError("need at least one calibration score")
    if not (np.all(np.isfinite(cal)) and np.all(np.isfinite(test))):
        raise ValueError("scores must be finite")
    n_ge = cal.size - np.searchsorted(cal, test, side="left")
    return np.asarray((1.0 + n_ge) / (cal.size + 1.0), dtype=np.float64)


def benjamini_hochberg(pvalues: npt.ArrayLike, alpha: float) -> BoolArray:
    """Boolean mask of discoveries from the Benjamini-Hochberg step-up procedure."""
    _check_alpha(alpha)
    p = np.asarray(pvalues, dtype=np.float64).ravel()
    m = p.size
    if m == 0:
        return np.zeros(0, dtype=np.bool_)
    order = np.argsort(p, kind="stable")
    passed = p[order] <= alpha * np.arange(1, m + 1) / m
    keep = np.zeros(m, dtype=np.bool_)
    if passed.any():
        k = int(np.flatnonzero(passed)[-1])
        keep[order[: k + 1]] = True
    return keep


class ConformalOutlierDetector:
    """Calibrate an anomaly score on inliers; flag test points with a guaranteed error rate."""

    def __init__(self, calibration_scores: npt.ArrayLike) -> None:
        self._cal = np.asarray(calibration_scores, dtype=np.float64).ravel()
        conformal_pvalues(self._cal, [0.0])  # validates

    def pvalues(self, scores: npt.ArrayLike) -> FloatArray:
        return conformal_pvalues(self._cal, scores)

    def flag(self, scores: npt.ArrayLike, alpha: float = 0.05) -> BoolArray:
        """Per-point test ``p <= alpha``: false-positive probability at most ``alpha``."""
        _check_alpha(alpha)
        return self.pvalues(scores) <= alpha

    def flag_fdr(self, scores: npt.ArrayLike, alpha: float = 0.05) -> BoolArray:
        """Benjamini-Hochberg over the batch: controls the false discovery rate."""
        return benjamini_hochberg(self.pvalues(scores), alpha)
