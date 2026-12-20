"""Conformal selection with false-discovery-rate control (Jin & Candes, 2023).

Goal: from a batch of test units, pick those whose unseen outcome exceeds a threshold ``c``
(promising drug candidates, creditworthy applicants, ...) while keeping the expected
fraction of picks with ``y <= c`` below ``alpha``. For calibration pairs ``(x_i, y_i)`` and a
model ``mu``, the clipped scores

    V_i = M * 1[y_i > c] + c * 1[y_i <= c] - mu(x_i),        Vhat_j = c - mu(x_j)

give conformal p-values ``p_j = (1 + #{i : V_i < Vhat_j}) / (n + 1)`` that are super-uniform
for null test units (``y_j <= c``) and positively dependent, so Benjamini-Hochberg on them
controls the FDR at ``alpha``.
"""

from __future__ import annotations

import numpy as np
import numpy.typing as npt

from predset.outliers import benjamini_hochberg
from predset.quantile import _check_alpha

FloatArray = npt.NDArray[np.float64]
BoolArray = npt.NDArray[np.bool_]


def selection_pvalues(
    y_cal: npt.ArrayLike,
    mu_cal: npt.ArrayLike,
    mu_test: npt.ArrayLike,
    threshold: float,
) -> FloatArray:
    """Conformal p-values for the null ``y_j <= threshold`` of each test unit."""
    y = np.asarray(y_cal, dtype=np.float64).ravel()
    mc = np.asarray(mu_cal, dtype=np.float64).ravel()
    mt = np.asarray(mu_test, dtype=np.float64).ravel()
    if y.shape != mc.shape:
        raise ValueError(f"y_cal and mu_cal differ in shape: {y.shape} vs {mc.shape}")
    if y.size == 0:
        raise ValueError("need at least one calibration point")
    if not (np.isfinite(y).all() and np.isfinite(mc).all() and np.isfinite(mt).all()):
        raise ValueError("inputs must be finite")
    # Any value above every possible clipped score works as the large constant M.
    big = float(max(np.max(np.abs(mc)), np.max(np.abs(mt)), abs(threshold)) * 2 + 1.0) * 2
    v_cal = np.where(y > threshold, big, threshold) - mc
    v_test = threshold - mt
    v_sorted = np.sort(v_cal)
    n_less = np.searchsorted(v_sorted, v_test, side="left")
    return np.asarray((1.0 + n_less) / (y.size + 1.0), dtype=np.float64)


def conformal_select(
    y_cal: npt.ArrayLike,
    mu_cal: npt.ArrayLike,
    mu_test: npt.ArrayLike,
    threshold: float,
    alpha: float = 0.1,
) -> BoolArray:
    """Boolean mask of test units selected as ``y > threshold`` at FDR level ``alpha``."""
    _check_alpha(alpha)
    return benjamini_hochberg(selection_pvalues(y_cal, mu_cal, mu_test, threshold), alpha)
