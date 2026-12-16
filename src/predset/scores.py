"""Nonconformity scores for regression.

A score maps (target, prediction) to a real number where larger means "less conforming".
Each score also knows how to invert itself: given a prediction and a threshold ``q``,
return the interval ``{y : score(y, pred) <= q}``.
"""

from __future__ import annotations

from typing import Protocol

import numpy as np
import numpy.typing as npt

FloatArray = npt.NDArray[np.float64]


class RegressionScore(Protocol):
    def score(self, y: FloatArray, pred: FloatArray) -> FloatArray: ...

    def interval(self, pred: FloatArray, q: float) -> tuple[FloatArray, FloatArray]: ...


class AbsoluteResidual:
    """``|y - f(x)|``: symmetric, constant-width intervals ``f(x) +/- q``."""

    def score(self, y: FloatArray, pred: FloatArray) -> FloatArray:
        out: FloatArray = np.abs(y - pred)
        return out

    def interval(self, pred: FloatArray, q: float) -> tuple[FloatArray, FloatArray]:
        return pred - q, pred + q


class NormalizedResidual:
    """``|y - mu| / sigma`` for a model predicting ``(mu, sigma)`` columns.

    Intervals are ``mu +/- q * sigma``, so their width follows the difficulty estimate.
    """

    def score(self, y: FloatArray, pred: FloatArray) -> FloatArray:
        out: FloatArray = np.abs(y - pred[:, 0]) / pred[:, 1]
        return out

    def interval(self, pred: FloatArray, q: float) -> tuple[FloatArray, FloatArray]:
        half = q * pred[:, 1]
        return pred[:, 0] - half, pred[:, 0] + half


class CQRScore:
    """Conformalized quantile regression score ``max(lo - y, y - hi)`` (Romano et al., 2019).

    The model predicts ``(lo, hi)`` columns. The score is negative when ``y`` is inside the
    estimated band, so a negative threshold shrinks the band; intervals are
    ``[lo - q, hi + q]``.
    """

    def score(self, y: FloatArray, pred: FloatArray) -> FloatArray:
        out: FloatArray = np.maximum(pred[:, 0] - y, y - pred[:, 1])
        return out

    def interval(self, pred: FloatArray, q: float) -> tuple[FloatArray, FloatArray]:
        return pred[:, 0] - q, pred[:, 1] + q
