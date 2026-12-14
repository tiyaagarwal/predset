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
