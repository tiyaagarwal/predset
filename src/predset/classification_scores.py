"""Nonconformity scores for classification.

Each score maps predicted probabilities ``(n, K)`` and uniform noise ``u`` in ``[0, 1)`` to
a score matrix ``S[i, k]`` for "label ``k`` is the truth of example ``i``". The calibration
score of an example is ``S[i, y_i]`` and the prediction set at threshold ``q`` is
``{k : S[i, k] <= q}``.
"""

from __future__ import annotations

from typing import Protocol

import numpy as np
import numpy.typing as npt

FloatArray = npt.NDArray[np.float64]


class ClassificationScore(Protocol):
    def matrix(self, proba: FloatArray, u: FloatArray) -> FloatArray: ...


class LAC:
    """Least ambiguous set-valued classifier score ``1 - p_k`` (Sadinle et al., 2019).

    Thresholding it yields ``{k : p_k >= 1 - q}``, the smallest sets on average when the
    probabilities are calibrated. It ignores ``u``.
    """

    def matrix(self, proba: FloatArray, u: FloatArray) -> FloatArray:
        out: FloatArray = 1.0 - proba
        return out


class RAPS:
    """Regularised adaptive prediction sets (Angelopoulos et al., 2021).

    ``S[i, k] = (mass of classes ranked above k) + u * p_k + lam * max(0, rank_k - k_reg)``
    with 1-based ranks. ``lam = 0`` gives plain APS (Romano et al., 2020). With
    ``randomized=False`` the noise is fixed to 1, which is still valid but scores every label
    higher (it counts the label's own mass in full), so the sets tend to be larger.
    """

    def __init__(self, lam: float = 0.0, k_reg: int = 1, *, randomized: bool = True) -> None:
        if lam < 0 or k_reg < 0:
            raise ValueError("lam and k_reg must be non-negative")
        self.lam = lam
        self.k_reg = k_reg
        self.randomized = randomized

    def matrix(self, proba: FloatArray, u: FloatArray) -> FloatArray:
        order = np.argsort(-proba, axis=1, kind="stable")
        sorted_p = np.take_along_axis(proba, order, axis=1)
        before = np.cumsum(sorted_p, axis=1) - sorted_p
        noise = u[:, None] if self.randomized else 1.0
        sorted_scores = before + noise * sorted_p
        if self.lam > 0:
            ranks = np.arange(1, proba.shape[1] + 1)
            sorted_scores = sorted_scores + self.lam * np.maximum(0, ranks - self.k_reg)
        out = np.empty_like(sorted_scores)
        np.put_along_axis(out, order, sorted_scores, axis=1)
        return out


def APS(*, randomized: bool = True) -> RAPS:
    """Adaptive prediction sets: :class:`RAPS` without the size penalty."""
    return RAPS(0.0, 0, randomized=randomized)
