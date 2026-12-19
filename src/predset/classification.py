"""Split conformal classification: prediction *sets* with marginal coverage ``>= 1 - alpha``."""

from __future__ import annotations

from typing import Self

import numpy as np
import numpy.typing as npt

from predset.classification_scores import LAC, ClassificationScore
from predset.classifiers import Classifier, as_labels, check_proba
from predset.models import as_2d
from predset.quantile import conformal_quantile

FloatArray = npt.NDArray[np.float64]
IntArray = npt.NDArray[np.intp]
BoolArray = npt.NDArray[np.bool_]


class SplitConformalClassifier:
    """Wrap a :class:`~predset.classifiers.Classifier` with conformal prediction sets.

    Randomised scores draw their noise from a generator seeded with ``seed`` so results are
    reproducible. ``predict_set`` returns a boolean ``(n, K)`` membership mask.
    """

    def __init__(
        self, model: Classifier, score: ClassificationScore | None = None, *, seed: int = 0
    ) -> None:
        self.model = model
        self.score: ClassificationScore = score if score is not None else LAC()
        self._rng = np.random.default_rng(seed)
        self.calibration_scores_: FloatArray | None = None

    def fit(self, X: npt.ArrayLike, y: npt.ArrayLike) -> Self:
        Xa = as_2d(X)
        self.model.fit(Xa, as_labels(y, Xa.shape[0]))
        return self

    def _noise(self, n: int) -> FloatArray:
        out: FloatArray = self._rng.random(n)
        return out

    def calibrate(self, X: npt.ArrayLike, y: npt.ArrayLike) -> Self:
        Xa = as_2d(X)
        labels = as_labels(y, Xa.shape[0])
        if labels.size == 0:
            raise ValueError("calibration set is empty")
        proba = check_proba(self.model.predict_proba(Xa))
        if int(np.max(labels)) >= proba.shape[1]:
            raise ValueError("calibration labels exceed the model's number of classes")
        matrix = self.score.matrix(proba, self._noise(labels.size))
        self.calibration_scores_ = matrix[np.arange(labels.size), labels]
        return self

    @property
    def n_calibration(self) -> int:
        return 0 if self.calibration_scores_ is None else int(self.calibration_scores_.size)

    def threshold(self, alpha: float) -> float:
        if self.calibration_scores_ is None:
            raise RuntimeError("call calibrate() before predicting sets")
        return conformal_quantile(self.calibration_scores_, alpha)

    def predict_proba(self, X: npt.ArrayLike) -> FloatArray:
        return check_proba(self.model.predict_proba(as_2d(X)))

    def predict_set(self, X: npt.ArrayLike, alpha: float = 0.1) -> BoolArray:
        """Boolean ``(n, K)`` mask of the labels in each ``1 - alpha`` prediction set."""
        q = self.threshold(alpha)
        proba = self.predict_proba(X)
        matrix = self.score.matrix(proba, self._noise(proba.shape[0]))
        out: BoolArray = matrix <= q
        return out
