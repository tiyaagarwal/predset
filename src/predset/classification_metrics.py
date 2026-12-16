"""Metrics for prediction sets, given boolean membership masks of shape ``(n, K)``."""

from __future__ import annotations

import numpy as np
import numpy.typing as npt

BoolArray = npt.NDArray[np.bool_]


def _check(sets: npt.ArrayLike) -> BoolArray:
    arr = np.asarray(sets, dtype=bool)
    if arr.ndim != 2:
        raise ValueError(f"sets must be a 2-D membership mask, got shape {arr.shape}")
    return arr


def set_coverage(sets: npt.ArrayLike, y: npt.ArrayLike) -> float:
    """Fraction of examples whose true label is in its set."""
    mask = _check(sets)
    labels = np.asarray(y, dtype=np.intp)
    if labels.shape != (mask.shape[0],):
        raise ValueError("y must have one label per row of sets")
    return float(mask[np.arange(mask.shape[0]), labels].mean())


def mean_set_size(sets: npt.ArrayLike) -> float:
    return float(_check(sets).sum(axis=1).mean())


def singleton_rate(sets: npt.ArrayLike) -> float:
    return float((_check(sets).sum(axis=1) == 1).mean())


def empty_rate(sets: npt.ArrayLike) -> float:
    return float((_check(sets).sum(axis=1) == 0).mean())
