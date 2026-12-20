"""Probability-calibration metrics for binary predictions."""

from __future__ import annotations

import numpy as np
import numpy.typing as npt

FloatArray = npt.NDArray[np.float64]


def _prepare(prob: npt.ArrayLike, labels: npt.ArrayLike) -> tuple[FloatArray, FloatArray]:
    p = np.asarray(prob, dtype=np.float64).ravel()
    y = np.asarray(labels, dtype=np.float64).ravel()
    if p.shape != y.shape:
        raise ValueError(f"prob and labels differ in shape: {p.shape} vs {y.shape}")
    if p.size == 0:
        raise ValueError("need at least one prediction")
    if p.min() < 0 or p.max() > 1 or not np.isfinite(p).all():
        raise ValueError("probabilities must lie in [0, 1]")
    if not np.isin(y, (0.0, 1.0)).all():
        raise ValueError("labels must be 0 or 1")
    return p, y


def brier_score(prob: npt.ArrayLike, labels: npt.ArrayLike) -> float:
    """Mean squared error between predicted probability and the 0/1 outcome."""
    p, y = _prepare(prob, labels)
    return float(np.mean((p - y) ** 2))


def log_loss(prob: npt.ArrayLike, labels: npt.ArrayLike, eps: float = 1e-12) -> float:
    """Mean negative log-likelihood, probabilities clipped to ``[eps, 1 - eps]``."""
    p, y = _prepare(prob, labels)
    p = np.clip(p, eps, 1.0 - eps)
    return float(-np.mean(y * np.log(p) + (1.0 - y) * np.log(1.0 - p)))


def reliability_table(
    prob: npt.ArrayLike, labels: npt.ArrayLike, n_bins: int = 10
) -> list[tuple[float, float, int]]:
    """Per equal-width bin: ``(mean predicted, observed frequency, count)``; empty bins omitted."""
    if n_bins < 1:
        raise ValueError("n_bins must be positive")
    p, y = _prepare(prob, labels)
    bins = np.minimum((p * n_bins).astype(np.intp), n_bins - 1)
    out = []
    for b in range(n_bins):
        mask = bins == b
        if mask.any():
            out.append((float(p[mask].mean()), float(y[mask].mean()), int(mask.sum())))
    return out


def expected_calibration_error(
    prob: npt.ArrayLike, labels: npt.ArrayLike, n_bins: int = 10
) -> float:
    """Count-weighted mean gap between predicted probability and observed frequency."""
    table = reliability_table(prob, labels, n_bins)
    total = sum(c for _, _, c in table)
    return float(sum(c * abs(pm - fr) for pm, fr, c in table) / total)
