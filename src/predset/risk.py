"""Conformal risk control (Angelopoulos et al., 2022).

Generalises conformal coverage from the 0/1 miscoverage loss to any loss ``L(lambda)`` that is
bounded by ``B`` and non-increasing in the set-size parameter ``lambda`` (larger ``lambda`` =
bigger sets = smaller loss). Choosing

    lambda_hat = inf{ lambda : n/(n+1) * Rhat_n(lambda) + B/(n+1) <= alpha }

guarantees ``E[L_{n+1}(lambda_hat)] <= alpha`` under exchangeability. The canonical use is
multilabel false-negative-rate control; coverage is the special case ``L = 1[y not in C]``.
"""

from __future__ import annotations

import numpy as np
import numpy.typing as npt

FloatArray = npt.NDArray[np.float64]
BoolArray = npt.NDArray[np.bool_]


def crc_lambda(
    losses: npt.ArrayLike, lambdas: npt.ArrayLike, alpha: float, *, bound: float = 1.0
) -> float:
    """Smallest grid value of ``lambda`` whose inflated empirical risk is at most ``alpha``.

    ``losses`` has shape ``(n, G)``: loss of calibration example ``i`` at grid point ``g``.
    ``lambdas`` is the ascending grid. Returns the largest grid value (the safest, most
    conservative choice) if no grid point meets the target.
    """
    L = np.asarray(losses, dtype=np.float64)
    grid = np.asarray(lambdas, dtype=np.float64).ravel()
    if L.ndim != 2 or L.shape[1] != grid.size or L.shape[0] == 0:
        raise ValueError(f"losses must be (n, {grid.size}), got {L.shape}")
    if np.any(np.diff(grid) <= 0):
        raise ValueError("lambdas must be strictly ascending")
    if not 0.0 < alpha < 1.0 or bound <= 0:
        raise ValueError("alpha must be in (0, 1) and bound positive")
    if float(np.min(L)) < 0 or float(np.max(L)) > bound + 1e-12:
        raise ValueError(f"losses must lie in [0, {bound}]")
    if np.any(np.diff(L, axis=1) > 1e-12):
        raise ValueError("losses must be non-increasing in lambda")
    n = L.shape[0]
    risk = n / (n + 1) * L.mean(axis=0) + bound / (n + 1)
    ok = np.flatnonzero(risk <= alpha)
    return float(grid[ok[0]]) if ok.size else float(grid[-1])


def false_negative_rate(sets: npt.ArrayLike, truth: npt.ArrayLike) -> FloatArray:
    """Per-example fraction of true labels missing from the predicted set.

    Examples with no true labels have loss 0.
    """
    s = np.asarray(sets, dtype=bool)
    t = np.asarray(truth, dtype=bool)
    if s.shape != t.shape or s.ndim != 2:
        raise ValueError(f"sets and truth must be matching 2-D arrays, got {s.shape}, {t.shape}")
    n_true = t.sum(axis=1)
    missed = (t & ~s).sum(axis=1)
    out: FloatArray = np.where(n_true > 0, missed / np.maximum(n_true, 1), 0.0)
    return out


class MultilabelFNRControl:
    """Pick a probability cut-off so the expected false-negative rate is at most ``alpha``.

    Predicted label set at parameter ``lambda``: ``{k : p_k >= 1 - lambda}``. Larger lambda
    admits more labels, so the FNR is non-increasing in lambda as risk control requires.
    """

    def __init__(self, n_grid: int = 201) -> None:
        if n_grid < 2:
            raise ValueError("n_grid must be at least 2")
        self.grid = np.linspace(0.0, 1.0, n_grid)
        self.calibration_losses_: FloatArray | None = None

    def calibrate(self, proba: npt.ArrayLike, truth: npt.ArrayLike) -> MultilabelFNRControl:
        p = np.asarray(proba, dtype=np.float64)
        t = np.asarray(truth, dtype=bool)
        if p.shape != t.shape or p.ndim != 2:
            raise ValueError("proba and truth must be matching 2-D arrays")
        self.calibration_losses_ = np.stack(
            [false_negative_rate(p >= 1.0 - lam, t) for lam in self.grid], axis=1
        )
        return self

    def threshold(self, alpha: float) -> float:
        """The selected ``lambda`` for target FNR ``alpha``."""
        if self.calibration_losses_ is None:
            raise RuntimeError("call calibrate() first")
        return crc_lambda(self.calibration_losses_, self.grid, alpha)

    def predict_set(self, proba: npt.ArrayLike, alpha: float = 0.1) -> BoolArray:
        p = np.asarray(proba, dtype=np.float64)
        out: BoolArray = p >= 1.0 - self.threshold(alpha)
        return out
