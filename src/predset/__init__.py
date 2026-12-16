"""predset: distribution-free prediction intervals and sets via conformal prediction."""

from predset.interval_models import MeanScale, QuantilePair
from predset.metrics import interval_coverage, interval_score, mean_width
from predset.models import (
    QuantileRegression,
    Regressor,
    RidgeRegression,
    pinball_loss,
    polynomial_features,
)
from predset.quantile import conformal_quantile, weighted_conformal_quantile
from predset.regression import SplitConformalRegressor
from predset.scores import AbsoluteResidual, CQRScore, NormalizedResidual

__version__ = "0.1.0"

__all__ = [
    "AbsoluteResidual",
    "CQRScore",
    "MeanScale",
    "NormalizedResidual",
    "QuantilePair",
    "QuantileRegression",
    "Regressor",
    "RidgeRegression",
    "SplitConformalRegressor",
    "__version__",
    "conformal_quantile",
    "interval_coverage",
    "interval_score",
    "mean_width",
    "pinball_loss",
    "polynomial_features",
    "weighted_conformal_quantile",
]
