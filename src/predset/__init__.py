"""predset: distribution-free prediction intervals and sets via conformal prediction."""

from predset.metrics import interval_coverage, interval_score, mean_width
from predset.models import Regressor, RidgeRegression
from predset.quantile import conformal_quantile, weighted_conformal_quantile
from predset.regression import SplitConformalRegressor
from predset.scores import AbsoluteResidual

__version__ = "0.1.0"

__all__ = [
    "AbsoluteResidual",
    "Regressor",
    "RidgeRegression",
    "SplitConformalRegressor",
    "__version__",
    "conformal_quantile",
    "interval_coverage",
    "interval_score",
    "mean_width",
    "weighted_conformal_quantile",
]
