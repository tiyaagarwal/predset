"""predset: distribution-free prediction intervals and sets via conformal prediction."""

from predset.asymmetric import AsymmetricCQR
from predset.calibration import (
    brier_score,
    expected_calibration_error,
    log_loss,
    reliability_table,
)
from predset.classification import SplitConformalClassifier
from predset.classification_metrics import (
    empty_rate,
    mean_set_size,
    set_coverage,
    singleton_rate,
)
from predset.classification_scores import APS, LAC, RAPS
from predset.classifiers import Classifier, SoftmaxRegression
from predset.coverage import (
    calibration_size_for,
    coverage_cdf,
    coverage_quantile,
    coverage_std,
    expected_coverage,
)
from predset.diagnostics import (
    coverage_gap,
    covered_mask,
    group_coverage,
    stratified_coverage,
    worst_slab_coverage,
)
from predset.evaluate import MethodResult, evaluate_regression, results_table
from predset.fast_jackknife import RidgeJackknifePlus
from predset.interval_models import MeanScale, QuantilePair
from predset.martingale import ExchangeabilityMartingale, detect_change
from predset.metrics import interval_coverage, interval_score, mean_width
from predset.models import (
    KNNRegressor,
    QuantileRegression,
    Regressor,
    RidgeRegression,
    pinball_loss,
    polynomial_features,
)
from predset.mondrian import ClassConditionalClassifier, MondrianConformalRegressor
from predset.online import AdaptiveConformal, aci_error_bound, run_aci_regression
from predset.outliers import ConformalOutlierDetector, benjamini_hochberg, conformal_pvalues
from predset.predictive import SplitConformalPredictiveSystem
from predset.quantile import (
    conformal_quantile,
    weighted_conformal_quantile,
    weighted_conformal_quantiles,
)
from predset.regression import SplitConformalRegressor
from predset.resampling import CrossConformalRegressor
from predset.risk import MultilabelFNRControl, crc_lambda, false_negative_rate
from predset.scores import AbsoluteResidual, CQRScore, NormalizedResidual
from predset.selection import conformal_select, selection_pvalues
from predset.shift import LogisticDensityRatio, WeightedConformalRegressor
from predset.timeseries import EnbPI, lag_features, run_enbpi
from predset.tracking import QuantileTracker, track_regression, tracking_error_bound
from predset.venn_abers import VennAbers

__version__ = "0.1.0"

__all__ = [
    "APS",
    "AdaptiveConformal",
    "KNNRegressor",
    "LAC",
    "RAPS",
    "ClassConditionalClassifier",
    "ConformalOutlierDetector",
    "Classifier",
    "MondrianConformalRegressor",
    "SoftmaxRegression",
    "SplitConformalClassifier",
    "brier_score",
    "conformal_select",
    "detect_change",
    "expected_calibration_error",
    "log_loss",
    "reliability_table",
    "empty_rate",
    "lag_features",
    "run_enbpi",
    "selection_pvalues",
    "track_regression",
    "tracking_error_bound",
    "mean_set_size",
    "set_coverage",
    "singleton_rate",
    "AbsoluteResidual",
    "AsymmetricCQR",
    "CQRScore",
    "CrossConformalRegressor",
    "EnbPI",
    "ExchangeabilityMartingale",
    "LogisticDensityRatio",
    "MeanScale",
    "MethodResult",
    "MultilabelFNRControl",
    "NormalizedResidual",
    "QuantilePair",
    "QuantileTracker",
    "QuantileRegression",
    "Regressor",
    "RidgeJackknifePlus",
    "RidgeRegression",
    "SplitConformalPredictiveSystem",
    "SplitConformalRegressor",
    "VennAbers",
    "__version__",
    "aci_error_bound",
    "benjamini_hochberg",
    "calibration_size_for",
    "conformal_pvalues",
    "coverage_cdf",
    "crc_lambda",
    "coverage_quantile",
    "coverage_std",
    "expected_coverage",
    "conformal_quantile",
    "results_table",
    "run_aci_regression",
    "coverage_gap",
    "covered_mask",
    "evaluate_regression",
    "false_negative_rate",
    "group_coverage",
    "stratified_coverage",
    "worst_slab_coverage",
    "interval_coverage",
    "interval_score",
    "mean_width",
    "pinball_loss",
    "polynomial_features",
    "WeightedConformalRegressor",
    "weighted_conformal_quantile",
    "weighted_conformal_quantiles",
]
