# predset

Distribution-free prediction intervals and prediction sets via conformal prediction.
Wrap any regressor or classifier and get uncertainty estimates with a finite-sample
coverage guarantee, plus the tooling to check that guarantee empirically.

See [PLAN.md](PLAN.md) for the design and milestones.

## Quickstart

```python
from predset import RidgeRegression, SplitConformalRegressor, interval_coverage, mean_width
from predset.datasets import heteroscedastic

data = heteroscedastic(3000, seed=0)
X, y = data.X, data.y
cp = SplitConformalRegressor(RidgeRegression(alpha=1.0))
cp.fit(X[:1000], y[:1000]).calibrate(X[1000:2000], y[1000:2000])
lower, upper = cp.predict_interval(X[2000:], alpha=0.1)
print(f"coverage={interval_coverage(y[2000:], lower, upper):.3f} width={mean_width(lower, upper):.2f}")
# coverage=0.912 width=4.72
```

The linear model is a poor fit for this sine-plus-heteroscedastic-noise data. The
intervals still reach the 90% target, because split conformal validity does not depend
on the model. What a weak model costs is width.

## What is in the box

| need | API |
|---|---|
| intervals, any regressor | `SplitConformalRegressor` with `AbsoluteResidual`, `NormalizedResidual` (`MeanScale`) or `CQRScore` (`QuantilePair`) |
| full predictive distribution | `SplitConformalPredictiveSystem` (randomised CDF, PIT-uniform; quantiles, equal-tailed intervals) |
| skewed noise, per-tail guarantees | `AsymmetricCQR` (separate lower/upper corrections at `alpha / 2`) |
| no held-out calibration set | `CrossConformalRegressor`: jackknife+, CV+, jackknife-minmax |
| exact jackknife+ for ridge in one fit | `RidgeJackknifePlus` (Sherman-Morrison leave-one-out, matches refitting to 1e-8) |
| prediction sets, any classifier | `SplitConformalClassifier` with `LAC`, `APS`, `RAPS` |
| per-group / per-class guarantees | `MondrianConformalRegressor`, `ClassConditionalClassifier` |
| covariate shift | `WeightedConformalRegressor`, `LogisticDensityRatio` |
| time series, no calibration block | `EnbPI` / `run_enbpi` (bootstrap ensemble, out-of-bag residuals, sliding window), `lag_features` |
| drifting streams | `AdaptiveConformal` (ACI) with its deterministic coverage bound |
| watching the exchangeability assumption | `ExchangeabilityMartingale`, `detect_change` (power martingale, Ville false-alarm bound) |
| drifting streams, O(1) memory | `QuantileTracker`, `track_regression` (online pinball-loss descent with a deterministic miscoverage bound) |
| bounded monotone losses | `crc_lambda`, `MultilabelFNRControl` (conformal risk control) |
| judging calibration | `brier_score`, `log_loss`, `expected_calibration_error`, `reliability_table` |
| select units with `y > c`, FDR-controlled | `conformal_select`, `selection_pvalues` (conformal selection, Jin & Candes) |
| outlier detection | `ConformalOutlierDetector`, `conformal_pvalues`, `benjamini_hochberg` |
| calibrated probabilities with an uncertainty interval | `VennAbers` (isotonic Venn-Abers, `predict_interval` gives `[p0, p1]`) |
| checking the guarantee | `evaluate_regression`, `results_table`, `coverage_cdf` (exact Beta law), `calibration_size_for`, conditional-coverage diagnostics |

Runtime dependency: NumPy only. The reference models (`RidgeRegression`, `KNNRegressor`,
`QuantileRegression`, `SoftmaxRegression`) exist so examples and tests need nothing else;
any object with `fit` / `predict` (or `predict_proba`) works.

## Design notes

- The conformal quantile uses the exact finite-sample level `ceil((n+1)(1-alpha))/n` and
  returns `+inf` (a trivial interval) when `n` is too small for the requested `alpha`,
  rather than silently under-covering.
- Nonconformity scores are small objects with `score(y, pred)` and `invert(pred, q)`, so a
  new method is one class and reuses every wrapper.
- Inputs are validated at one shared boundary (non-finite features, malformed probability
  rows, shape mismatches raise `ValueError`).
- Tests check the statistics, not only the plumbing: coverage is compared with its exact
  Beta distribution, ACI's bound is tested on adversarial sequences, and property tests
  cover nesting in `alpha` and affine equivariance.

## Measured results

Everything below is the output of the scripts in `benchmarks/` and `examples/`, run
as-is. Coverage intervals are normal-approximation 95% CIs over repeated random splits.

### Regression (`python benchmarks/regression.py`)

Synthetic data with sine mean and heteroscedastic noise, degree-4 polynomial features,
50 repeats, 500 train / 500 calibration / 2000 test, target coverage 0.90.

| method | coverage (target 0.90) | mean width | interval score | worst-slab coverage |
|---|---|---|---|---|
| split (abs residual) | 0.899 [0.895, 0.903] | 4.252 | 5.891 | 0.710 |
| split (normalized) | 0.900 [0.896, 0.904] | 3.758 | 4.763 | 0.809 |
| split (CQR) | 0.901 [0.897, 0.904] | 3.775 | 4.779 | 0.807 |
| CV+ (10-fold) | 0.898 [0.895, 0.902] | 4.232 | 5.870 | 0.706 |

All four methods hit the marginal target, as the theory says they must. The difference is
in efficiency and conditional behaviour: the adaptive scores (normalized, CQR) are about
11% narrower and raise worst-slab coverage (lowest coverage over 10% slabs of the first
feature) from about 0.71 to about 0.81. CV+ matches split conformal's width here while
using all 1000 points for both fitting and calibration.

### Classification (`python benchmarks/classification.py`)

8 overlapping Gaussian classes, softmax regression, 50 repeats, 1000 calibration / 2000
test, target coverage 0.90.

| score | coverage (target 0.90) | mean set size | singleton rate |
|---|---|---|---|
| LAC | 0.904 | 2.902 | 0.001 |
| APS | 0.904 | 3.052 | 0.016 |
| RAPS (lam=0.1, k=1) | 0.904 | 2.956 | 0.000 |

Coverage is on target for all three scores. LAC gives the smallest sets on this data; APS
and RAPS give slightly larger ones (I did not measure conditional coverage here). Singleton rates
are near zero because the classes overlap heavily at this spread.

### Closed-form jackknife+ (`python benchmarks/fast_jackknife.py`)

Ridge with 5 features, 100 test points, leave-one-out jackknife+ at alpha 0.1. Wall-clock
on the CI-class CPU of this run; the ratio matters more than the absolute times.

| n | refit (s) | closed form (s) | speedup | max interval difference |
|---|---|---|---|---|
| 200 | 0.011 | 0.0006 | 20x | 1.8e-15 |
| 500 | 0.034 | 0.0010 | 33x | 2.7e-15 |
| 1000 | 0.089 | 0.0018 | 50x | 1.3e-15 |
| 2000 | 0.261 | 0.0029 | 89x | 3.6e-15 |

The Sherman-Morrison form reproduces explicit refitting to machine precision and the gap in
cost grows with `n`, since refitting does `n` fits and the closed form does one.

### Time series under a volatility jump (`python benchmarks/timeseries.py`)

AR(2) series, 700 calm steps (noise sd 0.5) then 700 turbulent steps (sd 3.0), ridge AR(5)
forecaster trained on the first 300 points, 20 repeated series, target coverage 0.90.

| method | coverage | coverage, turbulent regime | mean width | width, turbulent regime |
|---|---|---|---|---|
| static split | 0.456 | 0.208 | 1.63 | 1.63 |
| EnbPI (window 100) | 0.883 | 0.874 | 6.77 | 9.66 |
| ACI (gamma 0.01) | 0.900 | 0.900 | 7.22 | 10.36 |
| tracker (eta 0.5) | 0.891 | 0.888 | 6.97 | 9.88 |

A threshold calibrated before the regime change covers only about 21% of the turbulent
period. All three online methods restore coverage near the target by widening about 6x. ACI
and the tracker carry deterministic long-run guarantees; EnbPI has none here and
under-covers slightly (0.87 in the turbulent regime), the price of reacting through a
residual window alone. The tracker matches ACI with O(1) memory.

### Probability calibration (`python benchmarks/calibration.py`)

Two overlapping Gaussian classes in 5 dimensions; an unregularised logistic model trained on
only 100 points (overconfident); 500 calibration points, 1000 test points, 15 repeats.

| probabilities | Brier | log loss | ECE (10 bins) |
|---|---|---|---|
| raw | 0.1390 | 0.4379 | 0.0584 |
| Platt | 0.1347 | 0.4187 | 0.0351 |
| Venn-Abers | 0.1376 | 0.4280 | 0.0471 |

Both calibrators improve on the raw scores, but Platt scaling wins on all three metrics
here: the logistic model's score really is a monotone sigmoid away from calibrated, which
is exactly Platt's assumption, while isotonic Venn-Abers pays for flexibility it does not
need with 500 points. What Venn-Abers adds is the interval `[p0, p1]`: its mean width was
0.040, a data-driven statement of how uncertain each calibrated probability itself is.

### Symmetric vs asymmetric CQR (`python benchmarks/skewed.py`)

Right-skewed noise (`y = x + Exponential(1)`), 1000 train / 1000 calibration / 2000 test,
30 repeats, target coverage 0.90. The crude band is a ridge mean +/- 0.5.

| base band | method | coverage | below lower | above upper | mean width |
|---|---|---|---|---|---|
| quantile regression | symmetric CQR | 0.899 | 0.050 | 0.051 | 2.966 |
| quantile regression | asymmetric CQR | 0.898 | 0.048 | 0.054 | 2.917 |
| crude band | symmetric CQR | 0.897 | 0.000 | 0.102 | 2.586 |
| crude band | asymmetric CQR | 0.897 | 0.049 | 0.054 | 2.899 |

Marginal coverage is identical everywhere, as it must be. With a well-fitted quantile pair
the two variants are practically the same. With a crude band the symmetric version spends
all its error on one side (never misses below, misses 10.2% above) while the asymmetric
version keeps each tail near its 5% budget, at the cost of a wider interval (2.90 vs 2.59).

### Conformal selection (`python benchmarks/selection.py`)

Pick test units with `y > 1` where the model score is `mu` and `y = mu + N(0, 0.7^2)`;
2000 calibration / 2000 test units, 200 repeats, FDR target 0.2.

| rule | FDR (target 0.2) | power | mean selected |
|---|---|---|---|
| naive (mu > c) | 0.269 | 0.563 | 317.4 |
| conformal selection | 0.201 | 0.439 | 228.1 |

The plug-in rule "trust the model, select where `mu > c`" overshoots the FDR target by a
third (0.269); conformal selection lands on it. FDR sitting at the target rather than below
it is expected: the guarantee is tight for these p-values (a separate 400-repeat check gave
0.098, 0.199 and 0.398 at targets 0.1, 0.2 and 0.4). The price of validity is power, 0.44
versus 0.56.

### Examples

- `examples/drift_aci.py`: under a volatility ramp, a static interval's coverage over
  the stream is 0.432 (0.273 over the last 1000 points); ACI holds 0.900.
- `examples/covariate_shift.py`: under a mean shift, unweighted split conformal covers
  0.827 of the target; weighted conformal with an estimated density ratio covers 0.897.
- `examples/monitor_exchangeability.py`: a power martingale on residual scores (delta 0.01)
  alarmed on 1/50 stationary streams and on 50/50 streams with a level jump (median alarm
  936 steps after the break) or a volatility ramp (median alarm at t=1879 of 5000).
- `examples/predictive_distribution.py`: the PIT histogram of a conformal predictive system
  over a badly misspecified ridge model is flat within sampling noise (bins of 265-333 for an
  expected 300), and equal-tailed 50/80/90% intervals cover 0.517 / 0.817 / 0.910.
- `examples/time_series.py`: after a 6x volatility jump, a static threshold covers 0.194 of
  the turbulent regime; EnbPI covers 0.870 and the quantile tracker 0.886 (target 0.90).
- `examples/classification_sets.py`: APS mean set size grows from 1.03 to 2.81 as class
  overlap grows, with coverage 0.90-0.91 throughout.

Test suite: 131 tests (unit, integration, Hypothesis property tests), 97.6% line coverage,
strict mypy and ruff clean.

## Limitations

- Guarantees are marginal and assume exchangeability (or a known/estimated density ratio
  under shift; the estimate is not itself certified). Conditional coverage is only
  approximated by adaptive scores and exact for Mondrian groups.
- The NumPy reference models are deliberately simple. For serious modelling, wrap your own.
- Jackknife+ and CV+ refit the model `K` times, so leave-one-out costs `n` fits (except
  for ridge, where `RidgeJackknifePlus` is closed-form).
- Benchmarks use synthetic data with known ground truth; no real-dataset evaluation yet.

## Development

```bash
python -m venv .venv && .venv/bin/pip install -e ".[dev]"
.venv/bin/ruff check . && .venv/bin/mypy && .venv/bin/pytest --cov=predset
```

## License

MIT
