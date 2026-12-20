# predset plan

Goal: a distribution-free uncertainty quantification library built on conformal
prediction. Wrap any point predictor or classifier and get prediction intervals / sets
with finite-sample marginal coverage guarantees, plus an evaluation harness rigorous
enough to *check* those guarantees empirically. Runtime dependency: NumPy only.
Python >= 3.12.

## Why it is interesting

- The guarantee `P(Y in C(X)) >= 1 - alpha` holds for *any* model and *any* data
  distribution, given exchangeability. The library has to get the finite-sample details
  exactly right (the `ceil((n+1)(1-alpha))/n` quantile, ties, randomisation), and the
  tests verify them statistically, including the upper bound `1 - alpha + 1/(n+1)`.
- Covers the main method families: split, cross/jackknife+, CQR, adaptive classification
  sets (APS/RAPS), Mondrian (group-conditional), weighted conformal under covariate
  shift, online adaptive conformal (ACI) for drifting streams, and conformal risk control.
- Evaluation is a first-class feature: coverage, set size, conditional-coverage
  diagnostics and the exact Beta distribution of split-conformal coverage.

## Design

- `predset.quantile`: the finite-sample conformal quantile (with `+inf` when
  `n` is too small for the requested `alpha`), weighted variant.
- `predset.scores`: nonconformity scores as small objects with `score(y, pred)` and
  `invert(pred, q)` (absolute residual, normalized residual, CQR, LAC, APS, RAPS).
- `predset.regression` / `predset.classification`: conformal wrappers around any object
  satisfying a `Regressor` / `Classifier` protocol (`fit`, `predict`/`predict_proba`).
- `predset.models`: tiny NumPy reference models (ridge, quantile linear regression,
  softmax regression) so examples and tests need nothing else.
- `predset.metrics` / `predset.datasets`: coverage, size, conditional-coverage metrics;
  synthetic generators with known ground truth (heteroscedastic noise, shift, drift).

## Milestones

### Mon - foundations
- [x] Scaffold, CI, lint, strict typing, coverage gate
- [x] Finite-sample conformal quantile (+ weighted) with property tests
- [x] Model protocols and NumPy ridge regression
- [x] Split conformal regression (absolute residual) + coverage tests
- [x] Metrics (coverage, width, Winkler interval score) and synthetic heteroscedastic data

### Tue - classification
- [x] Softmax regression reference model
- [x] LAC (threshold) sets, APS with randomised tie-breaking, RAPS
- [x] Set-size / singleton / empty-set metrics; coverage tests per method

### Wed - adaptive regression
- [x] Normalized (locally weighted) residual score with a difficulty model
- [x] Linear quantile regression (pinball loss) reference model
- [x] CQR + asymmetric CQR

### Thu - resampling and conditional methods
- [x] Jackknife+, CV+, jackknife-minmax
- [x] Mondrian (group/class-conditional) conformal
- [x] Conditional-coverage diagnostics (per-group, size-stratified coverage)

### Fri - shift and streams
- [x] Weighted conformal under covariate shift (likelihood-ratio weights)
- [x] Adaptive conformal inference (ACI) and its long-run coverage guarantee
- [x] Drifting-stream generators and tests

### Sat - big feature day
- [x] Conformal risk control (monotone losses, e.g. FNR for multilabel)
- [x] Exact coverage distribution: Beta(n+1-l, l) checks, `calibration_size_for`
- [x] Evaluation harness: repeated random splits, confidence intervals, method tables
- [x] Hypothesis/property tests across all methods (coverage bounds, monotonicity in alpha,
      nesting of sets)
- [x] Input validation hardening and error messages

### Sun - evidence and polish
- [x] Benchmarks on synthetic datasets with pasted results (no bundled real dataset yet)
- [x] Examples (ACI drift, covariate shift, classification sets)
- [x] README: design, measured results, limitations

## Stretch
- [x] Conformal p-values and outlier detection (with BH FDR control).
- [x] Venn-Abers calibration.
- [x] Conformal prediction for time series (EnbPI).
- [x] Batch / vectorised jackknife+ via leave-one-out closed forms for ridge.
- Plotting helpers (matplotlib optional extra): not done; text tables cover the benchmarks.
- [x] Beyond the plan: predictive distributions, conformal selection, quantile tracking,
      exchangeability martingale, KNN difficulty model, calibration metrics.
