# predset

Distribution-free prediction intervals and prediction sets via conformal prediction.
Wrap any regressor or classifier and get uncertainty estimates with a finite-sample
coverage guarantee, plus the tooling to check that guarantee empirically.

Work in progress: see [PLAN.md](PLAN.md) for the design and milestones.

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

## Development

```bash
python -m venv .venv && .venv/bin/pip install -e ".[dev]"
.venv/bin/ruff check . && .venv/bin/mypy && .venv/bin/pytest --cov=predset
```

## License

MIT
