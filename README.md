# predset

Distribution-free prediction intervals and prediction sets via conformal prediction.
Wrap any regressor or classifier and get uncertainty estimates with a finite-sample
coverage guarantee, plus the tooling to check that guarantee empirically.

Work in progress: see [PLAN.md](PLAN.md) for the design and milestones.

## Development

```bash
python -m venv .venv && .venv/bin/pip install -e ".[dev]"
.venv/bin/ruff check . && .venv/bin/mypy && .venv/bin/pytest --cov=predset
```

## License

MIT
