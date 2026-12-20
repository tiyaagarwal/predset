import numpy as np
import pytest

from predset.selection import conformal_select, selection_pvalues


def _run(seed: int, alpha: float) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    mu = rng.normal(size=4000)
    y = mu + rng.normal(scale=0.7, size=4000)
    c = 1.0
    sel = conformal_select(y[:2000], mu[:2000], mu[2000:], c, alpha)
    truth = y[2000:] > c
    n_sel = int(sel.sum())
    fdp = float(np.sum(sel & ~truth)) / max(n_sel, 1)
    power = float(np.sum(sel & truth)) / max(int(truth.sum()), 1)
    return fdp, power


def test_fdr_is_controlled_on_average() -> None:
    alpha = 0.2
    results = [_run(seed, alpha) for seed in range(60)]
    assert np.mean([r[0] for r in results]) <= alpha + 0.02
    assert np.mean([r[1] for r in results]) > 0.15  # and the procedure is not vacuous


def test_pvalues_are_marginally_super_uniform_on_nulls() -> None:
    rng = np.random.default_rng(0)
    ps, nulls = [], []
    for _ in range(60):
        mu = rng.normal(size=1500)
        y = mu + rng.normal(size=1500)
        ps.append(selection_pvalues(y[:700], mu[:700], mu[700:], 0.5))
        nulls.append(y[700:] <= 0.5)
    p, null = np.concatenate(ps), np.concatenate(nulls)
    for t in (0.05, 0.1, 0.5):
        assert np.mean((p <= t) & null) <= t + 0.01


def test_better_model_gives_more_power() -> None:
    rng = np.random.default_rng(1)
    mu = rng.normal(size=4000)
    y = mu + rng.normal(scale=0.7, size=4000)
    good = conformal_select(y[:2000], mu[:2000], mu[2000:], 1.0, 0.2).sum()
    junk = rng.normal(size=4000)
    bad = conformal_select(y[:2000], junk[:2000], junk[2000:], 1.0, 0.2).sum()
    assert good > bad


def test_validation() -> None:
    with pytest.raises(ValueError):
        selection_pvalues([1.0, 2.0], [1.0], [1.0], 0.0)
    with pytest.raises(ValueError):
        selection_pvalues([], [], [1.0], 0.0)
    with pytest.raises(ValueError):
        conformal_select([1.0], [1.0], [1.0], 0.0, alpha=0.0)
