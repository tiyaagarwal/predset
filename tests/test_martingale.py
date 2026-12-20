import numpy as np
import pytest

from predset.martingale import ExchangeabilityMartingale, detect_change


def test_false_alarm_rate_respects_ville_bound() -> None:
    delta, alarms, runs = 0.1, 0, 400
    for seed in range(runs):
        scores = np.random.default_rng(seed).normal(size=300)
        alarms += detect_change(scores, delta=delta, seed=seed) is not None
    assert alarms / runs <= delta + 0.03


def test_detects_mean_shift_quickly() -> None:
    rng = np.random.default_rng(0)
    scores = np.concatenate([rng.normal(size=300), rng.normal(loc=2.0, size=300)])
    t = detect_change(scores, delta=0.01, seed=0)
    assert t is not None and 300 < t < 400


def test_detects_variance_growth_in_absolute_scores() -> None:
    rng = np.random.default_rng(1)
    z = np.concatenate([rng.normal(size=400), 4.0 * rng.normal(size=400)])
    t = detect_change(np.abs(z), delta=0.01, seed=1)
    assert t is not None and t > 400


def test_pvalues_uniform_under_exchangeability() -> None:
    m = ExchangeabilityMartingale(seed=3)
    rng = np.random.default_rng(3)
    ps = []
    for s in rng.normal(size=4000):
        ps.append(m.pvalue(float(s)))
        m.update(float(s))
    ps_arr = np.array(ps[50:])
    assert abs(ps_arr.mean() - 0.5) < 0.02
    assert abs(np.mean(ps_arr < 0.1) - 0.1) < 0.02


def test_ties_are_handled_by_smoothing() -> None:
    m = ExchangeabilityMartingale(seed=0)
    for _ in range(500):
        m.update(1.0)  # constant stream is exchangeable: must not alarm systematically
    assert m.n_seen == 500 and m.martingale < 1e6


def test_validation() -> None:
    with pytest.raises(ValueError):
        ExchangeabilityMartingale(epsilon=1.0)
    with pytest.raises(ValueError):
        ExchangeabilityMartingale(delta=0.0)
    with pytest.raises(ValueError):
        ExchangeabilityMartingale().update(float("nan"))
