import numpy as np
import pytest

from predset import (
    CQRScore,
    QuantilePair,
    RidgeRegression,
    SplitConformalRegressor,
)
from predset.datasets import heteroscedastic
from predset.evaluate import (
    Method,
    Summary,
    evaluate_regression,
    results_table,
    summarise,
)


def _features(X: np.ndarray) -> np.ndarray:
    return np.hstack([X, X**2, X**3, np.sin(2 * X)])


def _split(Xt, yt, Xc, yc, Xe, ye):  # type: ignore[no-untyped-def]
    m = SplitConformalRegressor(RidgeRegression()).fit(_features(Xt), yt)
    m.calibrate(_features(Xc), yc)
    return m.predict_interval(_features(Xe), 0.1)


def _cqr(Xt, yt, Xc, yc, Xe, ye):  # type: ignore[no-untyped-def]
    m = SplitConformalRegressor(QuantilePair(nominal_alpha=0.1), CQRScore())
    m.fit(_features(Xt), yt).calibrate(_features(Xc), yc)
    return m.predict_interval(_features(Xe), 0.1)


def _data(seed: int) -> tuple[np.ndarray, np.ndarray]:
    d = heteroscedastic(3000, seed=seed)
    return d.X, d.y


def test_summarise() -> None:
    s = summarise([1.0, 2.0, 3.0])
    assert s.mean == 2.0 and s.se == pytest.approx(1 / np.sqrt(3))
    lo, hi = s.ci
    assert lo < 2.0 < hi
    assert np.isnan(summarise([5.0]).se)
    with pytest.raises(ValueError):
        summarise([])


def test_harness_checks_marginal_validity_and_ranks_methods() -> None:
    methods: dict[str, Method] = {"split-abs": _split, "cqr": _cqr}
    res = {
        r.name: r
        for r in evaluate_regression(
            methods, _data, n_reps=25, n_train=500, n_calib=500, n_test=2000
        )
    }
    for r in res.values():
        assert r.n_reps == 25
        lo, hi = r.coverage.ci
        assert lo <= 0.9 + 1 / 501 and hi >= 0.9  # exact bounds: [0.9, 0.9 + 1/501)
    assert res["cqr"].worst_slab.mean > res["split-abs"].worst_slab.mean
    table = results_table(list(res.values()), 0.1)
    assert table.count("\n") == 3 and "cqr" in table and "target 0.90" in table


def test_harness_validation() -> None:
    with pytest.raises(ValueError, match="n_reps"):
        evaluate_regression({}, _data, n_reps=0)
    with pytest.raises(ValueError, match="rows"):
        evaluate_regression({"m": _split}, _data, n_reps=1, n_train=3000)
    assert isinstance(summarise([1, 2]), Summary)
