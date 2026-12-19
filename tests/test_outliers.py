import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st

from predset.outliers import ConformalOutlierDetector, benjamini_hochberg, conformal_pvalues


def test_pvalue_values_and_ties() -> None:
    p = conformal_pvalues([1.0, 2.0, 3.0, 4.0], [0.0, 2.0, 5.0])
    # n=4: score 0 -> 4 >= -> 5/5; score 2 -> {2,3,4} -> 4/5; score 5 -> none -> 1/5
    assert p.tolist() == pytest.approx([1.0, 0.8, 0.2])


def test_invalid_inputs() -> None:
    with pytest.raises(ValueError):
        conformal_pvalues([], [1.0])
    with pytest.raises(ValueError):
        conformal_pvalues([1.0, np.nan], [1.0])
    with pytest.raises(ValueError):
        benjamini_hochberg([0.1], 1.5)


def test_false_positive_rate_is_controlled() -> None:
    rng = np.random.default_rng(0)
    alpha, n_cal, reps = 0.1, 99, 4000
    cal = rng.normal(size=(reps, n_cal))
    test = rng.normal(size=reps)
    flags = [ConformalOutlierDetector(c).flag(t, alpha)[0] for c, t in zip(cal, test, strict=True)]
    rate = np.mean(flags)
    # Exact rate is floor(alpha * (n+1)) / (n+1) = 0.1 here; allow Monte Carlo error.
    assert abs(rate - 0.1) < 0.02


def test_detects_shifted_outliers_and_bh_controls_fdr() -> None:
    rng = np.random.default_rng(1)
    fdps, powers = [], []
    for _ in range(200):
        det = ConformalOutlierDetector(np.abs(rng.normal(size=500)))
        inl = np.abs(rng.normal(size=180))
        out = np.abs(rng.normal(loc=4.0, size=20))
        flags = det.flag_fdr(np.concatenate([inl, out]), 0.1)
        n_flag = int(flags.sum())
        fdps.append(int(flags[:180].sum()) / max(n_flag, 1))
        powers.append(flags[180:].mean())
    assert np.mean(fdps) <= 0.1 + 0.02
    assert np.mean(powers) > 0.8


@given(st.lists(st.floats(0, 1), min_size=1, max_size=50), st.floats(0.01, 0.99))
def test_bh_is_monotone_in_pvalue(ps: list[float], alpha: float) -> None:
    keep = benjamini_hochberg(ps, alpha)
    arr = np.asarray(ps)
    if keep.any() and (~keep).any():
        assert float(np.max(arr[keep])) <= float(np.min(arr[~keep]))
