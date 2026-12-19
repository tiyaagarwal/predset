"""Conditional-coverage diagnostics.

Marginal coverage is the only thing conformal prediction guarantees; these helpers measure
how far coverage departs from the target inside subpopulations, which is what matters in
practice. All functions take a boolean ``covered`` vector (one entry per test point).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

FloatArray = npt.NDArray[np.float64]


def _covered(covered: npt.ArrayLike) -> npt.NDArray[np.bool_]:
    c = np.asarray(covered, dtype=bool).ravel()
    if c.size == 0:
        raise ValueError("empty input")
    return c


def covered_mask(
    y: npt.ArrayLike, lower: npt.ArrayLike, upper: npt.ArrayLike
) -> npt.NDArray[np.bool_]:
    """Per-point indicator ``lower <= y <= upper``."""
    ya, lo, hi = (np.asarray(a, dtype=np.float64).ravel() for a in (y, lower, upper))
    if not ya.shape == lo.shape == hi.shape:
        raise ValueError(f"shape mismatch: y {ya.shape}, lower {lo.shape}, upper {hi.shape}")
    out: npt.NDArray[np.bool_] = (lo <= ya) & (ya <= hi)
    return out


def group_coverage(covered: npt.ArrayLike, groups: npt.ArrayLike) -> dict[int, float]:
    """Empirical coverage within each group label."""
    c = _covered(covered)
    g = np.asarray(groups).ravel()
    if g.shape != c.shape:
        raise ValueError(f"covered has {c.size} entries but groups has {g.size}")
    return {int(k): float(c[g == k].mean()) for k in np.unique(g)}


def stratified_coverage(
    covered: npt.ArrayLike, values: npt.ArrayLike, n_bins: int = 5
) -> list[tuple[float, float, float, int]]:
    """Coverage within equal-count bins of ``values`` (e.g. interval width or a feature).

    Returns ``(bin_low, bin_high, coverage, count)`` per bin. Coverage that climbs with
    interval width is the signature of a non-adaptive method.
    """
    c = _covered(covered)
    v = np.asarray(values, dtype=np.float64).ravel()
    if v.shape != c.shape:
        raise ValueError(f"covered has {c.size} entries but values has {v.size}")
    if not 1 <= n_bins <= c.size:
        raise ValueError(f"n_bins must be in [1, {c.size}], got {n_bins}")
    order = np.argsort(v, kind="stable")
    out = []
    for idx in np.array_split(order, n_bins):
        out.append((float(v[idx[0]]), float(v[idx[-1]]), float(c[idx].mean()), int(idx.size)))
    return out


@dataclass(frozen=True)
class SlabCoverage:
    """Worst-case coverage over contiguous slabs of one feature."""

    coverage: float
    lo: float
    hi: float
    n: int


def worst_slab_coverage(
    covered: npt.ArrayLike, feature: npt.ArrayLike, delta: float = 0.1
) -> SlabCoverage:
    """Lowest coverage over feature-sorted contiguous slabs holding a ``delta`` fraction.

    Following Cauchois et al. (2021): a method with good conditional coverage keeps this
    close to ``1 - alpha``; the marginal guarantee alone does not bound it.
    """
    c = _covered(covered)
    f = np.asarray(feature, dtype=np.float64).ravel()
    if f.shape != c.shape:
        raise ValueError(f"covered has {c.size} entries but feature has {f.size}")
    if not 0.0 < delta <= 1.0:
        raise ValueError(f"delta must be in (0, 1], got {delta}")
    m = max(1, int(np.ceil(delta * c.size)))
    order = np.argsort(f, kind="stable")
    cs = np.concatenate([[0.0], np.cumsum(c[order])])
    means = (cs[m:] - cs[:-m]) / m  # coverage of every window of m consecutive points
    start = int(np.argmin(means))
    fs = f[order]
    return SlabCoverage(float(means[start]), float(fs[start]), float(fs[start + m - 1]), m)


def coverage_gap(covered: npt.ArrayLike, groups: npt.ArrayLike, alpha: float) -> float:
    """Largest absolute deviation of any group's coverage from ``1 - alpha``."""
    return max(abs(v - (1.0 - alpha)) for v in group_coverage(covered, groups).values())
