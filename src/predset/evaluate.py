"""Evaluation harness: repeat a conformal experiment over random splits and report
coverage / width / interval score with confidence intervals and a markdown table.

Coverage over one test set is noisy and, for a fixed calibration set, itself random (see
:mod:`predset.coverage`). Averaging over many independent splits is how the marginal
guarantee is actually checked.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

from predset.diagnostics import worst_slab_coverage
from predset.metrics import interval_score, mean_width

FloatArray = npt.NDArray[np.float64]

#: Given train/calib/test arrays, return ``(lower, upper)`` for the test points.
Method = Callable[
    [FloatArray, FloatArray, FloatArray, FloatArray, FloatArray, FloatArray],
    tuple[FloatArray, FloatArray],
]
#: Draw one replicate of ``(X, y)`` for a seed.
DataFn = Callable[[int], tuple[FloatArray, FloatArray]]


@dataclass(frozen=True)
class Summary:
    """Mean of a per-replicate statistic with a normal-approximation 95% interval."""

    mean: float
    se: float

    @property
    def ci(self) -> tuple[float, float]:
        return self.mean - 1.96 * self.se, self.mean + 1.96 * self.se


@dataclass(frozen=True)
class MethodResult:
    name: str
    coverage: Summary
    width: Summary
    interval_score: Summary
    worst_slab: Summary
    n_reps: int


def summarise(values: npt.ArrayLike) -> Summary:
    v = np.asarray(values, dtype=np.float64).ravel()
    if v.size == 0:
        raise ValueError("no values to summarise")
    se = float(v.std(ddof=1) / math.sqrt(v.size)) if v.size > 1 else float("nan")
    return Summary(float(v.mean()), se)


def evaluate_regression(
    methods: Mapping[str, Method],
    data_fn: DataFn,
    *,
    alpha: float = 0.1,
    n_reps: int = 30,
    n_train: int = 500,
    n_calib: int = 500,
    n_test: int = 2000,
    seed: int = 0,
) -> list[MethodResult]:
    """Run every method on identical splits of ``n_reps`` independent datasets."""
    if n_reps < 1:
        raise ValueError("n_reps must be at least 1")
    n_total = n_train + n_calib + n_test
    stats: dict[str, dict[str, list[float]]] = {
        name: {"cov": [], "width": [], "score": [], "slab": []} for name in methods
    }
    for rep in range(n_reps):
        X, y = data_fn(seed + rep)
        if X.shape[0] < n_total:
            raise ValueError(f"data_fn returned {X.shape[0]} rows, need {n_total}")
        a, b = n_train, n_train + n_calib
        parts = (X[:a], y[:a], X[a:b], y[a:b], X[b:n_total], y[b:n_total])
        for name, method in methods.items():
            lo, hi = method(*parts)
            hit = (lo <= parts[5]) & (parts[5] <= hi)
            s = stats[name]
            s["cov"].append(float(hit.mean()))
            s["width"].append(mean_width(lo, hi))
            s["score"].append(interval_score(parts[5], lo, hi, alpha))
            s["slab"].append(worst_slab_coverage(hit, parts[4][:, 0], 0.1).coverage)
    return [
        MethodResult(
            name,
            summarise(s["cov"]),
            summarise(s["width"]),
            summarise(s["score"]),
            summarise(s["slab"]),
            n_reps,
        )
        for name, s in stats.items()
    ]


def results_table(results: list[MethodResult], alpha: float) -> str:
    """Render results as a GitHub markdown table."""
    lines = [
        f"| method | coverage (target {1 - alpha:.2f}) | mean width | interval score "
        "| worst-slab coverage |",
        "|---|---|---|---|---|",
    ]
    for r in results:
        lo, hi = r.coverage.ci
        lines.append(
            f"| {r.name} | {r.coverage.mean:.3f} [{lo:.3f}, {hi:.3f}] | {r.width.mean:.3f} "
            f"| {r.interval_score.mean:.3f} | {r.worst_slab.mean:.3f} |"
        )
    return "\n".join(lines)
