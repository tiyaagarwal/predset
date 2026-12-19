"""Regression benchmark: compare conformal methods over repeated splits.

Run: python benchmarks/regression.py   (about a minute on a laptop CPU)
"""

from __future__ import annotations

import numpy as np
import numpy.typing as npt

from predset import (
    CQRScore,
    CrossConformalRegressor,
    MeanScale,
    NormalizedResidual,
    QuantilePair,
    RidgeRegression,
    SplitConformalRegressor,
    evaluate_regression,
    polynomial_features,
    results_table,
)
from predset.datasets import heteroscedastic
from predset.evaluate import Method

ALPHA = 0.1
FloatArray = npt.NDArray[np.float64]


def feats(X: FloatArray) -> FloatArray:
    return polynomial_features(X, 4)


def split(Xt: FloatArray, yt: FloatArray, Xc: FloatArray, yc: FloatArray,
          Xe: FloatArray, ye: FloatArray) -> tuple[FloatArray, FloatArray]:
    m = SplitConformalRegressor(RidgeRegression(1.0)).fit(feats(Xt), yt)
    return m.calibrate(feats(Xc), yc).predict_interval(feats(Xe), ALPHA)


def normalized(Xt: FloatArray, yt: FloatArray, Xc: FloatArray, yc: FloatArray,
               Xe: FloatArray, ye: FloatArray) -> tuple[FloatArray, FloatArray]:
    m = SplitConformalRegressor(MeanScale(), NormalizedResidual()).fit(feats(Xt), yt)
    return m.calibrate(feats(Xc), yc).predict_interval(feats(Xe), ALPHA)


def cqr(Xt: FloatArray, yt: FloatArray, Xc: FloatArray, yc: FloatArray,
        Xe: FloatArray, ye: FloatArray) -> tuple[FloatArray, FloatArray]:
    m = SplitConformalRegressor(QuantilePair(nominal_alpha=ALPHA), CQRScore())
    m.fit(feats(Xt), yt)
    return m.calibrate(feats(Xc), yc).predict_interval(feats(Xe), ALPHA)


def cv_plus(Xt: FloatArray, yt: FloatArray, Xc: FloatArray, yc: FloatArray,
            Xe: FloatArray, ye: FloatArray) -> tuple[FloatArray, FloatArray]:
    # CV+ uses train+calib together (no held-out calibration set needed).
    X = feats(np.vstack([Xt, Xc]))
    y = np.concatenate([yt, yc])
    m = CrossConformalRegressor(lambda: RidgeRegression(1.0), method="cv+", n_folds=10)
    return m.fit(X, y).predict_interval(feats(Xe), ALPHA)


def data(seed: int) -> tuple[FloatArray, FloatArray]:
    d = heteroscedastic(3000, seed=seed)
    return d.X, d.y


def main() -> None:
    methods: dict[str, Method] = {
        "split (abs residual)": split,
        "split (normalized)": normalized,
        "split (CQR)": cqr,
        "CV+ (10-fold)": cv_plus,
    }
    res = evaluate_regression(methods, data, alpha=ALPHA, n_reps=50,
                              n_train=500, n_calib=500, n_test=2000)
    print(f"heteroscedastic data, alpha={ALPHA}, 50 repeats, calib=500, test=2000\n")
    print(results_table(res, ALPHA))


if __name__ == "__main__":
    main()
