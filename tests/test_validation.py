"""Input-validation behaviour: bad inputs fail loudly with specific messages."""

from __future__ import annotations

import numpy as np
import pytest

from predset import RidgeRegression, SplitConformalRegressor
from predset.models import as_2d


@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf])
def test_features_must_be_finite(bad: float) -> None:
    X = np.array([[0.0, 1.0], [bad, 2.0]])
    with pytest.raises(ValueError, match="NaN or infinite"):
        as_2d(X)


def test_fit_rejects_nan_features() -> None:
    model = SplitConformalRegressor(RidgeRegression())
    with pytest.raises(ValueError, match="X contains"):
        model.fit(np.array([[np.nan], [1.0], [2.0]]), np.array([0.0, 1.0, 2.0]))
