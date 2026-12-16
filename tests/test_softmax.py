import numpy as np
import pytest

from predset.classifiers import Classifier, SoftmaxRegression, as_labels, softmax
from predset.datasets import gaussian_blobs


def test_softmax_rows_sum_to_one_and_survive_huge_logits() -> None:
    p = softmax(np.array([[1000.0, 1001.0, 999.0], [0.0, 0.0, 0.0]]))
    np.testing.assert_allclose(p.sum(axis=1), 1.0)
    assert np.all(np.isfinite(p))
    np.testing.assert_allclose(p[1], 1 / 3)


def test_separable_blobs_are_classified_accurately() -> None:
    train = gaussian_blobs(1500, spread=0.4, seed=0)
    test = gaussian_blobs(1500, spread=0.4, seed=1)
    model = SoftmaxRegression().fit(train.X, train.y)
    assert isinstance(model, Classifier)
    assert float(np.mean(model.predict(test.X) == test.y)) > 0.95
    np.testing.assert_allclose(model.predict_proba(test.X).sum(axis=1), 1.0)


def test_probabilities_are_calibrated_on_overlapping_data() -> None:
    train = gaussian_blobs(4000, spread=1.0, seed=2)
    test = gaussian_blobs(4000, spread=1.0, seed=3)
    proba = SoftmaxRegression().fit(train.X, train.y).predict_proba(test.X)
    conf = proba.max(axis=1)
    hit = proba.argmax(axis=1) == test.y
    # Mean confidence should match accuracy (logistic regression is well specified for
    # equal-covariance Gaussians).
    assert abs(conf.mean() - hit.mean()) < 0.03


def test_regularisation_shrinks_weights_and_validation() -> None:
    d = gaussian_blobs(500, seed=4)
    loose = SoftmaxRegression(1e-4).fit(d.X, d.y).predict_proba(d.X).max(axis=1).mean()
    tight = SoftmaxRegression(10.0).fit(d.X, d.y).predict_proba(d.X).max(axis=1).mean()
    assert tight < loose
    with pytest.raises(RuntimeError):
        SoftmaxRegression().predict_proba([[0.0, 0.0]])
    with pytest.raises(ValueError):
        SoftmaxRegression().fit(d.X, np.zeros(500, dtype=int))
    with pytest.raises(ValueError):
        SoftmaxRegression().fit(d.X, d.y[:10])
    with pytest.raises(ValueError):
        as_labels([0.5, 1.0], 2)
    with pytest.raises(ValueError):
        as_labels([-1, 0], 2)
    with pytest.raises(ValueError):
        SoftmaxRegression().fit(d.X, d.y).predict_proba(np.zeros((2, 3)))
