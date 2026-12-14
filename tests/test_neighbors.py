"""Correctness tests for k-nearest neighbors."""

from __future__ import annotations

import numpy as np
import pytest
from sklearn.neighbors import KNeighborsClassifier as SkKNC
from sklearn.neighbors import KNeighborsRegressor as SkKNR

from ml577.neighbors import (
    KNeighborsClassifier,
    KNeighborsRegressor,
    pairwise_distances,
)


def test_pairwise_distances_hand_example():
    A = np.array([[0.0, 0.0]])
    B = np.array([[3.0, 4.0], [1.0, 1.0]])
    np.testing.assert_allclose(pairwise_distances(A, B), [[5.0, np.sqrt(2)]])
    np.testing.assert_allclose(pairwise_distances(A, B, p=1), [[7.0, 2.0]])


def test_one_neighbor_memorizes_training_data():
    X = np.array([[0.0], [1.0], [2.0]])
    y = np.array(["a", "b", "c"])
    model = KNeighborsClassifier(n_neighbors=1).fit(X, y)
    np.testing.assert_array_equal(model.predict(X), y)


def test_regressor_hand_calculation():
    X = np.array([[0.0], [1.0], [2.0], [10.0]])
    y = np.array([0.0, 2.0, 4.0, 100.0])
    model = KNeighborsRegressor(n_neighbors=3).fit(X, y)
    # Neighbors of 1.1 are 1, 2, 0 -> mean of 2, 4, 0 = 2.
    assert model.predict([[1.1]])[0] == pytest.approx(2.0)


def test_distance_weights_give_exact_match_all_weight():
    X = np.array([[0.0], [1.0], [2.0]])
    y = np.array([10.0, 20.0, 30.0])
    model = KNeighborsRegressor(n_neighbors=3, weights="distance").fit(X, y)
    assert model.predict([[1.0]])[0] == pytest.approx(20.0)


@pytest.mark.parametrize("weights", ["uniform", "distance"])
def test_matches_scikit_learn(weights):
    rng = np.random.default_rng(0)
    X = rng.normal(size=(80, 3))
    y_clf = rng.integers(0, 3, size=80)
    y_reg = rng.normal(size=80)
    Q = rng.normal(size=(25, 3))
    ours = KNeighborsClassifier(n_neighbors=5, weights=weights).fit(X, y_clf)
    ref = SkKNC(n_neighbors=5, weights=weights).fit(X, y_clf)
    np.testing.assert_allclose(ours.predict_proba(Q), ref.predict_proba(Q))
    ours_r = KNeighborsRegressor(n_neighbors=5, weights=weights).fit(X, y_reg)
    ref_r = SkKNR(n_neighbors=5, weights=weights).fit(X, y_reg)
    np.testing.assert_allclose(ours_r.predict(Q), ref_r.predict(Q))


def test_kneighbors_returns_sorted_distances():
    X = np.array([[0.0], [5.0], [1.0], [3.0]])
    model = KNeighborsRegressor(n_neighbors=3).fit(X, np.zeros(4))
    dist, idx = model.kneighbors([[0.0]])
    np.testing.assert_array_equal(idx[0], [0, 2, 3])
    np.testing.assert_allclose(dist[0], [0.0, 1.0, 3.0])


@pytest.mark.parametrize(
    "kwargs, match",
    [
        ({"n_neighbors": 0}, "n_neighbors"),
        ({"n_neighbors": 10}, "larger than"),
        ({"weights": "gaussian"}, "weights"),
        ({"p": 0.5}, "p must"),
    ],
)
def test_rejects_bad_hyperparameters(kwargs, match):
    with pytest.raises(ValueError, match=match):
        KNeighborsClassifier(**kwargs).fit(
            [[0.0], [1.0], [2.0], [3.0], [4.0], [5.0]], [0, 1, 0, 1, 0, 1]
        )


@pytest.mark.parametrize("Est", [KNeighborsClassifier, KNeighborsRegressor])
@pytest.mark.parametrize(
    "p, error",
    [
        (True, TypeError),
        ("2", TypeError),
        (0, ValueError),
        (-1, ValueError),
        (np.nan, ValueError),
        (np.inf, ValueError),
    ],
)
def test_rejects_bad_minkowski_p(Est, p, error):
    with pytest.raises(error, match="p must be a real number"):
        Est(n_neighbors=1, p=p).fit([[0.0], [1.0]], [0, 1])


def test_numpy_p_is_accepted():
    X = np.array([[0.0, 0.0], [3.0, 4.0], [1.0, 1.0]])
    knn = KNeighborsRegressor(n_neighbors=1, p=np.float64(1.0)).fit(X, [0.0, 1.0, 2.0])
    np.testing.assert_allclose(knn.kneighbors([[3.0, 3.0]])[0], [[1.0]])
