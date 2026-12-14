"""Correctness tests for K-means and DBSCAN."""

from __future__ import annotations

import numpy as np
import pytest
from sklearn.cluster import DBSCAN as SkDBSCAN
from sklearn.datasets import make_moons
from sklearn.metrics import adjusted_rand_score

from ml577.clustering import DBSCAN, NOISE, KMeans


def _blobs(seed=0):
    rng = np.random.default_rng(seed)
    centers = np.array([[0.0, 0.0], [8.0, 0.0], [0.0, 8.0]])
    X = np.vstack([c + rng.normal(scale=0.6, size=(50, 2)) for c in centers])
    return X, np.repeat([0, 1, 2], 50)


def test_kmeans_two_points_two_clusters_hand_example():
    X = np.array([[0.0, 0.0], [0.0, 1.0], [10.0, 0.0], [10.0, 1.0]])
    km = KMeans(n_clusters=2, random_state=0).fit(X)
    centers = km.cluster_centers_[np.argsort(km.cluster_centers_[:, 0])]
    np.testing.assert_allclose(centers, [[0.0, 0.5], [10.0, 0.5]])
    assert km.inertia_ == pytest.approx(4 * 0.25)


def test_kmeans_recovers_separated_blobs():
    X, y = _blobs()
    km = KMeans(n_clusters=3, random_state=0).fit(X)
    assert adjusted_rand_score(y, km.labels_) == 1.0
    np.testing.assert_array_equal(km.predict(X), km.labels_)


def test_kmeans_inertia_matches_definition_and_decreases_with_k():
    X, _ = _blobs(1)
    inertias = []
    for k in range(1, 6):
        km = KMeans(n_clusters=k, random_state=0).fit(X)
        manual = np.sum((X - km.cluster_centers_[km.labels_]) ** 2)
        assert km.inertia_ == pytest.approx(manual)
        inertias.append(km.inertia_)
    assert all(a >= b for a, b in zip(inertias, inertias[1:], strict=False))


def test_kmeans_one_cluster_center_is_the_mean():
    X, _ = _blobs(2)
    km = KMeans(n_clusters=1, random_state=0).fit(X)
    np.testing.assert_allclose(km.cluster_centers_[0], X.mean(axis=0))


def test_kmeans_seed_reproducibility_and_transform_shape():
    X, _ = _blobs(3)
    a = KMeans(n_clusters=4, random_state=5).fit(X)
    b = KMeans(n_clusters=4, random_state=5).fit(X)
    np.testing.assert_array_equal(a.labels_, b.labels_)
    assert a.transform(X).shape == (150, 4)


def test_kmeans_random_init_also_works():
    X, y = _blobs(4)
    km = KMeans(n_clusters=3, init="random", n_init=20, random_state=0).fit(X)
    assert adjusted_rand_score(y, km.labels_) == 1.0


@pytest.mark.parametrize(
    "kwargs, match",
    [
        ({"n_clusters": 0}, "n_clusters"),
        ({"n_clusters": 500}, "larger than"),
        ({"init": "forgy"}, "init"),
        ({"n_init": 0}, "n_init"),
    ],
)
def test_kmeans_rejects_bad_hyperparameters(kwargs, match):
    X, _ = _blobs()
    with pytest.raises(ValueError, match=match):
        KMeans(**kwargs).fit(X)


def test_dbscan_hand_example_core_border_noise():
    # Points 0-3 are dense; 4 is a border point of 3; 5 is far away (noise).
    X = np.array([[0.0], [0.5], [1.0], [1.5], [2.4], [10.0]])
    db = DBSCAN(eps=1.0, min_samples=3).fit(X)
    np.testing.assert_array_equal(db.labels_, [0, 0, 0, 0, 0, NOISE])
    np.testing.assert_array_equal(db.core_sample_indices_, [0, 1, 2, 3])
    assert db.n_clusters_ == 1


def test_dbscan_finds_non_convex_moons_where_kmeans_fails():
    X, y = make_moons(n_samples=300, noise=0.05, random_state=0)
    db = DBSCAN(eps=0.2, min_samples=5).fit(X)
    km = KMeans(n_clusters=2, random_state=0).fit(X)
    assert adjusted_rand_score(y, db.labels_) > 0.95
    assert adjusted_rand_score(y, km.labels_) < 0.6


def test_dbscan_matches_scikit_learn():
    X, _ = _blobs(5)
    X = np.vstack([X, [[20.0, 20.0], [-15.0, 3.0]]])  # two outliers
    ours = DBSCAN(eps=1.0, min_samples=5).fit(X)
    ref = SkDBSCAN(eps=1.0, min_samples=5).fit(X)
    assert adjusted_rand_score(ref.labels_, ours.labels_) == 1.0
    np.testing.assert_array_equal(ours.labels_ == NOISE, ref.labels_ == NOISE)
    np.testing.assert_array_equal(ours.core_sample_indices_, ref.core_sample_indices_)


def test_dbscan_everything_noise_when_eps_tiny():
    X, _ = _blobs(6)
    db = DBSCAN(eps=1e-6, min_samples=2).fit(X)
    assert db.n_clusters_ == 0
    assert np.all(db.labels_ == NOISE)


@pytest.mark.parametrize(
    "kwargs, match", [({"eps": 0.0}, "eps"), ({"min_samples": 0}, "min_samples")]
)
def test_dbscan_rejects_bad_hyperparameters(kwargs, match):
    with pytest.raises(ValueError, match=match):
        DBSCAN(**kwargs).fit([[0.0], [1.0]])


@pytest.mark.parametrize(
    "p, error",
    [
        (0, ValueError),
        (-1, ValueError),
        (0.5, ValueError),
        (np.inf, ValueError),
        (np.nan, ValueError),
        (True, TypeError),
        ("2", TypeError),
    ],
)
def test_dbscan_rejects_bad_minkowski_p(p, error):
    with pytest.raises(error, match="p must be a real number"):
        DBSCAN(p=p).fit([[0.0], [1.0]])


def test_dbscan_accepts_int_float_and_numpy_p():
    X, _ = _blobs(7)
    ref = DBSCAN(eps=1.0, min_samples=4, p=1).fit(X).labels_
    for p in (1.0, np.float64(1.0), np.int64(1)):
        np.testing.assert_array_equal(
            DBSCAN(eps=1.0, min_samples=4, p=p).fit(X).labels_, ref
        )


@pytest.mark.parametrize(
    "kwargs, error",
    [({"tol": "x"}, TypeError), ({"tol": -1.0}, ValueError)],
)
def test_kmeans_rejects_bad_tol(kwargs, error):
    with pytest.raises(error, match="tol"):
        KMeans(n_clusters=1, **kwargs).fit([[0.0], [1.0]])
