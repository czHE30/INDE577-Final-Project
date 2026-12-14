"""Contract tests: unfitted models, bad input, output shapes and determinism."""

from __future__ import annotations

import numpy as np
import pytest

from ml577 import NotFittedError
from ml577._validation import check_random_state
from ml577.clustering import DBSCAN, KMeans
from ml577.decomposition import PCA
from ml577.ensembles import (
    GradientBoostingRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)
from ml577.linear_models import LogisticRegression
from ml577.neighbors import KNeighborsClassifier
from ml577.neural_networks import MLPClassifier
from ml577.trees import DecisionTreeClassifier, DecisionTreeRegressor

RNG = np.random.default_rng(42)
X = RNG.normal(size=(80, 4))
Y_REG = X[:, 0] - 2 * X[:, 1] + 0.3 * RNG.normal(size=80)
# Three classes so that predict_proba is checked beyond the binary case.
Y_CLF = np.digitize(X[:, 0] + X[:, 1], [-0.7, 0.7])


# --------------------------------------------------------------------------
# Unfitted models
# --------------------------------------------------------------------------


def test_kmeans_predict_before_fit_raises():
    with pytest.raises(NotFittedError, match="not fitted"):
        KMeans(n_clusters=2).predict(X)


def test_pca_inverse_transform_before_fit_raises():
    with pytest.raises(NotFittedError, match="not fitted"):
        PCA(n_components=2).inverse_transform(np.zeros((3, 2)))


def test_kmeans_fit_predict_works_on_a_fresh_model():
    # fit_predict fits first, so it must not raise NotFittedError.
    labels = KMeans(n_clusters=2, random_state=0).fit_predict(X)
    assert labels.shape == (80,)


# --------------------------------------------------------------------------
# Wrong number of features and 1-D input
# --------------------------------------------------------------------------


_UNSUP_IDS = ["PCA.transform", "KMeans.predict", "KMeans.transform"]


def _fitted_unsupervised():
    return [
        ("PCA.transform", PCA(n_components=2).fit(X).transform),
        ("KMeans.predict", KMeans(n_clusters=3, random_state=0).fit(X).predict),
        ("KMeans.transform", KMeans(n_clusters=3, random_state=0).fit(X).transform),
    ]


@pytest.mark.parametrize("name, method", _fitted_unsupervised(), ids=_UNSUP_IDS)
def test_wrong_number_of_features_raises(name, method):
    with pytest.raises(ValueError, match="features"):
        method(X[:, :3])
    with pytest.raises(ValueError, match="features"):
        method(np.hstack([X, X[:, :1]]))


@pytest.mark.parametrize("name, method", _fitted_unsupervised(), ids=_UNSUP_IDS)
def test_one_dimensional_input_raises(name, method):
    with pytest.raises(ValueError, match="2-dimensional"):
        method(X[0])


def test_pca_inverse_transform_rejects_one_dimensional_scores():
    pca = PCA(n_components=2).fit(X)
    with pytest.raises(ValueError, match="2-dimensional"):
        pca.inverse_transform(np.zeros(2))


@pytest.mark.parametrize(
    "est", [PCA(), KMeans(n_clusters=2), DBSCAN()], ids=lambda e: type(e).__name__
)
def test_unsupervised_fit_rejects_one_dimensional_and_empty_input(est):
    with pytest.raises(ValueError, match="2-dimensional"):
        est.fit(X[:, 0])
    with pytest.raises(ValueError, match="non-empty"):
        est.fit(np.empty((0, 3)))


# --------------------------------------------------------------------------
# Random forest hyperparameters
# --------------------------------------------------------------------------

_FOREST_IDS = ["classifier", "regressor"]
FORESTS = [
    (RandomForestClassifier, Y_CLF),
    (RandomForestRegressor, Y_REG),
]


@pytest.mark.parametrize("forest, y", FORESTS, ids=_FOREST_IDS)
@pytest.mark.parametrize(
    "n_estimators, error",
    [(0, ValueError), (-1, ValueError), (2.5, TypeError), (True, TypeError)],
)
def test_forest_rejects_bad_n_estimators(forest, y, n_estimators, error):
    with pytest.raises(error, match="n_estimators"):
        forest(n_estimators=n_estimators).fit(X, y)


@pytest.mark.parametrize("forest, y", FORESTS, ids=_FOREST_IDS)
@pytest.mark.parametrize("max_features", ["auto", 0, 5, -1, 0.0, 1.5, True])
def test_forest_rejects_bad_max_features(forest, y, max_features):
    # X has 4 features, so the int 5 is out of range.
    with pytest.raises(ValueError, match="max_features"):
        forest(n_estimators=2, max_features=max_features, random_state=0).fit(X, y)


@pytest.mark.parametrize("max_features", [None, "sqrt", "log2", 2, 0.5, 1.0])
def test_forest_accepts_valid_max_features(max_features):
    forest = RandomForestClassifier(
        n_estimators=3, max_features=max_features, random_state=0
    ).fit(X, Y_CLF)
    assert forest.predict(X).shape == (80,)


# --------------------------------------------------------------------------
# Output shapes
# --------------------------------------------------------------------------


@pytest.mark.parametrize("k", [1, 2, 4])
def test_pca_output_shapes(k):
    pca = PCA(n_components=k).fit(X)
    Z = pca.transform(X[:9])
    assert Z.shape == (9, k)
    assert pca.inverse_transform(Z).shape == (9, 4)
    assert pca.components_.shape == (k, 4)


def test_dbscan_labels_shape_and_dtype():
    db = DBSCAN(eps=0.9, min_samples=4).fit(X)
    assert db.labels_.shape == (80,)
    assert np.issubdtype(db.labels_.dtype, np.integer)
    assert set(np.unique(db.labels_)) <= set(range(-1, db.n_clusters_))


@pytest.mark.parametrize("k", [1, 3, 5])
def test_kmeans_output_shapes(k):
    km = KMeans(n_clusters=k, random_state=0).fit(X)
    assert km.transform(X[:11]).shape == (11, k)
    assert km.predict(X[:11]).shape == (11,)
    assert km.cluster_centers_.shape == (k, 4)
    # The nearest center in transform() is the predicted cluster.
    np.testing.assert_array_equal(np.argmin(km.transform(X), axis=1), km.predict(X))


PROBA_MODELS = [
    LogisticRegression(),
    KNeighborsClassifier(n_neighbors=5),
    KNeighborsClassifier(n_neighbors=5, weights="distance"),
    DecisionTreeClassifier(max_depth=3),
    RandomForestClassifier(n_estimators=10, random_state=0),
    MLPClassifier(hidden_layer_sizes=(8,), max_epochs=30, random_state=0),
]


@pytest.mark.parametrize("est", PROBA_MODELS, ids=repr)
def test_predict_proba_is_a_distribution_over_classes(est):
    est.fit(X, Y_CLF)
    Q = np.random.default_rng(7).normal(size=(25, 4))
    proba = est.predict_proba(Q)
    assert proba.shape == (25, 3)
    assert np.all((proba >= 0) & (proba <= 1))
    np.testing.assert_allclose(proba.sum(axis=1), 1.0, atol=1e-12)
    np.testing.assert_array_equal(
        est.classes_[np.argmax(proba, axis=1)], est.predict(Q)
    )


# --------------------------------------------------------------------------
# Determinism
# --------------------------------------------------------------------------


def test_dbscan_refit_is_identical():
    a = DBSCAN(eps=0.9, min_samples=4).fit(X)
    b = DBSCAN(eps=0.9, min_samples=4).fit(X)
    np.testing.assert_array_equal(a.labels_, b.labels_)
    np.testing.assert_array_equal(a.core_sample_indices_, b.core_sample_indices_)


def test_pca_refit_is_identical():
    a = PCA(n_components=3).fit(X)
    b = PCA(n_components=3).fit(X)
    np.testing.assert_array_equal(a.components_, b.components_)
    np.testing.assert_array_equal(a.transform(X), b.transform(X))


# Each entry builds an estimator from a seed and returns an array that
# depends on the random draws made during fit.
_UNIFORM = np.random.default_rng(0).uniform(size=(120, 2))
_Q = np.random.default_rng(1).normal(size=(40, 4))
SEEDED = {
    "KMeans": lambda s: (
        KMeans(n_clusters=6, n_init=1, random_state=s).fit(_UNIFORM).cluster_centers_
    ),
    "RandomForestClassifier": lambda s: (
        RandomForestClassifier(n_estimators=5, random_state=s)
        .fit(X, Y_CLF)
        .predict_proba(X)
    ),
    "RandomForestRegressor": lambda s: (
        RandomForestRegressor(n_estimators=5, random_state=s).fit(X, Y_REG).predict(X)
    ),
    "GradientBoostingRegressor": lambda s: (
        GradientBoostingRegressor(n_estimators=10, subsample=0.5, random_state=s)
        .fit(X, Y_REG)
        .predict(X)
    ),
    "MLPClassifier": lambda s: (
        MLPClassifier(hidden_layer_sizes=(8,), max_epochs=10, random_state=s)
        .fit(X, Y_CLF)
        .predict_proba(X)
    ),
    "DecisionTreeClassifier": lambda s: (
        DecisionTreeClassifier(max_depth=3, max_features=1, random_state=s)
        .fit(X, Y_CLF)
        .predict_proba(_Q)
    ),
    "DecisionTreeRegressor": lambda s: (
        DecisionTreeRegressor(max_depth=3, max_features=1, random_state=s)
        .fit(X, Y_REG)
        .predict(_Q)
    ),
}


@pytest.mark.parametrize("name", SEEDED)
def test_same_int_seed_gives_identical_results(name):
    np.testing.assert_array_equal(SEEDED[name](3), SEEDED[name](3))


@pytest.mark.parametrize("name", SEEDED)
def test_different_seeds_give_different_results(name):
    assert not np.array_equal(SEEDED[name](3), SEEDED[name](4))


def test_check_random_state_turns_an_int_into_default_rng():
    a = check_random_state(11).normal(size=5)
    b = np.random.default_rng(11).normal(size=5)
    np.testing.assert_array_equal(a, b)
    gen = np.random.default_rng(0)
    assert check_random_state(gen) is gen


@pytest.mark.parametrize("name", SEEDED)
def test_fresh_generator_matches_int_seed(name):
    # check_random_state(int) is np.random.default_rng(int), so a fresh
    # generator with the same seed must give the same fit.
    np.testing.assert_array_equal(
        SEEDED[name](3), SEEDED[name](np.random.default_rng(3))
    )


def test_reused_generator_advances_between_fits():
    # A Generator is used as given (not copied), so a second fit with the same
    # object continues the random stream and gives a different forest.
    gen = np.random.default_rng(3)
    forest = RandomForestRegressor(n_estimators=5, random_state=gen)
    first = forest.fit(X, Y_REG).predict(X)
    second = forest.fit(X, Y_REG).predict(X)
    assert not np.array_equal(first, second)


@pytest.mark.parametrize("bad", [1.5, "seed", np.random.RandomState(0)])
def test_invalid_random_state_raises(bad):
    with pytest.raises(TypeError, match="random_state"):
        RandomForestRegressor(n_estimators=2, random_state=bad).fit(X, Y_REG)
