"""Compare the ensembles and K-means with scikit-learn on fixed synthetic data."""

from __future__ import annotations

import numpy as np
import pytest
from sklearn.cluster import KMeans as SkKMeans
from sklearn.datasets import make_classification, make_friedman1
from sklearn.ensemble import GradientBoostingRegressor as SkGBR
from sklearn.ensemble import RandomForestClassifier as SkRFC
from sklearn.ensemble import RandomForestRegressor as SkRFR
from sklearn.metrics import adjusted_rand_score

from ml577.clustering import KMeans
from ml577.ensembles import (
    GradientBoostingRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)
from ml577.trees import DecisionTreeClassifier, DecisionTreeRegressor


def _friedman(n, seed):
    rng = np.random.default_rng(seed)
    # scikit-learn trees store X as float32. Using values that are exact in
    # float32 means both libraries see the same sorted order and thresholds.
    X = rng.uniform(size=(n, 5)).astype(np.float32).astype(float)
    y = (
        10 * np.sin(np.pi * X[:, 0] * X[:, 1])
        + 20 * (X[:, 2] - 0.5) ** 2
        + 10 * X[:, 3]
        + 5 * X[:, 4]
        + rng.normal(size=n)
    )
    return X, y


# --------------------------------------------------------------------------
# Gradient boosting
# --------------------------------------------------------------------------


@pytest.mark.parametrize(
    "kwargs",
    [
        {"n_estimators": 50, "learning_rate": 0.1, "max_depth": 3},
        {"n_estimators": 80, "learning_rate": 0.2, "max_depth": 2},
    ],
)
def test_boosting_matches_scikit_learn_exactly(kwargs):
    # With squared loss and subsample=1 both libraries start from the mean of
    # y, fit each tree to the residuals with the same variance-reduction
    # splits (midpoint thresholds), use leaf means and add lr * tree. The two
    # models are therefore the same up to floating-point rounding.
    # min_samples_leaf=10 keeps leaves large enough that two features never
    # give the same training partition; such ties are broken differently (we
    # keep the first feature, scikit-learn a randomly ordered one).
    X, y = _friedman(400, 0)
    Xt, _ = _friedman(500, 1)
    kw = {**kwargs, "min_samples_leaf": 10}
    ours = GradientBoostingRegressor(subsample=1.0, **kw).fit(X, y)
    ref = SkGBR(loss="squared_error", subsample=1.0, random_state=0, **kw).fit(X, y)
    assert ours.init_ == pytest.approx(float(ref.init_.constant_.ravel()[0]))
    np.testing.assert_allclose(ours.predict(X), ref.predict(X), atol=1e-10)
    np.testing.assert_allclose(ours.predict(Xt), ref.predict(Xt), atol=1e-10)
    np.testing.assert_allclose(ours.train_score_, ref.train_score_, rtol=1e-10)


def test_boosting_with_tiny_leaves_matches_scikit_learn_on_training_data():
    # With min_samples_leaf=1 a deep node can be split by two different
    # features that send exactly the same training rows left. Both choices
    # give the same training predictions, so those must agree exactly, but
    # a few held-out points may fall on different sides. We therefore only
    # require the held-out R^2 to agree closely.
    X, y = _friedman(200, 0)
    Xt, yt = _friedman(500, 1)
    kw = {"n_estimators": 50, "learning_rate": 0.1, "max_depth": 3}
    ours = GradientBoostingRegressor(min_samples_leaf=1, **kw).fit(X, y)
    ref = SkGBR(min_samples_leaf=1, random_state=0, **kw).fit(X, y)
    np.testing.assert_allclose(ours.predict(X), ref.predict(X), atol=1e-10)
    assert ours.score(Xt, yt) == pytest.approx(ref.score(Xt, yt), abs=0.01)


# --------------------------------------------------------------------------
# Random forests
# --------------------------------------------------------------------------


def test_random_forest_classifier_accuracy_close_to_scikit_learn():
    # Forests are random and the two libraries draw different bootstrap
    # samples, so we compare held-out accuracy rather than predictions. Both
    # use 100 trees, sqrt(n_features) features per split and soft voting.
    X, y = make_classification(
        n_samples=600, n_features=8, n_informative=4, random_state=0
    )
    X_tr, y_tr, X_te, y_te = X[:400], y[:400], X[400:], y[400:]
    ours = RandomForestClassifier(n_estimators=100, random_state=0).fit(X_tr, y_tr)
    ref = SkRFC(n_estimators=100, random_state=0).fit(X_tr, y_tr)
    acc_ours, acc_ref = ours.score(X_te, y_te), ref.score(X_te, y_te)
    assert acc_ref > 0.85
    # 0.03 = 6 of the 200 test points.
    assert acc_ours == pytest.approx(acc_ref, abs=0.03)


def test_random_forest_regressor_r2_close_to_scikit_learn():
    # Same idea for regression: both default to all features per split.
    # Across seeds the two R^2 values differed by less than 0.01 here.
    X, y = make_friedman1(n_samples=500, n_features=5, noise=1.0, random_state=0)
    X_tr, y_tr, X_te, y_te = X[:300], y[:300], X[300:], y[300:]
    ours = RandomForestRegressor(n_estimators=30, random_state=0).fit(X_tr, y_tr)
    ref = SkRFR(n_estimators=30, random_state=0).fit(X_tr, y_tr)
    r2_ours, r2_ref = ours.score(X_te, y_te), ref.score(X_te, y_te)
    assert r2_ref > 0.75
    assert r2_ours == pytest.approx(r2_ref, abs=0.03)


def test_forest_without_randomness_equals_one_tree_regressor():
    # bootstrap=False and max_features=None remove both sources of
    # randomness, so every tree is the same deterministic CART tree.
    X, y = _friedman(150, 3)
    Xt, _ = _friedman(50, 4)
    forest = RandomForestRegressor(
        n_estimators=5, bootstrap=False, max_features=None, random_state=0
    ).fit(X, y)
    tree = DecisionTreeRegressor().fit(X, y)
    np.testing.assert_allclose(forest.predict(Xt), tree.predict(Xt), atol=1e-12)


def test_forest_without_randomness_equals_one_tree_classifier():
    rng = np.random.default_rng(5)
    X = rng.normal(size=(150, 4))
    y = (X[:, 0] - X[:, 2] > 0.3).astype(int) + (X[:, 1] > 1.0)
    Xt = rng.normal(size=(50, 4))
    forest = RandomForestClassifier(
        n_estimators=5, bootstrap=False, max_features=None, random_state=0
    ).fit(X, y)
    tree = DecisionTreeClassifier().fit(X, y)
    np.testing.assert_allclose(
        forest.predict_proba(Xt), tree.predict_proba(Xt), atol=1e-12
    )
    np.testing.assert_array_equal(forest.predict(Xt), tree.predict(Xt))


# --------------------------------------------------------------------------
# K-means
# --------------------------------------------------------------------------


def _four_blobs(seed=0):
    rng = np.random.default_rng(seed)
    centers = np.array([[0.0, 0.0], [8.0, 0.0], [0.0, 8.0], [8.0, 8.0]])
    X = np.vstack([c + rng.normal(scale=0.7, size=(60, 2)) for c in centers])
    return X, np.repeat(np.arange(4), 60)


def test_kmeans_matches_scikit_learn_on_separated_blobs():
    # Our KMeans has no option to pass initial centers, so the two runs start
    # from different seeds. On well-separated blobs both should still reach
    # the same partition, and then the centers are the cluster means and the
    # inertia is the same number up to rounding.
    X, y = _four_blobs()
    ours = KMeans(n_clusters=4, random_state=0).fit(X)
    ref = SkKMeans(n_clusters=4, n_init=10, random_state=0).fit(X)
    assert adjusted_rand_score(ref.labels_, ours.labels_) == 1.0
    assert adjusted_rand_score(y, ours.labels_) == 1.0
    assert ours.inertia_ == pytest.approx(ref.inertia_, rel=1e-6)
    # Match each of our clusters to scikit-learn's by shared members.
    mapping = {a: ref.labels_[ours.labels_ == a][0] for a in range(4)}
    matched = ref.cluster_centers_[[mapping[a] for a in range(4)]]
    np.testing.assert_allclose(ours.cluster_centers_, matched, atol=1e-6)
