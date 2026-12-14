"""Correctness tests for classification and regression trees."""

from __future__ import annotations

import numpy as np
import pytest
from sklearn.tree import DecisionTreeClassifier as SkDTC
from sklearn.tree import DecisionTreeRegressor as SkDTR

from ml577.trees import DecisionTreeClassifier, DecisionTreeRegressor
from ml577.trees._cart import _entropy, _gini


def test_impurity_formulas_by_hand():
    counts = np.array([[5.0, 5.0], [10.0, 0.0], [2.0, 6.0]])
    n = counts.sum(axis=1)
    np.testing.assert_allclose(_gini(counts, n), [0.5, 0.0, 1 - (0.25**2 + 0.75**2)])
    np.testing.assert_allclose(
        _entropy(counts, n), [1.0, 0.0, -(0.25 * np.log2(0.25) + 0.75 * np.log2(0.75))]
    )


def test_stump_finds_the_obvious_threshold():
    X = np.array([[1.0], [2.0], [3.0], [10.0], [11.0], [12.0]])
    y = np.array([0, 0, 0, 1, 1, 1])
    tree = DecisionTreeClassifier(max_depth=1).fit(X, y)
    assert tree.tree_.feature[0] == 0
    assert tree.tree_.threshold[0] == pytest.approx(6.5)  # midpoint of 3 and 10
    assert tree.get_n_leaves() == 2
    np.testing.assert_array_equal(tree.predict(X), y)


def test_regression_stump_predicts_group_means():
    X = np.array([[0.0], [1.0], [2.0], [3.0]])
    y = np.array([1.0, 1.0, 5.0, 7.0])
    tree = DecisionTreeRegressor(max_depth=1).fit(X, y)
    # Best split separates {0, 1} from {2, 3}: SSE 0 + 2 is the minimum.
    np.testing.assert_allclose(tree.predict(X), [1.0, 1.0, 6.0, 6.0])


def test_fully_grown_tree_fits_training_data():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(100, 4))
    y = rng.integers(0, 3, size=100)
    tree = DecisionTreeClassifier().fit(X, y)
    assert tree.score(X, y) == 1.0


@pytest.mark.parametrize("criterion", ["gini", "entropy"])
def test_classifier_matches_scikit_learn(criterion):
    rng = np.random.default_rng(1)
    X = rng.normal(size=(200, 3))
    y = ((X[:, 0] > 0.2) ^ (X[:, 1] < -0.3)).astype(int)
    ours = DecisionTreeClassifier(criterion=criterion, max_depth=4).fit(X, y)
    ref = SkDTC(criterion=criterion, max_depth=4, random_state=0).fit(X, y)
    Q = rng.normal(size=(100, 3))
    # Same greedy algorithm, so predictions agree (ties may differ rarely).
    assert np.mean(ours.predict(Q) == ref.predict(Q)) > 0.97
    assert ours.score(X, y) == pytest.approx(ref.score(X, y))


def test_regressor_matches_scikit_learn():
    rng = np.random.default_rng(2)
    X = rng.uniform(-3, 3, size=(300, 2))
    y = np.sin(X[:, 0]) + 0.1 * X[:, 1] + rng.normal(scale=0.1, size=300)
    ours = DecisionTreeRegressor(max_depth=5, min_samples_leaf=3).fit(X, y)
    ref = SkDTR(max_depth=5, min_samples_leaf=3, random_state=0).fit(X, y)
    np.testing.assert_allclose(ours.predict(X), ref.predict(X), atol=1e-10)
    np.testing.assert_allclose(
        ours.feature_importances_, ref.feature_importances_, atol=1e-10
    )


def test_depth_and_leaf_size_limits_are_respected():
    rng = np.random.default_rng(3)
    X = rng.normal(size=(150, 3))
    y = rng.normal(size=150)
    tree = DecisionTreeRegressor(max_depth=3, min_samples_leaf=10).fit(X, y)
    assert tree.get_depth() <= 3
    leaves = tree.tree_.feature == -1
    assert tree.tree_.n_samples[leaves].min() >= 10
    assert tree.tree_.n_samples[0] == 150


def test_constant_target_gives_single_leaf():
    X = np.arange(10.0).reshape(-1, 1)
    tree = DecisionTreeClassifier().fit(X, np.ones(10))
    assert tree.tree_.node_count == 1


def test_feature_importances_point_to_the_informative_feature():
    rng = np.random.default_rng(4)
    X = rng.normal(size=(200, 3))
    y = (X[:, 2] > 0).astype(int)
    tree = DecisionTreeClassifier(max_depth=3).fit(X, y)
    assert np.argmax(tree.feature_importances_) == 2
    assert tree.feature_importances_.sum() == pytest.approx(1.0)


def test_max_features_with_seed_is_reproducible():
    rng = np.random.default_rng(5)
    X = rng.normal(size=(80, 6))
    y = rng.integers(0, 2, size=80)
    a = DecisionTreeClassifier(max_features="sqrt", random_state=3).fit(X, y)
    b = DecisionTreeClassifier(max_features="sqrt", random_state=3).fit(X, y)
    np.testing.assert_array_equal(a.tree_.feature, b.tree_.feature)


def test_export_text_mentions_feature_names():
    X = np.array([[1.0], [2.0], [10.0], [11.0]])
    tree = DecisionTreeClassifier(max_depth=1).fit(X, ["low", "low", "high", "high"])
    text = tree.export_text(feature_names=["price"])
    assert "price <= 6.000" in text and "'high'" in text


@pytest.mark.parametrize(
    "kwargs, match",
    [
        ({"criterion": "mse"}, "criterion"),
        ({"max_depth": 0}, "max_depth"),
        ({"min_samples_split": 1}, "min_samples_split"),
        ({"max_features": 2.0}, "max_features"),
        ({"max_features": "half"}, "max_features"),
    ],
)
def test_rejects_bad_hyperparameters(kwargs, match):
    with pytest.raises(ValueError, match=match):
        DecisionTreeClassifier(**kwargs).fit([[0.0], [1.0]], [0, 1])


@pytest.mark.parametrize("Tree", [DecisionTreeClassifier, DecisionTreeRegressor])
def test_bad_hyperparameters_on_refit_keep_the_previous_tree(Tree):
    rng = np.random.default_rng(5)
    X = rng.normal(size=(40, 3))
    y = (X[:, 0] > 0).astype(int)
    tree = Tree(max_depth=2).fit(X, y)
    pred = tree.predict(X)
    with pytest.raises(ValueError, match="max_features"):
        tree.set_params(max_features=3).fit(X[:, :2], 1 - y)
    assert tree.n_features_in_ == 3
    np.testing.assert_array_equal(tree.predict(X), pred)
    if hasattr(tree, "classes_"):
        np.testing.assert_array_equal(tree.classes_, [0, 1])
