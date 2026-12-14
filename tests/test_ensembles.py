"""Correctness tests for random forests and gradient boosting."""

from __future__ import annotations

import numpy as np
import pytest

from ml577.ensembles import (
    GradientBoostingRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)
from ml577.trees import DecisionTreeRegressor


def _friedman(n, seed):
    rng = np.random.default_rng(seed)
    X = rng.uniform(size=(n, 5))
    y = (
        10 * np.sin(np.pi * X[:, 0] * X[:, 1])
        + 20 * (X[:, 2] - 0.5) ** 2
        + 10 * X[:, 3]
        + 5 * X[:, 4]
        + rng.normal(size=n)
    )
    return X, y


def test_forest_beats_a_single_deep_tree_on_held_out_data():
    X, y = _friedman(400, 0)
    Xt, yt = _friedman(400, 1)
    tree = DecisionTreeRegressor().fit(X, y)
    forest = RandomForestRegressor(n_estimators=50, random_state=0).fit(X, y)
    assert forest.score(Xt, yt) > tree.score(Xt, yt)


def test_one_tree_without_bootstrap_equals_a_decision_tree():
    X, y = _friedman(100, 2)
    forest = RandomForestRegressor(
        n_estimators=1, bootstrap=False, max_features=None, random_state=0
    ).fit(X, y)
    tree = DecisionTreeRegressor().fit(X, y)
    np.testing.assert_allclose(forest.predict(X), tree.predict(X))


def test_forest_classifier_probabilities_and_oob():
    rng = np.random.default_rng(3)
    X = rng.normal(size=(300, 4))
    y = (X[:, 0] + X[:, 1] > 0).astype(int)
    forest = RandomForestClassifier(
        n_estimators=40, oob_score=True, random_state=0
    ).fit(X, y)
    proba = forest.predict_proba(X)
    np.testing.assert_allclose(proba.sum(axis=1), 1.0)
    assert 0.8 < forest.oob_score_ <= 1.0
    assert forest.feature_importances_[:2].sum() > forest.feature_importances_[2:].sum()


def test_forest_handles_a_class_missing_from_a_bootstrap_sample():
    # One very rare class: some bootstrap samples will not contain it.
    X = np.vstack([np.zeros((30, 1)), np.ones((1, 1)) * 5])
    y = np.array([0] * 30 + [1])
    forest = RandomForestClassifier(n_estimators=20, random_state=0).fit(X, y)
    assert forest.predict_proba(X).shape == (31, 2)


def test_forest_seed_controls_randomness():
    X, y = _friedman(120, 4)
    a = RandomForestRegressor(n_estimators=5, random_state=1).fit(X, y).predict(X)
    b = RandomForestRegressor(n_estimators=5, random_state=1).fit(X, y).predict(X)
    c = RandomForestRegressor(n_estimators=5, random_state=2).fit(X, y).predict(X)
    np.testing.assert_array_equal(a, b)
    assert not np.allclose(a, c)


def test_forest_regressor_oob_score_is_reasonable():
    X, y = _friedman(300, 5)
    forest = RandomForestRegressor(n_estimators=40, oob_score=True, random_state=0)
    forest.fit(X, y)
    assert 0.5 < forest.oob_score_ < 1.0


def test_oob_requires_bootstrap():
    with pytest.raises(ValueError, match="bootstrap"):
        RandomForestRegressor(bootstrap=False, oob_score=True).fit(
            [[0.0], [1.0]], [0, 1]
        )


def test_boosting_first_stage_equals_mean_plus_shrunk_tree():
    X, y = _friedman(80, 6)
    gbr = GradientBoostingRegressor(n_estimators=1, learning_rate=0.5, max_depth=2)
    gbr.fit(X, y)
    stump = DecisionTreeRegressor(max_depth=2).fit(X, y - y.mean())
    np.testing.assert_allclose(gbr.predict(X), y.mean() + 0.5 * stump.predict(X))


def test_boosting_training_error_decreases_and_staged_predict_agrees():
    X, y = _friedman(200, 7)
    gbr = GradientBoostingRegressor(n_estimators=50, random_state=0).fit(X, y)
    assert np.all(np.diff(gbr.train_score_) <= 1e-9)
    stages = list(gbr.staged_predict(X))
    assert len(stages) == 50
    np.testing.assert_allclose(stages[-1], gbr.predict(X))


def test_boosting_generalizes_on_friedman():
    X, y = _friedman(500, 8)
    Xt, yt = _friedman(500, 9)
    gbr = GradientBoostingRegressor(n_estimators=200, learning_rate=0.1).fit(X, y)
    assert gbr.score(Xt, yt) > 0.8


def test_stochastic_boosting_is_reproducible():
    X, y = _friedman(100, 10)
    kw = {"n_estimators": 10, "subsample": 0.5, "random_state": 3}
    a = GradientBoostingRegressor(**kw).fit(X, y).predict(X)
    b = GradientBoostingRegressor(**kw).fit(X, y).predict(X)
    np.testing.assert_array_equal(a, b)


@pytest.mark.parametrize(
    "kwargs, match",
    [
        ({"n_estimators": 0}, "n_estimators"),
        ({"learning_rate": 0.0}, "learning_rate"),
        ({"subsample": 1.5}, "subsample"),
    ],
)
def test_boosting_rejects_bad_hyperparameters(kwargs, match):
    with pytest.raises(ValueError, match=match):
        GradientBoostingRegressor(**kwargs).fit([[0.0], [1.0]], [0.0, 1.0])


@pytest.mark.parametrize(
    "kwargs, error, match",
    [
        ({"subsample": "a"}, TypeError, "subsample"),
        ({"subsample": 0.0}, ValueError, "subsample"),
        ({"subsample": np.nan}, ValueError, "subsample"),
        ({"subsample": True}, TypeError, "subsample"),
        ({"min_samples_leaf": 0}, ValueError, "min_samples_leaf"),
        ({"max_depth": 2.5}, TypeError, "max_depth"),
        ({"learning_rate": "a"}, TypeError, "learning_rate"),
        ({"n_estimators": 1.5}, TypeError, "n_estimators"),
    ],
)
def test_boosting_rejects_bad_hyperparameter_types(kwargs, error, match):
    with pytest.raises(error, match=match):
        GradientBoostingRegressor(**kwargs).fit([[0.0], [1.0]], [0.0, 1.0])


@pytest.mark.parametrize("Forest", [RandomForestClassifier, RandomForestRegressor])
@pytest.mark.parametrize(
    "kwargs, match",
    [
        ({"bootstrap": "yes"}, "bootstrap"),
        ({"bootstrap": 1}, "bootstrap"),
        ({"oob_score": "no"}, "oob_score"),
        ({"oob_score": 0}, "oob_score"),
    ],
)
def test_forest_flags_must_be_bool(Forest, kwargs, match):
    with pytest.raises(TypeError, match=match):
        Forest(n_estimators=2, **kwargs).fit([[0.0], [1.0]], [0, 1])


def test_forest_flags_accept_numpy_bool():
    X, y = _friedman(60, 11)
    kw = {"n_estimators": 5, "random_state": 0}
    a = RandomForestRegressor(bootstrap=np.bool_(True), oob_score=np.bool_(True), **kw)
    b = RandomForestRegressor(bootstrap=True, oob_score=True, **kw)
    np.testing.assert_array_equal(a.fit(X, y).predict(X), b.fit(X, y).predict(X))
    assert a.oob_score_ == b.oob_score_


@pytest.mark.parametrize("Forest", [RandomForestClassifier, RandomForestRegressor])
def test_failed_forest_fit_leaves_no_partial_forest(Forest):
    X, y = _friedman(40, 12)
    y = (y > np.median(y)).astype(int)
    forest = Forest(n_estimators=3, max_depth=0)  # invalid depth, found by the trees
    with pytest.raises(ValueError, match="max_depth"):
        forest.fit(X, y)
    assert not hasattr(forest, "estimators_")
    forest.set_params(max_depth=2, random_state=0).fit(X, y)
    pred = forest.predict(X)
    with pytest.raises(ValueError, match="max_depth"):
        forest.set_params(n_estimators=7, max_depth=0).fit(X[:, :2], y)
    assert len(forest.estimators_) == 3
    assert forest.n_features_in_ == 5
    np.testing.assert_array_equal(forest.predict(X), pred)


def test_forest_refit_without_oob_drops_old_oob_score():
    X, y = _friedman(60, 13)
    forest = RandomForestRegressor(n_estimators=5, oob_score=True, random_state=0)
    assert hasattr(forest.fit(X, y), "oob_score_")
    assert not hasattr(forest.set_params(oob_score=False).fit(X, y), "oob_score_")


def test_failed_boosting_refit_keeps_the_previous_fit():
    X, y = _friedman(60, 14)
    gbr = GradientBoostingRegressor(n_estimators=5, random_state=0).fit(X, y)
    pred = gbr.predict(X)
    with pytest.raises(ValueError, match="min_samples_leaf"):
        gbr.set_params(n_estimators=9, min_samples_leaf=0).fit(X[:, :2], y)
    assert len(gbr.estimators_) == 5
    assert gbr.n_features_in_ == 5
    np.testing.assert_array_equal(gbr.predict(X), pred)
