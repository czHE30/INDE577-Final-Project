"""Contract tests that every estimator in the package must satisfy."""

from __future__ import annotations

import numpy as np
import pytest

from ml577 import NotFittedError
from ml577.clustering import DBSCAN, KMeans
from ml577.decomposition import PCA
from ml577.ensembles import (
    GradientBoostingRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)
from ml577.linear_models import LinearRegression, LogisticRegression
from ml577.neighbors import KNeighborsClassifier, KNeighborsRegressor
from ml577.neural_networks import MLPClassifier
from ml577.trees import DecisionTreeClassifier, DecisionTreeRegressor

RNG = np.random.default_rng(0)
X = RNG.normal(size=(60, 3))
Y_REG = X @ np.array([1.0, -2.0, 0.5]) + 0.1 * RNG.normal(size=60)
Y_CLF = (X[:, 0] + X[:, 1] > 0).astype(int)

REGRESSORS = [
    LinearRegression(),
    LinearRegression(solver="gd", learning_rate=0.1, max_iter=500),
    KNeighborsRegressor(n_neighbors=3),
    DecisionTreeRegressor(max_depth=3),
    RandomForestRegressor(n_estimators=5, random_state=0),
    GradientBoostingRegressor(n_estimators=10, random_state=0),
]
CLASSIFIERS = [
    LogisticRegression(),
    KNeighborsClassifier(n_neighbors=3),
    DecisionTreeClassifier(max_depth=3),
    RandomForestClassifier(n_estimators=5, random_state=0),
    MLPClassifier(hidden_layer_sizes=(8,), max_epochs=20, random_state=0),
]
SUPERVISED = REGRESSORS + CLASSIFIERS


def _target(est):
    return Y_CLF if est in CLASSIFIERS else Y_REG


@pytest.mark.parametrize("est", SUPERVISED, ids=repr)
def test_predict_before_fit_raises(est):
    fresh = type(est)(**est.get_params())
    with pytest.raises(NotFittedError):
        fresh.predict(X)


@pytest.mark.parametrize("est", SUPERVISED, ids=repr)
def test_fit_returns_self_and_prediction_shape(est):
    assert est.fit(X, _target(est)) is est
    pred = est.predict(X[:7])
    assert pred.shape == (7,)


@pytest.mark.parametrize("est", SUPERVISED, ids=repr)
def test_wrong_number_of_features_raises(est):
    est.fit(X, _target(est))
    with pytest.raises(ValueError, match="features"):
        est.predict(X[:, :2])


@pytest.mark.parametrize("est", SUPERVISED, ids=repr)
def test_invalid_inputs_raise(est):
    bad = X.copy()
    bad[0, 0] = np.nan
    with pytest.raises(ValueError, match="NaN"):
        type(est)(**est.get_params()).fit(bad, _target(est))
    with pytest.raises(ValueError, match="2-dimensional"):
        type(est)(**est.get_params()).fit(X[:, 0], _target(est))
    with pytest.raises(ValueError, match="inconsistent"):
        type(est)(**est.get_params()).fit(X, _target(est)[:-1])


@pytest.mark.parametrize("est", SUPERVISED, ids=repr)
def test_refitting_is_deterministic(est):
    a = type(est)(**est.get_params()).fit(X, _target(est)).predict(X)
    b = type(est)(**est.get_params()).fit(X, _target(est)).predict(X)
    np.testing.assert_array_equal(a, b)


@pytest.mark.parametrize("est", REGRESSORS, ids=repr)
def test_regressors_beat_the_mean(est):
    assert est.fit(X, Y_REG).score(X, Y_REG) > 0.5


@pytest.mark.parametrize("est", CLASSIFIERS, ids=repr)
def test_classifiers_learn_and_keep_label_types(est):
    labels = np.where(Y_CLF == 1, "yes", "no")
    est = type(est)(**est.get_params()).fit(X, labels)
    pred = est.predict(X)
    assert set(pred) <= {"yes", "no"}
    assert np.mean(pred == labels) > 0.8
    if hasattr(est, "predict_proba"):
        proba = est.predict_proba(X)
        assert proba.shape == (60, 2)
        np.testing.assert_allclose(proba.sum(axis=1), 1.0)
        assert np.all((proba >= 0) & (proba <= 1))


def test_get_and_set_params_round_trip():
    est = DecisionTreeClassifier(max_depth=4)
    assert est.get_params()["max_depth"] == 4
    est.set_params(max_depth=2)
    assert est.max_depth == 2
    assert "max_depth=2" in repr(est)
    with pytest.raises(ValueError, match="Invalid parameter"):
        est.set_params(depth=3)


@pytest.mark.parametrize(
    "est",
    [PCA(n_components=2), KMeans(n_clusters=2, random_state=0)],
    ids=repr,
)
def test_unsupervised_transform_before_fit_raises(est):
    with pytest.raises(NotFittedError):
        est.transform(X)


def test_unsupervised_estimators_reject_nan():
    bad = X.copy()
    bad[3, 1] = np.inf
    for est in (PCA(), KMeans(n_clusters=2), DBSCAN()):
        with pytest.raises(ValueError):
            est.fit(bad)


def test_non_numeric_input_raises_type_error():
    with pytest.raises(TypeError, match="numeric"):
        LinearRegression().fit([["a", "b"], ["c", "d"]], [1.0, 2.0])


@pytest.mark.parametrize("est", CLASSIFIERS, ids=repr)
@pytest.mark.parametrize("bad", [np.nan, np.inf, None])
def test_classifiers_reject_missing_labels(est, bad):
    y = Y_CLF.astype(object if bad is None else float)
    y[5] = bad
    with pytest.raises(ValueError, match="y contains"):
        type(est)(**est.get_params()).fit(X, y)
