"""Scores validate their targets, and fitted models do not change after fit."""

from __future__ import annotations

import numpy as np
import pytest

from ml577.ensembles import GradientBoostingRegressor
from ml577.linear_models import LinearRegression, LogisticRegression
from ml577.model_selection import cross_val_score
from ml577.neighbors import KNeighborsClassifier, KNeighborsRegressor
from ml577.neural_networks import MLPClassifier
from ml577.pipeline import make_pipeline
from ml577.preprocessing import StandardScaler


def _regression_data(n=60, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, 3))
    y = X @ np.array([1.5, -2.0, 0.5]) + 0.1 * rng.normal(size=n)
    return X, y


def _classification_data(n=80, seed=1):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, 2))
    y = (X[:, 0] + X[:, 1] > 0).astype(int)
    return X, y


# --- score() follows the same rules for y as fit() -------------------------


def test_regressor_score_accepts_a_column_vector():
    X, y = _regression_data()
    model = LinearRegression().fit(X, y)
    assert model.score(X, y.reshape(-1, 1)) == pytest.approx(model.score(X, y))
    assert model.score(X, y) > 0.99


def test_classifier_score_accepts_a_column_vector():
    X, y = _classification_data()
    model = LogisticRegression().fit(X, y)
    assert model.score(X, y.reshape(-1, 1)) == model.score(X, y)


def test_score_rejects_a_target_of_the_wrong_length():
    X, y = _regression_data()
    model = LinearRegression().fit(X, y)
    with pytest.raises(ValueError, match="inconsistent numbers of samples"):
        model.score(X, y[:1])
    Xc, yc = _classification_data()
    clf = LogisticRegression().fit(Xc, yc)
    with pytest.raises(ValueError, match="inconsistent numbers of samples"):
        clf.score(Xc, yc[:-1])


def test_cross_val_score_with_a_column_vector_target():
    X, y = _regression_data()
    flat = cross_val_score(LinearRegression, X, y, random_state=0)
    column = cross_val_score(LinearRegression, X, y.reshape(-1, 1), random_state=0)
    np.testing.assert_allclose(column, flat)
    assert np.all(flat > 0.99)


# --- set_params after fit does not change a fitted model --------------------


def test_boosting_predictions_ignore_a_later_learning_rate():
    X, y = _regression_data()
    model = GradientBoostingRegressor(n_estimators=20, random_state=0).fit(X, y)
    before = model.predict(X)
    staged_before = list(model.staged_predict(X))[-1]
    model.set_params(learning_rate=1.0)
    np.testing.assert_array_equal(model.predict(X), before)
    np.testing.assert_array_equal(list(model.staged_predict(X))[-1], staged_before)
    assert model.learning_rate_ == 0.1


def test_mlp_predictions_ignore_a_later_activation():
    X, y = _classification_data()
    model = MLPClassifier(hidden_layer_sizes=(8,), max_epochs=50, random_state=0)
    model.fit(X, y)
    before = model.predict_proba(X)
    model.set_params(activation="sigmoid")
    np.testing.assert_array_equal(model.predict_proba(X), before)
    model.set_params(activation="not-an-activation")
    np.testing.assert_array_equal(model.predict_proba(X), before)
    assert model.activation_ == "relu"


@pytest.mark.parametrize("Model", [KNeighborsClassifier, KNeighborsRegressor])
def test_knn_predictions_ignore_later_hyperparameters(Model):
    X, y = _classification_data()
    model = Model(n_neighbors=5, weights="uniform", p=2).fit(X, y)
    before = model.predict(X)
    model.set_params(n_neighbors=0, weights="distance", p=1)
    np.testing.assert_array_equal(model.predict(X), before)
    assert (model.n_neighbors_, model.weights_, model.p_) == (5, "uniform", 2)


def test_pipeline_refit_with_a_regressor_drops_classes():
    X, y = _classification_data()
    pipe = make_pipeline(StandardScaler(), LogisticRegression()).fit(X, y)
    assert hasattr(pipe, "classes_")
    pipe.steps = [("standardscaler", StandardScaler()), ("lr", LinearRegression())]
    pipe.fit(X, y.astype(float))
    assert not hasattr(pipe, "classes_")
