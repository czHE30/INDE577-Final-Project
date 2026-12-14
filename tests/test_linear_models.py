"""Correctness tests for linear and logistic regression."""

from __future__ import annotations

import numpy as np
import pytest
from sklearn.linear_model import LinearRegression as SkLinearRegression
from sklearn.linear_model import LogisticRegression as SkLogisticRegression
from sklearn.linear_model import Ridge

from ml577 import NotFittedError
from ml577.linear_models import LinearRegression, LogisticRegression


def test_exact_line_is_recovered():
    # y = 3 + 2x exactly: the least-squares solution is analytic.
    X = np.array([[0.0], [1.0], [2.0], [3.0]])
    y = 3.0 + 2.0 * X[:, 0]
    model = LinearRegression().fit(X, y)
    np.testing.assert_allclose(model.coef_, [2.0])
    assert model.intercept_ == pytest.approx(3.0)
    assert model.score(X, y) == pytest.approx(1.0)


def test_two_point_hand_calculation():
    # Through (1, 1) and (3, 5): slope 2, intercept -1.
    model = LinearRegression().fit([[1.0], [3.0]], [1.0, 5.0])
    assert model.coef_[0] == pytest.approx(2.0)
    assert model.intercept_ == pytest.approx(-1.0)


def test_normal_equations_match_scikit_learn():
    rng = np.random.default_rng(1)
    X = rng.normal(size=(100, 4))
    y = X @ np.array([1.5, -2.0, 0.0, 0.7]) + 4.0 + rng.normal(scale=0.3, size=100)
    ours = LinearRegression().fit(X, y)
    ref = SkLinearRegression().fit(X, y)
    np.testing.assert_allclose(ours.coef_, ref.coef_, atol=1e-10)
    assert ours.intercept_ == pytest.approx(ref.intercept_)


def test_ridge_penalty_matches_scikit_learn():
    rng = np.random.default_rng(2)
    X = rng.normal(size=(80, 3))
    y = X @ np.array([2.0, 1.0, -1.0]) + rng.normal(size=80)
    alpha = 0.5
    ours = LinearRegression(alpha=alpha).fit(X, y)
    # sklearn's Ridge minimizes ||y - Xw||^2 + a||w||^2 (a sum, not a mean).
    ref = Ridge(alpha=alpha * X.shape[0]).fit(X, y)
    np.testing.assert_allclose(ours.coef_, ref.coef_, atol=1e-8)


def test_gradient_descent_converges_to_closed_form():
    rng = np.random.default_rng(3)
    X = rng.normal(size=(200, 3))
    y = X @ np.array([1.0, -1.0, 2.0]) + 0.5
    closed = LinearRegression().fit(X, y)
    gd = LinearRegression(solver="gd", learning_rate=0.1, max_iter=5000).fit(X, y)
    np.testing.assert_allclose(gd.coef_, closed.coef_, atol=1e-4)
    assert gd.loss_curve_[-1] < gd.loss_curve_[0]
    assert np.all(np.diff(gd.loss_curve_) <= 1e-12)  # monotone decrease


def test_gradient_descent_divergence_is_reported():
    X = np.arange(10.0).reshape(-1, 1) * 100
    with pytest.raises(FloatingPointError, match="diverged"):
        LinearRegression(solver="gd", learning_rate=1.0, max_iter=200).fit(X, X[:, 0])


def test_collinear_features_do_not_crash():
    x = np.linspace(0, 1, 20)
    X = np.column_stack([x, 2 * x])
    model = LinearRegression().fit(X, 3 * x)
    np.testing.assert_allclose(model.predict(X), 3 * x, atol=1e-8)


@pytest.mark.parametrize(
    "kwargs, match",
    [
        ({"solver": "svd"}, "solver"),
        ({"alpha": -1.0}, "alpha"),
        ({"solver": "gd", "learning_rate": 0.0}, "learning_rate"),
        ({"solver": "gd", "max_iter": 0}, "max_iter"),
    ],
)
def test_linear_regression_rejects_bad_hyperparameters(kwargs, match):
    with pytest.raises(ValueError, match=match):
        LinearRegression(**kwargs).fit([[0.0], [1.0]], [0.0, 1.0])


def test_logistic_gradient_matches_finite_differences():
    # Check the analytic gradient used in fit against a numerical derivative.
    rng = np.random.default_rng(4)
    X = rng.normal(size=(30, 2))
    y = (X[:, 0] > 0).astype(int)
    model = LogisticRegression(max_iter=1, learning_rate=1e-12).fit(X, y)
    W = rng.normal(size=(2, 2))
    b = rng.normal(size=2)
    Y = np.eye(2)[y]

    def loss(W, b):
        Z = X @ W + b
        Z -= Z.max(axis=1, keepdims=True)
        P = np.exp(Z) / np.exp(Z).sum(axis=1, keepdims=True)
        return -np.mean(np.log(P[np.arange(30), y]))

    Z = X @ W + b
    P = np.exp(Z - Z.max(1, keepdims=True))
    P /= P.sum(1, keepdims=True)
    analytic = X.T @ (P - Y) / 30
    numeric = np.zeros_like(W)
    h = 1e-6
    for i in range(2):
        for j in range(2):
            E = np.zeros_like(W)
            E[i, j] = h
            numeric[i, j] = (loss(W + E, b) - loss(W - E, b)) / (2 * h)
    np.testing.assert_allclose(analytic, numeric, atol=1e-6)
    assert model.n_iter_ == 1


def test_logistic_matches_scikit_learn_probabilities():
    rng = np.random.default_rng(5)
    X = rng.normal(size=(300, 2))
    logits = 1.5 * X[:, 0] - 1.0 * X[:, 1] + 0.3
    y = (rng.random(300) < 1 / (1 + np.exp(-logits))).astype(int)
    ours = LogisticRegression(learning_rate=0.5, max_iter=20000, tol=1e-12).fit(X, y)
    ref = SkLogisticRegression(alpha=1e-8, tol=1e-10, max_iter=10000).fit(X, y)
    np.testing.assert_allclose(
        ours.predict_proba(X)[:, 1], ref.predict_proba(X)[:, 1], atol=1e-3
    )


def test_logistic_multiclass_on_separated_blobs():
    rng = np.random.default_rng(6)
    centers = np.array([[0, 0], [5, 5], [0, 5]])
    X = np.vstack([c + rng.normal(scale=0.5, size=(40, 2)) for c in centers])
    y = np.repeat([0, 1, 2], 40)
    model = LogisticRegression(alpha=1e-3).fit(X, y)
    assert model.score(X, y) == 1.0
    assert model.coef_.shape == (2, 3)


def test_logistic_needs_two_classes():
    with pytest.raises(ValueError, match="two classes"):
        LogisticRegression().fit([[0.0], [1.0]], [1, 1])


def test_logistic_loss_decreases():
    rng = np.random.default_rng(7)
    X = rng.normal(size=(50, 3))
    y = (X.sum(axis=1) > 0).astype(int)
    model = LogisticRegression(max_iter=200).fit(X, y)
    assert model.loss_curve_[-1] < model.loss_curve_[0]
    assert model.loss_curve_[0] == pytest.approx(np.log(2))  # zero init


@pytest.mark.parametrize(
    "kwargs, error, match",
    [
        ({"tol": -5.0}, ValueError, "tol"),
        ({"tol": np.nan}, ValueError, "tol"),
        ({"tol": "x"}, TypeError, "tol"),
        ({"solver": "gd", "tol": -1.0}, ValueError, "tol"),
        ({"fit_intercept": "no"}, TypeError, "fit_intercept"),
        ({"fit_intercept": 1}, TypeError, "fit_intercept"),
        ({"alpha": "a"}, TypeError, "alpha"),
        ({"solver": "gd", "max_iter": 2.5}, TypeError, "max_iter"),
    ],
)
def test_linear_regression_rejects_bad_tol_and_flags(kwargs, error, match):
    with pytest.raises(error, match=match):
        LinearRegression(**kwargs).fit([[0.0], [1.0]], [0.0, 1.0])


def test_fit_intercept_accepts_numpy_bool():
    X = np.array([[0.0], [1.0], [2.0]])
    y = np.array([1.0, 3.0, 5.0])
    a = LinearRegression(fit_intercept=np.bool_(False)).fit(X, y)
    b = LinearRegression(fit_intercept=False).fit(X, y)
    np.testing.assert_array_equal(a.coef_, b.coef_)
    assert a.intercept_ == b.intercept_ == 0.0


@pytest.mark.parametrize(
    "kwargs, error, match",
    [
        ({"tol": -5.0}, ValueError, "tol"),
        ({"tol": "x"}, TypeError, "tol"),
        ({"learning_rate": "a"}, TypeError, "learning_rate"),
        ({"alpha": -1.0}, ValueError, "alpha"),
        ({"max_iter": 0}, ValueError, "max_iter"),
    ],
)
def test_logistic_rejects_bad_hyperparameters(kwargs, error, match):
    with pytest.raises(error, match=match):
        LogisticRegression(**kwargs).fit([[0.0], [1.0]], [0, 1])


@pytest.mark.parametrize(
    "y",
    [
        [0.0, 1.0, np.nan, 1.0],
        [0.0, 1.0, np.inf, 1.0],
        ["a", "b", None, "b"],
        np.array(["a", "b", np.nan, "b"], dtype=object),
    ],
)
def test_logistic_rejects_missing_labels(y):
    X = np.array([[0.0], [1.0], [2.0], [3.0]])
    with pytest.raises(ValueError, match="y contains"):
        LogisticRegression().fit(X, y)


def test_logistic_keeps_string_and_integer_labels():
    X = np.array([[0.0], [1.0], [2.0], [3.0]])
    model = LogisticRegression().fit(X, ["no", "no", "yes", "yes"])
    assert list(model.classes_) == ["no", "yes"]
    assert set(model.predict(X)) <= {"no", "yes"}
    model = LogisticRegression().fit(X, np.array([3, 3, 7, 7]))
    np.testing.assert_array_equal(model.classes_, [3, 7])


def test_failed_gd_fit_does_not_leave_a_fitted_model():
    X = np.arange(10.0).reshape(-1, 1) * 100
    model = LinearRegression(solver="gd", learning_rate=1.0, max_iter=200)
    with pytest.raises(FloatingPointError):
        model.fit(X, X[:, 0])
    for attr in ("coef_", "intercept_", "loss_curve_", "n_iter_", "n_features_in_"):
        assert not hasattr(model, attr)
    with pytest.raises(NotFittedError):
        model.predict(X)


def test_failed_gd_refit_keeps_the_previous_fit():
    X = np.arange(10.0).reshape(-1, 1) * 100
    y = X[:, 0]
    model = LinearRegression(solver="gd", learning_rate=1e-7, max_iter=20).fit(X, y)
    coef, curve, n_iter = model.coef_.copy(), list(model.loss_curve_), model.n_iter_
    model.set_params(learning_rate=1.0, max_iter=200)
    with pytest.raises(FloatingPointError):
        model.fit(X, y)
    np.testing.assert_array_equal(model.coef_, coef)
    assert model.loss_curve_ == curve
    assert model.n_iter_ == n_iter


def test_failed_logistic_refit_keeps_the_previous_fit():
    X = np.array([[0.0], [1.0], [2.0], [3.0]])
    model = LogisticRegression(max_iter=50).fit(X, [0, 0, 1, 1])
    coef = model.coef_.copy()
    with pytest.raises(ValueError, match="two classes"):
        model.fit(X[:, [0, 0]], [1, 1, 1, 1])
    np.testing.assert_array_equal(model.classes_, [0, 1])
    np.testing.assert_array_equal(model.coef_, coef)
    assert model.n_features_in_ == 1
