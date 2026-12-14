"""Correctness tests for the multilayer perceptron."""

from __future__ import annotations

import numpy as np
import pytest

from ml577 import NotFittedError
from ml577.neural_networks import MLPClassifier
from ml577.neural_networks._mlp import _softmax


def _numerical_gradient(model, X, y_idx, layer, i, j, h=1e-6):
    W = model.coefs_[layer]
    old = W[i, j]
    W[i, j] = old + h
    up = model._loss(model._forward(X)[1][-1], y_idx)
    W[i, j] = old - h
    down = model._loss(model._forward(X)[1][-1], y_idx)
    W[i, j] = old
    return (up - down) / (2 * h)


@pytest.mark.parametrize("activation", ["tanh", "sigmoid"])
def test_backpropagation_matches_finite_differences(activation):
    rng = np.random.default_rng(0)
    X = rng.normal(size=(12, 3))
    y = rng.integers(0, 3, size=12)
    model = MLPClassifier(
        hidden_layer_sizes=(4, 3),
        activation=activation,
        max_epochs=1,
        learning_rate=1e-12,
        alpha=0.01,
        momentum=0.0,
        random_state=0,
    ).fit(X, y)
    _, y_idx = np.unique(y, return_inverse=True)

    # Analytic gradients from one full-batch backward pass.
    Z, A = model._forward(X)
    Y = np.eye(3)[y_idx]
    delta = (A[-1] - Y) / X.shape[0]
    _, act_grad = {
        "tanh": (None, lambda z: 1 - np.tanh(z) ** 2),
        "sigmoid": (
            None,
            lambda z: (1 / (1 + np.exp(-z))) * (1 - 1 / (1 + np.exp(-z))),
        ),
    }[activation]
    grads = [None] * len(model.coefs_)
    for layer in range(len(model.coefs_) - 1, -1, -1):
        grads[layer] = A[layer].T @ delta + model.alpha * model.coefs_[layer]
        if layer > 0:
            delta = (delta @ model.coefs_[layer].T) * act_grad(Z[layer - 1])

    for layer in range(len(model.coefs_)):
        for i, j in [(0, 0), (1, 1)]:
            numeric = _numerical_gradient(model, X, y_idx, layer, i, j)
            assert grads[layer][i, j] == pytest.approx(numeric, abs=1e-6)


def test_softmax_rows_sum_to_one_and_are_stable():
    Z = np.array([[1000.0, 1000.0], [0.0, np.log(3.0)]])
    P = _softmax(Z)
    np.testing.assert_allclose(P.sum(axis=1), 1.0)
    np.testing.assert_allclose(P[0], [0.5, 0.5])
    np.testing.assert_allclose(P[1], [0.25, 0.75])


def test_learns_xor_which_no_linear_model_can():
    X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]], dtype=float)
    y = np.array([0, 1, 1, 0])
    model = MLPClassifier(
        hidden_layer_sizes=(8,),
        activation="tanh",
        learning_rate=0.1,
        max_epochs=2000,
        batch_size=4,
        alpha=0.0,
        n_iter_no_change=2000,
        random_state=1,
    ).fit(X, y)
    np.testing.assert_array_equal(model.predict(X), y)


def test_weight_shapes_follow_architecture():
    rng = np.random.default_rng(2)
    model = MLPClassifier(hidden_layer_sizes=(5, 4), max_epochs=2, random_state=0)
    model.fit(rng.normal(size=(20, 3)), rng.integers(0, 3, size=20))
    assert [W.shape for W in model.coefs_] == [(3, 5), (5, 4), (4, 3)]
    assert [b.shape for b in model.intercepts_] == [(5,), (4,), (3,)]


def test_same_seed_same_network_different_seed_different_network():
    rng = np.random.default_rng(3)
    X, y = rng.normal(size=(30, 2)), rng.integers(0, 2, size=30)
    a = MLPClassifier(max_epochs=5, random_state=7).fit(X, y)
    b = MLPClassifier(max_epochs=5, random_state=7).fit(X, y)
    c = MLPClassifier(max_epochs=5, random_state=8).fit(X, y)
    np.testing.assert_array_equal(a.coefs_[0], b.coefs_[0])
    assert not np.allclose(a.coefs_[0], c.coefs_[0])


@pytest.mark.parametrize(
    "kwargs, match",
    [
        ({"activation": "softsign"}, "activation"),
        ({"hidden_layer_sizes": ()}, "at least one"),
        ({"hidden_layer_sizes": (0,)}, "hidden layer size"),
        ({"momentum": 1.0}, "momentum"),
        ({"learning_rate": -0.1}, "learning_rate"),
    ],
)
def test_rejects_bad_hyperparameters(kwargs, match):
    with pytest.raises(ValueError, match=match):
        MLPClassifier(**kwargs).fit([[0.0], [1.0]], [0, 1])


@pytest.mark.parametrize(
    "kwargs, error, match",
    [
        ({"momentum": "a"}, TypeError, "momentum"),
        ({"momentum": -0.1}, ValueError, "momentum"),
        ({"momentum": np.nan}, ValueError, "momentum"),
        ({"tol": "x"}, TypeError, "tol"),
        ({"tol": -5.0}, ValueError, "tol"),
        ({"hidden_layer_sizes": "64"}, TypeError, "hidden_layer_sizes"),
        ({"hidden_layer_sizes": None}, TypeError, "hidden_layer_sizes"),
        ({"hidden_layer_sizes": 0}, ValueError, "hidden_layer_sizes"),
        ({"hidden_layer_sizes": True}, TypeError, "hidden_layer_sizes"),
        ({"hidden_layer_sizes": (8, 0)}, ValueError, r"hidden_layer_sizes\[1\]"),
        ({"hidden_layer_sizes": (8, 2.5)}, TypeError, r"hidden_layer_sizes\[1\]"),
        ({"batch_size": 0}, ValueError, "batch_size"),
        ({"batch_size": 2.5}, TypeError, "batch_size"),
        ({"max_epochs": 0}, ValueError, "max_epochs"),
        ({"n_iter_no_change": 0}, ValueError, "n_iter_no_change"),
        ({"alpha": -1.0}, ValueError, "alpha"),
        ({"learning_rate": "fast"}, TypeError, "learning_rate"),
        ({"activation": ["relu"]}, ValueError, "activation"),
    ],
)
def test_rejects_bad_hyperparameter_types_and_ranges(kwargs, error, match):
    with pytest.raises(error, match=match):
        MLPClassifier(**kwargs).fit([[0.0], [1.0]], [0, 1])


def test_int_hidden_layer_sizes_means_one_layer():
    rng = np.random.default_rng(3)
    X = rng.normal(size=(30, 2))
    y = (X[:, 0] > 0).astype(int)
    kw = {"max_epochs": 5, "random_state": 0}
    a = MLPClassifier(hidden_layer_sizes=5, **kw).fit(X, y)
    b = MLPClassifier(hidden_layer_sizes=(5,), **kw).fit(X, y)
    c = MLPClassifier(hidden_layer_sizes=[5], **kw).fit(X, y)
    assert [W.shape for W in a.coefs_] == [(2, 5), (5, 2)]
    for other in (b, c):
        for Wa, Wo in zip(a.coefs_, other.coefs_, strict=True):
            np.testing.assert_array_equal(Wa, Wo)


@pytest.mark.parametrize("bad", [np.nan, None])
def test_rejects_missing_labels(bad):
    y = np.array([0, 1, bad, 1], dtype=object if bad is None else float)
    with pytest.raises(ValueError, match="y contains"):
        MLPClassifier().fit(np.arange(4.0).reshape(-1, 1), y)


def _diverging_settings():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(40, 3))
    y = (X[:, 0] > 0).astype(int)
    kw = {"hidden_layer_sizes": (4,), "max_epochs": 50, "n_iter_no_change": 50}
    return X, y, kw


def test_diverged_fit_does_not_leave_a_fitted_model():
    X, y, kw = _diverging_settings()
    model = MLPClassifier(learning_rate=1e6, random_state=0, **kw)
    with np.errstate(all="ignore"), pytest.raises(FloatingPointError):
        model.fit(X, y)
    for attr in ("coefs_", "intercepts_", "classes_", "loss_curve_", "n_iter_"):
        assert not hasattr(model, attr)
    with pytest.raises(NotFittedError):
        model.predict(X)


def test_diverged_refit_keeps_the_previous_fit():
    X, y, kw = _diverging_settings()
    model = MLPClassifier(learning_rate=0.05, random_state=0, **kw).fit(X, y)
    coefs = [W.copy() for W in model.coefs_]
    curve, pred = list(model.loss_curve_), model.predict(X)
    model.set_params(learning_rate=1e6)
    with np.errstate(all="ignore"), pytest.raises(FloatingPointError):
        model.fit(X, y)
    for W, W_old in zip(model.coefs_, coefs, strict=True):
        np.testing.assert_array_equal(W, W_old)
    assert model.loss_curve_ == curve
    np.testing.assert_array_equal(model.predict(X), pred)
