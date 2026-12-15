"""A fully connected feed-forward neural network trained with backpropagation."""

from __future__ import annotations

import numpy as np

from .._validation import (
    ArrayLike,
    SeedLike,
    check_array,
    check_is_fitted,
    check_n_features,
    check_positive_float,
    check_positive_int,
    check_random_state,
    check_real,
    check_X_y,
)
from ..base import BaseEstimator, ClassifierMixin

__all__ = ["MLPClassifier"]


def _relu(z: np.ndarray) -> np.ndarray:
    return np.maximum(z, 0.0)


def _relu_grad(z: np.ndarray) -> np.ndarray:
    return (z > 0.0).astype(float)


def _tanh_grad(z: np.ndarray) -> np.ndarray:
    return 1.0 - np.tanh(z) ** 2


def _sigmoid(z: np.ndarray) -> np.ndarray:
    return 0.5 * (1.0 + np.tanh(0.5 * z))  # stable form of 1 / (1 + e^{-z})


def _sigmoid_grad(z: np.ndarray) -> np.ndarray:
    s = _sigmoid(z)
    return s * (1.0 - s)


_ACTIVATIONS = {
    "relu": (_relu, _relu_grad),
    "tanh": (np.tanh, _tanh_grad),
    "sigmoid": (_sigmoid, _sigmoid_grad),
}


def _softmax(Z: np.ndarray) -> np.ndarray:
    Z = Z - Z.max(axis=1, keepdims=True)
    expZ = np.exp(Z)
    return expZ / expZ.sum(axis=1, keepdims=True)


def _check_hidden_layer_sizes(value: object) -> tuple[int, ...]:
    """Return ``hidden_layer_sizes`` as a tuple of positive ints.

    A single positive int means one hidden layer of that width.
    """
    if isinstance(value, (int, np.integer)) and not isinstance(value, bool):
        return (check_positive_int(value, "hidden_layer_sizes"),)
    if not isinstance(value, (tuple, list, np.ndarray)):
        raise TypeError(
            "hidden_layer_sizes must be a positive int or a tuple/list of "
            f"positive ints; got {value!r}."
        )
    sizes = tuple(value)
    if len(sizes) == 0:
        raise ValueError("hidden_layer_sizes must contain at least one layer.")
    return tuple(
        check_positive_int(s, f"each hidden layer size (hidden_layer_sizes[{i}])")
        for i, s in enumerate(sizes)
    )


class MLPClassifier(ClassifierMixin, BaseEstimator):
    r"""Multilayer perceptron classifier (dense layers + softmax output).

    For hidden layers :math:`\ell = 1,\dots,L-1` the forward pass computes
    :math:`z^{(\ell)} = a^{(\ell-1)} W^{(\ell)} + b^{(\ell)}` and
    :math:`a^{(\ell)} = \sigma(z^{(\ell)})`; the output layer applies softmax.
    Training minimizes mean cross-entropy plus an L2 penalty

    .. math::

        J = -\frac{1}{n}\sum_i \log \hat p_{i, y_i}
            + \frac{\alpha}{2}\sum_\ell \lVert W^{(\ell)} \rVert_F^2

    with mini-batch stochastic gradient descent. Gradients come from
    backpropagation: for a mini-batch of :math:`m` rows the output error is
    :math:`\delta^{(L)} = (\hat P - Y)/m`, hidden layers receive
    :math:`\delta^{(\ell)} = (\delta^{(\ell+1)} W^{(\ell+1)\top}) \odot
    \sigma'(z^{(\ell)})`, and the weight gradient of layer :math:`\ell` is
    :math:`a^{(\ell-1)\top} \delta^{(\ell)} + \alpha W^{(\ell)}`.

    Parameters
    ----------
    hidden_layer_sizes : int or tuple of int, default=(64,)
        Number of units in each hidden layer; a single int means one layer.
    activation : {"relu", "tanh", "sigmoid"}, default="relu"
        Hidden-layer activation function.
    learning_rate : float, default=0.05
        SGD step size.
    max_epochs : int, default=200
        Number of passes over the training data.
    batch_size : int, default=32
        Mini-batch size (capped at the number of samples).
    alpha : float, default=1e-4
        L2 penalty strength.
    momentum : float, default=0.9
        Classical momentum coefficient in [0, 1).
    tol : float, default=1e-6
        Stop when the epoch loss improves by less than ``tol`` for
        ``n_iter_no_change`` consecutive epochs.
    n_iter_no_change : int, default=10
        Patience for the early-stopping rule above.
    random_state : None, int or numpy.random.Generator, default=None
        Controls weight initialization and mini-batch shuffling.

    Attributes
    ----------
    classes_ : numpy.ndarray of shape (n_classes,)
        Class labels.
    coefs_ : list of numpy.ndarray
        Weight matrix of each layer; ``coefs_[i]`` has shape
        (n_units_in, n_units_out).
    intercepts_ : list of numpy.ndarray
        Bias vector of each layer.
    loss_curve_ : list of float
        Training objective after each epoch.
    n_iter_ : int
        Number of epochs run.
    activation_ : str
        The hidden-layer activation used in ``fit``; prediction uses this
        value, so changing ``activation`` after fitting has no effect until
        the next ``fit``.
    n_features_in_ : int
        Number of features seen during ``fit``.

    Notes
    -----
    Weights use He initialization for ReLU and Glorot initialization for
    tanh/sigmoid, which keeps activations from vanishing or exploding at the
    start of training. Standardize the inputs.
    """

    def __init__(
        self,
        hidden_layer_sizes: tuple[int, ...] = (64,),
        activation: str = "relu",
        learning_rate: float = 0.05,
        max_epochs: int = 200,
        batch_size: int = 32,
        alpha: float = 1e-4,
        momentum: float = 0.9,
        tol: float = 1e-6,
        n_iter_no_change: int = 10,
        random_state: SeedLike = None,
    ) -> None:
        self.hidden_layer_sizes = hidden_layer_sizes
        self.activation = activation
        self.learning_rate = learning_rate
        self.max_epochs = max_epochs
        self.batch_size = batch_size
        self.alpha = alpha
        self.momentum = momentum
        self.tol = tol
        self.n_iter_no_change = n_iter_no_change
        self.random_state = random_state

    def _validate_params(self) -> tuple[int, ...]:
        """Check every hyperparameter and return the hidden layer sizes."""
        if not isinstance(self.activation, str) or self.activation not in _ACTIVATIONS:
            raise ValueError(
                f"activation must be one of {sorted(_ACTIVATIONS)}; "
                f"got {self.activation!r}."
            )
        sizes = _check_hidden_layer_sizes(self.hidden_layer_sizes)
        check_positive_float(self.learning_rate, "learning_rate")
        check_positive_int(self.max_epochs, "max_epochs")
        check_positive_int(self.batch_size, "batch_size")
        check_positive_float(self.alpha, "alpha", allow_zero=True)
        check_real(self.momentum, "momentum", low=0, high=1, high_inclusive=False)
        check_positive_float(self.tol, "tol", allow_zero=True)
        check_positive_int(self.n_iter_no_change, "n_iter_no_change")
        return sizes

    def _forward(
        self,
        X: np.ndarray,
        coefs: list[np.ndarray] | None = None,
        intercepts: list[np.ndarray] | None = None,
        activation: str | None = None,
    ) -> tuple[list[np.ndarray], list[np.ndarray]]:
        """Return pre-activations ``Z`` and activations ``A`` (A[0] = X).

        ``coefs``, ``intercepts`` and ``activation`` default to the fitted
        ``coefs_``, ``intercepts_`` and ``activation_``; ``fit`` passes the
        weights it is still training and the validated ``activation``.
        """
        if coefs is None:
            coefs, intercepts = self.coefs_, self.intercepts_
        if activation is None:
            activation = self.activation_
        act, _ = _ACTIVATIONS[activation]
        A, Z = [X], []
        last = len(coefs) - 1
        for i, (W, b) in enumerate(zip(coefs, intercepts, strict=True)):
            z = A[-1] @ W + b
            Z.append(z)
            A.append(_softmax(z) if i == last else act(z))
        return Z, A

    def _loss(
        self, P: np.ndarray, y_idx: np.ndarray, coefs: list[np.ndarray] | None = None
    ) -> float:
        if coefs is None:
            coefs = self.coefs_
        n = y_idx.size
        data = -np.mean(np.log(P[np.arange(n), y_idx] + 1e-15))
        penalty = 0.5 * self.alpha * sum(np.sum(W**2) for W in coefs)
        return float(data + penalty)

    def fit(self, X: ArrayLike, y: ArrayLike) -> MLPClassifier:
        """Train the network.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Training features.
        y : array-like of shape (n_samples,)
            Class labels; at least two distinct values.

        Returns
        -------
        self : MLPClassifier
            The fitted estimator.

        Raises
        ------
        ValueError
            If a hyperparameter is invalid (unknown ``activation``, empty
            ``hidden_layer_sizes``, non-positive sizes or rates, ``momentum``
            outside [0, 1)), ``X`` and ``y`` are not valid arrays with the same
            number of samples, or ``y`` has fewer than two classes.
        FloatingPointError
            If the training loss becomes non-finite (divergence).
        """
        hidden = self._validate_params()
        X, y = check_X_y(X, y, y_numeric=False)
        classes, y_idx = np.unique(y, return_inverse=True)
        if classes.size < 2:
            raise ValueError("MLPClassifier needs at least two classes in y.")
        rng = check_random_state(self.random_state)
        n, p = X.shape
        k = classes.size
        Y = np.eye(k)[y_idx]

        # Weights are trained in local lists and stored on the estimator only
        # after training succeeds, so a diverged fit leaves no usable model
        # (and keeps the previous fit, if any, intact).
        sizes = [p, *hidden, k]
        coefs, intercepts = [], []
        for fan_in, fan_out in zip(sizes[:-1], sizes[1:], strict=True):
            if self.activation == "relu":
                std = np.sqrt(2.0 / fan_in)  # He
            else:
                std = np.sqrt(2.0 / (fan_in + fan_out))  # Glorot
            coefs.append(rng.normal(0.0, std, size=(fan_in, fan_out)))
            intercepts.append(np.zeros(fan_out))
        vel_W = [np.zeros_like(W) for W in coefs]
        vel_b = [np.zeros_like(b) for b in intercepts]

        _, act_grad = _ACTIVATIONS[self.activation]
        batch = min(int(self.batch_size), n)
        lr, mu, alpha = float(self.learning_rate), float(self.momentum), self.alpha
        loss_curve: list[float] = []
        best, stall = np.inf, 0
        for epoch in range(1, int(self.max_epochs) + 1):  # noqa: B007
            order = rng.permutation(n)
            for start in range(0, n, batch):
                idx = order[start : start + batch]
                Z, A = self._forward(X[idx], coefs, intercepts, self.activation)
                delta = (A[-1] - Y[idx]) / idx.size  # dJ/dz at the output
                for layer in range(len(coefs) - 1, -1, -1):
                    grad_W = A[layer].T @ delta + alpha * coefs[layer]
                    grad_b = delta.sum(axis=0)
                    if layer > 0:  # propagate before updating this layer
                        delta = (delta @ coefs[layer].T) * act_grad(Z[layer - 1])
                    vel_W[layer] = mu * vel_W[layer] - lr * grad_W
                    vel_b[layer] = mu * vel_b[layer] - lr * grad_b
                    coefs[layer] += vel_W[layer]
                    intercepts[layer] += vel_b[layer]
            P = self._forward(X, coefs, intercepts, self.activation)[1][-1]
            loss = self._loss(P, y_idx, coefs)
            if not np.isfinite(loss):
                raise FloatingPointError(
                    "Training diverged; lower learning_rate or standardize X."
                )
            loss_curve.append(loss)
            if loss > best - self.tol:
                stall += 1
                if stall >= self.n_iter_no_change:
                    break
            else:
                best, stall = loss, 0
        self.classes_ = classes
        self.coefs_, self.intercepts_ = coefs, intercepts
        self.loss_curve_ = loss_curve
        self.n_iter_ = epoch
        self.activation_ = self.activation
        self.n_features_in_ = p
        return self

    def predict_proba(self, X: ArrayLike) -> np.ndarray:
        r"""Return class probabilities of shape (n_samples, n_classes).

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Samples to classify.

        Returns
        -------
        numpy.ndarray of shape (n_samples, n_classes)
            Output of the softmax layer (columns ordered as ``classes_``);
            each row sums to one.

        Raises
        ------
        NotFittedError
            If called before ``fit``.
        ValueError
            If ``X`` is not a finite 2-D array or has a different number of
            features than the training data.

        Notes
        -----
        A forward pass through the network: each hidden layer computes
        :math:`a^{(\ell)} = \sigma(a^{(\ell-1)} W^{(\ell)} + b^{(\ell)})`
        starting from :math:`a^{(0)} = X`, and the output layer returns
        :math:`\operatorname{softmax}(a^{(L-1)} W^{(L)} + b^{(L)})`.
        """
        check_is_fitted(self, "coefs_")
        X = check_array(X)
        check_n_features(self, X)
        return self._forward(X)[1][-1]

    def predict(self, X: ArrayLike) -> np.ndarray:
        """Return the most probable class label for each row of ``X``.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Samples to classify.

        Returns
        -------
        numpy.ndarray of shape (n_samples,)
            Labels from ``classes_`` with the largest predicted probability
            (ties go to the first such class).

        Raises
        ------
        NotFittedError
            If called before ``fit``.
        ValueError
            If ``X`` is not a finite 2-D array or has a different number of
            features than the training data.
        """
        scores = self.predict_proba(X)  # checks the fitted state first
        return self.classes_[np.argmax(scores, axis=1)]
