"""Linear and logistic regression trained from their mathematical objectives."""

from __future__ import annotations

import numpy as np

from .._validation import (
    ArrayLike,
    check_array,
    check_bool,
    check_is_fitted,
    check_n_features,
    check_positive_float,
    check_positive_int,
    check_X_y,
)
from ..base import BaseEstimator, ClassifierMixin, RegressorMixin

__all__ = ["LinearRegression", "LogisticRegression"]


class LinearRegression(RegressorMixin, BaseEstimator):
    r"""Ordinary least squares with optional L2 (ridge) penalty.

    Minimizes the mean squared error plus a ridge penalty on the weights
    (the intercept is never penalized):

    .. math::

        J(w, b) = \frac{1}{n}\sum_{i=1}^{n} (y_i - x_i^\top w - b)^2
                  + \alpha \lVert w \rVert_2^2 .

    Two solvers are provided. ``"normal"`` solves the normal equations
    :math:`(X_c^\top X_c + n\alpha I) w = X_c^\top y_c` on centered data, which
    is the exact minimizer. ``"gd"`` runs full-batch gradient descent on the
    same objective and records the loss after every epoch, which is useful for
    teaching how iterative optimization approaches the closed form.

    Parameters
    ----------
    solver : {"normal", "gd"}, default="normal"
        Optimization method.
    alpha : float, default=0.0
        Ridge penalty strength (>= 0).
    learning_rate : float, default=0.01
        Step size for ``solver="gd"``.
    max_iter : int, default=1000
        Number of gradient-descent epochs for ``solver="gd"``.
    tol : float, default=1e-10
        Stop gradient descent early when the loss improves by less than this.
    fit_intercept : bool, default=True
        Whether to learn an intercept ``b``.

    Attributes
    ----------
    coef_ : numpy.ndarray of shape (n_features,)
        Learned weights ``w``.
    intercept_ : float
        Learned intercept ``b``.
    loss_curve_ : list of float
        Objective value after each epoch (``solver="gd"`` only; empty for
        ``"normal"``).
    n_iter_ : int
        Number of epochs run (0 for ``"normal"``).
    n_features_in_ : int
        Number of features seen during ``fit``.

    Notes
    -----
    Gradient descent converges only when ``learning_rate`` is small relative
    to the largest eigenvalue of :math:`2X^\top X / n`; standardize features
    first.
    """

    def __init__(
        self,
        solver: str = "normal",
        alpha: float = 0.0,
        learning_rate: float = 0.01,
        max_iter: int = 1000,
        tol: float = 1e-10,
        fit_intercept: bool = True,
    ) -> None:
        self.solver = solver
        self.alpha = alpha
        self.learning_rate = learning_rate
        self.max_iter = max_iter
        self.tol = tol
        self.fit_intercept = fit_intercept

    def _loss(self, X: np.ndarray, y: np.ndarray, w: np.ndarray, b: float) -> float:
        with np.errstate(over="ignore", invalid="ignore"):  # divergence is checked
            residual = y - X @ w - b
            return float(np.mean(residual**2) + self.alpha * w @ w)

    def fit(self, X: ArrayLike, y: ArrayLike) -> LinearRegression:
        """Fit the model to training data.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Training features.
        y : array-like of shape (n_samples,)
            Real-valued targets.

        Returns
        -------
        self : LinearRegression
            The fitted estimator.

        Raises
        ------
        ValueError
            If ``solver`` is not ``"normal"`` or ``"gd"``, a hyperparameter is
            out of range, or ``X`` and ``y`` are not valid finite arrays with
            the same number of samples.
        FloatingPointError
            If gradient descent (``solver="gd"``) diverges to a non-finite
            loss.
        """
        if self.solver not in ("normal", "gd"):
            raise ValueError(f"solver must be 'normal' or 'gd'; got {self.solver!r}.")
        alpha = check_positive_float(self.alpha, "alpha", allow_zero=True)
        tol = check_positive_float(self.tol, "tol", allow_zero=True)
        fit_intercept = check_bool(self.fit_intercept, "fit_intercept")
        if self.solver == "gd":
            lr = check_positive_float(self.learning_rate, "learning_rate")
            max_iter = check_positive_int(self.max_iter, "max_iter")
        X, y = check_X_y(X, y)
        n, p = X.shape
        loss_curve: list[float] = []

        # Results are kept in local variables and copied to the estimator only
        # at the end, so a failed fit never leaves a half-updated model.
        if self.solver == "normal":
            x_mean = X.mean(axis=0) if fit_intercept else np.zeros(p)
            y_mean = y.mean() if fit_intercept else 0.0
            Xc, yc = X - x_mean, y - y_mean
            A = Xc.T @ Xc + n * alpha * np.eye(p)
            # lstsq handles rank-deficient designs (e.g. collinear features).
            w = np.linalg.lstsq(A, Xc.T @ yc, rcond=None)[0]
            b = y_mean - x_mean @ w
            epoch = 0
        else:
            w, b = np.zeros(p), 0.0
            previous = self._loss(X, y, w, b)
            for epoch in range(1, max_iter + 1):  # noqa: B007 (used below)
                residual = y - X @ w - b
                grad_w = -2.0 / n * (X.T @ residual) + 2.0 * alpha * w
                grad_b = -2.0 * residual.mean() if fit_intercept else 0.0
                w -= lr * grad_w
                b -= lr * grad_b
                current = self._loss(X, y, w, b)
                if not np.isfinite(current):
                    raise FloatingPointError(
                        "Gradient descent diverged; lower learning_rate or "
                        "standardize the features."
                    )
                loss_curve.append(current)
                if abs(previous - current) < tol:
                    break
                previous = current
        self.coef_, self.intercept_, self.n_iter_ = w, float(b), epoch
        self.loss_curve_ = loss_curve
        self.n_features_in_ = p
        return self

    def predict(self, X: ArrayLike) -> np.ndarray:
        """Predict targets ``X @ coef_ + intercept_``.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Samples to predict.

        Returns
        -------
        numpy.ndarray of shape (n_samples,)
            Predicted targets (float64).

        Raises
        ------
        NotFittedError
            If called before ``fit``.
        ValueError
            If ``X`` is not a finite 2-D array or has a different number of
            features than the training data.
        """
        check_is_fitted(self, "coef_")
        X = check_array(X)
        check_n_features(self, X)
        return X @ self.coef_ + self.intercept_


def _softmax(Z: np.ndarray) -> np.ndarray:
    Z = Z - Z.max(axis=1, keepdims=True)  # numerical stability
    expZ = np.exp(Z)
    return expZ / expZ.sum(axis=1, keepdims=True)


class LogisticRegression(ClassifierMixin, BaseEstimator):
    r"""Multinomial (softmax) logistic regression trained by gradient descent.

    For classes :math:`k = 1,\dots,K` the model is
    :math:`P(y=k \mid x) = \operatorname{softmax}(W^\top x + b)_k`, and the
    parameters minimize the average cross-entropy plus an L2 penalty:

    .. math::

        J(W, b) = -\frac{1}{n}\sum_{i=1}^n \log P(y_i \mid x_i)
                  + \frac{\alpha}{2} \lVert W \rVert_F^2 .

    With two classes this is exactly binary logistic regression (the sigmoid
    of the difference of the two scores). The objective is convex, so full-batch
    gradient descent with a small enough step converges to the global minimum.

    Parameters
    ----------
    learning_rate : float, default=0.1
        Gradient-descent step size.
    max_iter : int, default=2000
        Maximum number of epochs.
    alpha : float, default=0.0
        L2 penalty strength (>= 0). A small positive value keeps weights finite
        when the classes are linearly separable.
    tol : float, default=1e-8
        Stop when the objective improves by less than this.

    Attributes
    ----------
    classes_ : numpy.ndarray of shape (n_classes,)
        Sorted unique class labels.
    coef_ : numpy.ndarray of shape (n_features, n_classes)
        Learned weight matrix ``W``.
    intercept_ : numpy.ndarray of shape (n_classes,)
        Learned intercepts ``b``.
    loss_curve_ : list of float
        Objective value at the start of each epoch, before that epoch's
        update; ``loss_curve_[0]`` is the loss of the all-zero starting
        model, ``log(n_classes)`` (the penalty is 0 at ``W = 0``). Training
        stops when two consecutive values differ by less than ``tol``. A
        learning rate that is too large for unscaled features can make the
        loss jump to a flat, poor value and stop there; standardize the
        features first.
    n_iter_ : int
        Number of epochs run.
    n_features_in_ : int
        Number of features seen during ``fit``.
    """

    def __init__(
        self,
        learning_rate: float = 0.1,
        max_iter: int = 2000,
        alpha: float = 0.0,
        tol: float = 1e-8,
    ) -> None:
        self.learning_rate = learning_rate
        self.max_iter = max_iter
        self.alpha = alpha
        self.tol = tol

    def fit(self, X: ArrayLike, y: ArrayLike) -> LogisticRegression:
        """Fit the classifier.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Training features (standardizing them speeds up convergence).
        y : array-like of shape (n_samples,)
            Class labels; at least two distinct values.

        Returns
        -------
        self : LogisticRegression
            The fitted estimator.

        Raises
        ------
        ValueError
            If a hyperparameter is out of range, ``X`` and ``y`` are not valid
            arrays with the same number of samples, or ``y`` has fewer than
            two classes.
        """
        lr = check_positive_float(self.learning_rate, "learning_rate")
        alpha = check_positive_float(self.alpha, "alpha", allow_zero=True)
        max_iter = check_positive_int(self.max_iter, "max_iter")
        tol = check_positive_float(self.tol, "tol", allow_zero=True)
        X, y = check_X_y(X, y, y_numeric=False)
        classes, y_idx = np.unique(y, return_inverse=True)
        if classes.size < 2:
            raise ValueError("LogisticRegression needs at least two classes in y.")
        n, p = X.shape
        k = classes.size
        Y = np.eye(k)[y_idx]  # one-hot targets

        # Train on local variables; the estimator is only updated on success.
        W, b = np.zeros((p, k)), np.zeros(k)
        loss_curve: list[float] = []
        previous = np.inf
        for epoch in range(1, max_iter + 1):  # noqa: B007 (used below)
            P = _softmax(X @ W + b)
            loss = -np.mean(np.log(P[np.arange(n), y_idx] + 1e-15))
            loss += 0.5 * alpha * np.sum(W**2)
            loss_curve.append(float(loss))
            G = (P - Y) / n  # gradient of the loss w.r.t. the scores
            W -= lr * (X.T @ G + alpha * W)
            b -= lr * G.sum(axis=0)
            if abs(previous - loss) < tol:
                break
            previous = loss
        self.classes_ = classes
        self.coef_, self.intercept_, self.n_iter_ = W, b, epoch
        self.loss_curve_ = loss_curve
        self.n_features_in_ = p
        return self

    def decision_function(self, X: ArrayLike) -> np.ndarray:
        """Return the class scores ``X @ coef_ + intercept_``.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Samples to score.

        Returns
        -------
        numpy.ndarray of shape (n_samples, n_classes)
            Unnormalized scores (logits); column ``k`` belongs to
            ``classes_[k]``.

        Raises
        ------
        NotFittedError
            If called before ``fit``.
        ValueError
            If ``X`` is not a finite 2-D array or has a different number of
            features than the training data.
        """
        check_is_fitted(self, "coef_")
        X = check_array(X)
        check_n_features(self, X)
        return X @ self.coef_ + self.intercept_

    def predict_proba(self, X: ArrayLike) -> np.ndarray:
        r"""Return class probabilities of shape (n_samples, n_classes).

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Samples to classify.

        Returns
        -------
        numpy.ndarray of shape (n_samples, n_classes)
            Probability of each class (columns ordered as ``classes_``); each
            row sums to one.

        Raises
        ------
        NotFittedError
            If called before ``fit``.
        ValueError
            If ``X`` is not a finite 2-D array or has a different number of
            features than the training data.

        Notes
        -----
        The probabilities are the softmax of the scores
        :math:`z = W^\top x + b` from :meth:`decision_function`:

        .. math:: P(y = k \mid x) = \frac{e^{z_k}}{\sum_j e^{z_j}} .

        The largest score is subtracted from every score before
        exponentiating, which does not change the result but avoids overflow.
        """
        return _softmax(self.decision_function(X))

    def predict(self, X: ArrayLike) -> np.ndarray:
        """Return the most probable class label for each row of ``X``.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Samples to classify.

        Returns
        -------
        numpy.ndarray of shape (n_samples,)
            Predicted labels, taken from ``classes_`` (the class with the
            largest score; ties go to the first such class).

        Raises
        ------
        NotFittedError
            If called before ``fit``.
        ValueError
            If ``X`` is not a finite 2-D array or has a different number of
            features than the training data.
        """
        scores = self.decision_function(X)  # checks the fitted state first
        return self.classes_[np.argmax(scores, axis=1)]
