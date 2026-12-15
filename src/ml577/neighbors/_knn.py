"""K-nearest-neighbor classification and regression."""

from __future__ import annotations

import numpy as np

from .._validation import (
    ArrayLike,
    check_array,
    check_is_fitted,
    check_n_features,
    check_positive_int,
    check_real,
    check_X_y,
)
from ..base import BaseEstimator, ClassifierMixin, RegressorMixin

__all__ = ["KNeighborsClassifier", "KNeighborsRegressor", "pairwise_distances"]


def pairwise_distances(A: np.ndarray, B: np.ndarray, p: float = 2) -> np.ndarray:
    r"""Minkowski distances between every row of ``A`` and every row of ``B``.

    .. math:: d(a, b) = \Big(\sum_j |a_j - b_j|^p\Big)^{1/p}

    Parameters
    ----------
    A : numpy.ndarray of shape (n_a, n_features)
        First set of points.
    B : numpy.ndarray of shape (n_b, n_features)
        Second set of points.
    p : float, default=2
        ``p=2`` is Euclidean distance, ``p=1`` is Manhattan distance.

    Returns
    -------
    numpy.ndarray of shape (n_a, n_b)
        Entry ``[i, j]`` is the distance between ``A[i]`` and ``B[j]``.

    Notes
    -----
    For ``p=2`` the squared distances are computed as
    :math:`\lVert a\rVert^2 + \lVert b\rVert^2 - 2 a^\top b` (one matrix
    product instead of a 3-D difference array) and clipped at zero before the
    square root to remove negative round-off. For points far from the origin
    this formula loses precision (a point's distance to itself may not be
    exactly 0), so standardize or center the features first, as the notebooks
    do. No input validation is done.
    """
    if p == 2:
        # ||a - b||^2 = ||a||^2 + ||b||^2 - 2 a.b, clipped at 0 for round-off.
        sq = (
            np.sum(A**2, axis=1)[:, None]
            + np.sum(B**2, axis=1)[None, :]
            - 2.0 * A @ B.T
        )
        return np.sqrt(np.maximum(sq, 0.0))
    diff = np.abs(A[:, None, :] - B[None, :, :])
    return np.sum(diff**p, axis=2) ** (1.0 / p)


class _KNeighborsBase(BaseEstimator):
    def __init__(
        self, n_neighbors: int = 5, weights: str = "uniform", p: float = 2
    ) -> None:
        self.n_neighbors = n_neighbors
        self.weights = weights
        self.p = p

    def _validate_params(self, n_samples: int) -> int:
        k = check_positive_int(self.n_neighbors, "n_neighbors")
        if k > n_samples:
            raise ValueError(
                f"n_neighbors={k} is larger than the number of training "
                f"samples ({n_samples})."
            )
        if self.weights not in ("uniform", "distance"):
            raise ValueError(
                f"weights must be 'uniform' or 'distance'; got {self.weights!r}."
            )
        check_real(self.p, "p", low=1)  # Minkowski distances need p >= 1
        return k

    def _store_params(self, k: int) -> None:
        # Prediction uses these copies, so set_params after fit has no effect
        # until the next fit (the fitted state is self-contained).
        self.n_neighbors_ = k
        self.weights_ = self.weights
        self.p_ = self.p

    def kneighbors(self, X: ArrayLike) -> tuple[np.ndarray, np.ndarray]:
        """Find the ``n_neighbors`` closest training points to each row of ``X``.

        Parameters
        ----------
        X : array-like of shape (n_queries, n_features)
            Query points.

        Returns
        -------
        distances : numpy.ndarray of shape (n_queries, n_neighbors)
            Minkowski distances to the neighbors, sorted ascending.
        indices : numpy.ndarray of shape (n_queries, n_neighbors)
            Row indices into the training data. Ties in distance are broken
            by training-row order (stable sort).

        Raises
        ------
        NotFittedError
            If called before ``fit``.
        ValueError
            If ``X`` is not a finite 2-D array or has a different number of
            features than the training data.
        """
        check_is_fitted(self, "X_train_")
        X = check_array(X)
        check_n_features(self, X)
        D = pairwise_distances(X, self.X_train_, self.p_)
        k = self.n_neighbors_
        # Stable sort so that ties are broken by training order (deterministic).
        idx = np.argsort(D, axis=1, kind="stable")[:, :k]
        return np.take_along_axis(D, idx, axis=1), idx

    def _neighbor_weights(self, dist: np.ndarray) -> np.ndarray:
        if self.weights_ == "uniform":
            return np.ones_like(dist)
        with np.errstate(divide="ignore"):
            w = 1.0 / dist
        # An exact match (distance 0) receives all of the weight.
        exact = np.isinf(w)
        rows = exact.any(axis=1)
        w[rows] = exact[rows].astype(float)
        return w


class KNeighborsClassifier(ClassifierMixin, _KNeighborsBase):
    r"""Classify by a (weighted) majority vote of the k nearest training points.

    KNN stores the training set; :meth:`fit` only validates and memorizes it.
    For a query :math:`x`, let :math:`N_k(x)` be its k nearest neighbors. The
    predicted class maximizes :math:`\sum_{i \in N_k(x)} w_i \, 1[y_i = c]`,
    with :math:`w_i = 1` (``"uniform"``) or :math:`w_i = 1/d(x, x_i)`
    (``"distance"``).

    Parameters
    ----------
    n_neighbors : int, default=5
        Number of neighbors ``k``.
    weights : {"uniform", "distance"}, default="uniform"
        Vote weighting.
    p : float, default=2
        Minkowski exponent of the distance (2 = Euclidean).

    Attributes
    ----------
    X_train_ : numpy.ndarray of shape (n_samples, n_features)
        Memorized training features.
    y_train_ : numpy.ndarray of shape (n_samples,)
        Training labels encoded as integers ``0..n_classes-1``.
    classes_ : numpy.ndarray of shape (n_classes,)
        Class labels.
    n_neighbors_, weights_, p_ : int, str, float
        The validated hyperparameters used in ``fit``; prediction uses
        these, so ``set_params`` after fitting has no effect until the next
        ``fit``.
    n_features_in_ : int
        Number of features seen during ``fit``.

    Notes
    -----
    Distances are scale-dependent, so standardize features first. Vote ties
    are broken in favour of the class that comes first in ``classes_``.
    """

    def fit(self, X: ArrayLike, y: ArrayLike) -> KNeighborsClassifier:
        """Memorize the training data.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Training features.
        y : array-like of shape (n_samples,)
            Class labels (any type that ``numpy.unique`` can sort).

        Returns
        -------
        self : KNeighborsClassifier
            The fitted estimator.

        Raises
        ------
        ValueError
            If ``n_neighbors`` exceeds the number of samples or is not
            positive, ``weights`` is not ``"uniform"`` or ``"distance"``,
            ``p`` is not a number >= 1, or ``X`` and ``y`` are not valid
            arrays with the same number of samples.
        """
        X, y = check_X_y(X, y, y_numeric=False)
        k = self._validate_params(X.shape[0])
        self.classes_, self.y_train_ = np.unique(y, return_inverse=True)
        self._store_params(k)
        self.X_train_ = X
        self.n_features_in_ = X.shape[1]
        return self

    def predict_proba(self, X: ArrayLike) -> np.ndarray:
        r"""Return the weighted vote share of each class, shape (n, n_classes).

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Query points.

        Returns
        -------
        numpy.ndarray of shape (n_samples, n_classes)
            Vote share of each class (columns ordered as ``classes_``); each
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
        For a query :math:`x` with neighbors :math:`N_k(x)` and weights
        :math:`w_i`,

        .. math::

            P(y = c \mid x) = \frac{\sum_{i \in N_k(x)} w_i \,1[y_i = c]}
                                    {\sum_{i \in N_k(x)} w_i},

        with :math:`w_i = 1` for ``weights="uniform"`` and
        :math:`w_i = 1/d(x, x_i)` for ``weights="distance"``. With distance
        weights, if any neighbor is at distance zero, only the zero-distance
        neighbors get weight (1 each).
        """
        dist, idx = self.kneighbors(X)
        w = self._neighbor_weights(dist)
        labels = self.y_train_[idx]
        votes = np.zeros((idx.shape[0], self.classes_.size))
        for c in range(self.classes_.size):
            votes[:, c] = np.sum(w * (labels == c), axis=1)
        return votes / votes.sum(axis=1, keepdims=True)

    def predict(self, X: ArrayLike) -> np.ndarray:
        """Return the majority-vote class of each row of ``X``.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Query points.

        Returns
        -------
        numpy.ndarray of shape (n_samples,)
            Class from ``classes_`` with the largest (weighted) vote share;
            ties go to the class that comes first in ``classes_``.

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


class KNeighborsRegressor(RegressorMixin, _KNeighborsBase):
    r"""Predict the (weighted) average target of the k nearest training points.

    :math:`\hat y(x) = \sum_{i \in N_k(x)} w_i y_i / \sum_{i \in N_k(x)} w_i`.

    Parameters
    ----------
    n_neighbors : int, default=5
        Number of neighbors ``k``.
    weights : {"uniform", "distance"}, default="uniform"
        Averaging weights.
    p : float, default=2
        Minkowski exponent of the distance.

    Attributes
    ----------
    X_train_ : numpy.ndarray of shape (n_samples, n_features)
    y_train_ : numpy.ndarray of shape (n_samples,)
    n_neighbors_, weights_, p_ : int, str, float
        The validated hyperparameters used in ``fit`` (see
        :class:`KNeighborsClassifier`).
    n_features_in_ : int
    """

    def fit(self, X: ArrayLike, y: ArrayLike) -> KNeighborsRegressor:
        """Memorize the training data.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Training features.
        y : array-like of shape (n_samples,)
            Real-valued targets.

        Returns
        -------
        self : KNeighborsRegressor
            The fitted estimator.

        Raises
        ------
        ValueError
            If ``n_neighbors`` exceeds the number of samples or is not
            positive, ``weights`` is not ``"uniform"`` or ``"distance"``,
            ``p`` is not a number >= 1, or ``X`` and ``y`` are not valid
            arrays with the same number of samples.
        """
        X, y = check_X_y(X, y)
        k = self._validate_params(X.shape[0])
        self._store_params(k)
        self.X_train_, self.y_train_ = X, y
        self.n_features_in_ = X.shape[1]
        return self

    def predict(self, X: ArrayLike) -> np.ndarray:
        r"""Return the neighbor-average prediction for each row of ``X``.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Query points.

        Returns
        -------
        numpy.ndarray of shape (n_samples,)
            Weighted mean target of the ``n_neighbors`` nearest training
            points (float64).

        Raises
        ------
        NotFittedError
            If called before ``fit``.
        ValueError
            If ``X`` is not a finite 2-D array or has a different number of
            features than the training data.

        Notes
        -----
        :math:`\hat y(x) = \sum_{i \in N_k(x)} w_i y_i / \sum_{i \in N_k(x)} w_i`
        with the same weights as the classifier (uniform, or inverse
        distance with exact matches taking all the weight).
        """
        dist, idx = self.kneighbors(X)
        w = self._neighbor_weights(dist)
        return np.sum(w * self.y_train_[idx], axis=1) / np.sum(w, axis=1)
