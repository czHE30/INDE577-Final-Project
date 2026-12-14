"""Principal component analysis via the singular value decomposition."""

from __future__ import annotations

import numpy as np

from .._validation import ArrayLike, check_array, check_is_fitted, check_n_features
from ..base import BaseEstimator

__all__ = ["PCA"]


class PCA(BaseEstimator):
    r"""Principal component analysis.

    PCA finds orthonormal directions :math:`v_1, v_2, \dots` that capture as
    much variance as possible. Two equivalent derivations are used in the
    notebooks:

    * **maximum variance** — :math:`v_1 = \arg\max_{\lVert v\rVert=1}
      v^\top S v`, where :math:`S = X_c^\top X_c/(n-1)` is the sample covariance
      of the centered data; the solution is the top eigenvector of :math:`S`;
    * **best low-rank reconstruction** — projecting onto the first :math:`k`
      directions minimizes :math:`\lVert X_c - X_c V_k V_k^\top\rVert_F^2`.

    Both are computed from the thin SVD :math:`X_c = U \Sigma V^\top`: the
    components are the rows of :math:`V^\top` and the explained variances are
    :math:`\sigma_j^2/(n-1)`.

    Parameters
    ----------
    n_components : int, float or None, default=None
        ``int`` keeps that many components; a ``float`` in (0, 1) keeps the
        smallest number of components whose cumulative explained-variance ratio
        reaches it; ``None`` keeps ``min(n_samples, n_features)``.

    Attributes
    ----------
    components_ : numpy.ndarray of shape (n_components, n_features)
        Principal axes (unit vectors), sorted by explained variance. Signs are
        fixed so that the largest-magnitude loading of each axis is positive,
        which makes results deterministic.
    explained_variance_ : numpy.ndarray of shape (n_components,)
        Variance of the data along each component.
    explained_variance_ratio_ : numpy.ndarray of shape (n_components,)
        Fraction of total variance explained by each component.
    singular_values_ : numpy.ndarray of shape (n_components,)
        Corresponding singular values of the centered data.
    mean_ : numpy.ndarray of shape (n_features,)
        Per-feature mean of the training data.
    n_components_ : int
        Number of components kept.
    n_features_in_ : int
        Number of features seen during ``fit``.

    Notes
    -----
    PCA is not scale-invariant: standardize features measured in different
    units first, otherwise the largest-unit feature dominates.
    """

    def __init__(self, n_components: int | float | None = None) -> None:
        self.n_components = n_components

    def fit(self, X: ArrayLike, y: ArrayLike | None = None) -> PCA:
        """Compute the principal axes of ``X``.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Training data; needs at least two samples.
        y : ignored
            Present for API consistency.

        Returns
        -------
        PCA
            The fitted estimator.
        """
        X = check_array(X)
        n, p = X.shape
        if n < 2:
            raise ValueError("PCA needs at least two samples.")
        max_k = min(n, p)
        mean = X.mean(axis=0)
        Xc = X - mean
        _, s, Vt = np.linalg.svd(Xc, full_matrices=False)

        # Deterministic sign convention.
        signs = np.sign(Vt[np.arange(Vt.shape[0]), np.argmax(np.abs(Vt), axis=1)])
        signs[signs == 0] = 1.0
        Vt = Vt * signs[:, None]

        var = s**2 / (n - 1)
        total = var.sum()
        ratio = var / total if total > 0 else np.zeros_like(var)

        k = self.n_components
        if k is None:
            k = max_k
        elif isinstance(k, float) and not isinstance(k, bool):
            if not 0.0 < k < 1.0:
                raise ValueError(f"float n_components must be in (0, 1); got {k}.")
            k = int(np.searchsorted(np.cumsum(ratio), k - 1e-12) + 1)
        elif isinstance(k, (int, np.integer)) and not isinstance(k, bool):
            if not 1 <= k <= max_k:
                raise ValueError(
                    f"n_components must be between 1 and min(n_samples, "
                    f"n_features)={max_k}; got {k}."
                )
        else:
            raise TypeError(f"n_components must be None, int, or float; got {k!r}.")
        k = int(min(k, max_k))

        # Assigned only now, so a bad n_components leaves no partial fit.
        self.mean_ = mean
        self.components_ = Vt[:k]
        self.singular_values_ = s[:k]
        self.explained_variance_ = var[:k]
        self.explained_variance_ratio_ = ratio[:k]
        self.n_components_ = k
        self.n_features_in_ = p
        return self

    def transform(self, X: ArrayLike) -> np.ndarray:
        """Project ``X`` onto the principal axes (the component scores).

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)

        Returns
        -------
        numpy.ndarray of shape (n_samples, n_components_)
        """
        check_is_fitted(self, "components_")
        X = check_array(X)
        check_n_features(self, X)
        return (X - self.mean_) @ self.components_.T

    def fit_transform(self, X: ArrayLike, y: ArrayLike | None = None) -> np.ndarray:
        """Fit the model and return the component scores of ``X``."""
        return self.fit(X).transform(X)

    def inverse_transform(self, Z: ArrayLike) -> np.ndarray:
        """Map component scores back to the original feature space.

        With fewer components than features this is the best rank-k
        reconstruction of the original data.
        """
        check_is_fitted(self, "components_")
        Z = check_array(Z, name="Z")
        if Z.shape[1] != self.n_components_:
            raise ValueError(
                f"Z has {Z.shape[1]} columns but the model has "
                f"{self.n_components_} components."
            )
        return Z @ self.components_ + self.mean_

    def reconstruction_error(self, X: ArrayLike) -> float:
        """Mean squared reconstruction error of ``X`` with the kept components."""
        X = check_array(X)
        X_hat = self.inverse_transform(self.transform(X))
        return float(np.mean((X - X_hat) ** 2))
