"""K-means clustering with k-means++ initialization (Lloyd's algorithm)."""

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
)
from ..base import BaseEstimator

__all__ = ["KMeans"]


def _sq_distances(X: np.ndarray, C: np.ndarray) -> np.ndarray:
    d = np.sum(X**2, axis=1)[:, None] + np.sum(C**2, axis=1)[None, :] - 2 * X @ C.T
    return np.maximum(d, 0.0)


class KMeans(BaseEstimator):
    r"""K-means clustering.

    K-means partitions the data into :math:`K` clusters by minimizing the
    within-cluster sum of squares (inertia)

    .. math:: J = \sum_{i=1}^n \lVert x_i - \mu_{c(i)} \rVert^2 .

    Lloyd's algorithm alternates two steps, each of which can only lower
    :math:`J`: assign every point to its nearest center, then move every center
    to the mean of its points. It therefore converges, but only to a local
    minimum, so the algorithm is restarted ``n_init`` times and the lowest-
    inertia run is kept. Centers are seeded with k-means++, which picks each new
    seed with probability proportional to its squared distance from the seeds
    already chosen.

    Parameters
    ----------
    n_clusters : int, default=8
        Number of clusters ``K``.
    init : {"k-means++", "random"}, default="k-means++"
        Seeding method.
    n_init : int, default=10
        Number of restarts with different seeds.
    max_iter : int, default=300
        Maximum Lloyd iterations per restart.
    tol : float, default=1e-6
        Converged when no center moves more than ``tol`` (Euclidean).
    random_state : None, int or numpy.random.Generator, default=None
        Controls seeding.

    Attributes
    ----------
    cluster_centers_ : numpy.ndarray of shape (n_clusters, n_features)
        Final centers.
    labels_ : numpy.ndarray of shape (n_samples,)
        Cluster index of each training point.
    inertia_ : float
        Within-cluster sum of squares of the best run.
    n_iter_ : int
        Lloyd iterations used by the best run.
    n_features_in_ : int
        Number of features seen during ``fit``.

    Notes
    -----
    K-means assumes roughly spherical clusters of similar size and is
    sensitive to feature scale and outliers.
    """

    def __init__(
        self,
        n_clusters: int = 8,
        init: str = "k-means++",
        n_init: int = 10,
        max_iter: int = 300,
        tol: float = 1e-6,
        random_state: SeedLike = None,
    ) -> None:
        self.n_clusters = n_clusters
        self.init = init
        self.n_init = n_init
        self.max_iter = max_iter
        self.tol = tol
        self.random_state = random_state

    def _seed(self, X: np.ndarray, k: int, rng: np.random.Generator) -> np.ndarray:
        n = X.shape[0]
        if self.init == "random":
            return X[rng.choice(n, k, replace=False)].copy()
        centers = [X[rng.integers(n)]]
        d2 = _sq_distances(X, np.asarray(centers))[:, 0]
        for _ in range(1, k):
            total = d2.sum()
            if total == 0:  # all remaining points coincide with a center
                idx = rng.integers(n)
            else:
                idx = rng.choice(n, p=d2 / total)
            centers.append(X[idx])
            d2 = np.minimum(d2, _sq_distances(X, X[idx][None, :])[:, 0])
        return np.asarray(centers, dtype=float)

    def _lloyd(self, X: np.ndarray, centers: np.ndarray, rng: np.random.Generator):
        k = centers.shape[0]
        for it in range(1, int(self.max_iter) + 1):  # noqa: B007 (used below)
            labels = np.argmin(_sq_distances(X, centers), axis=1)
            new = centers.copy()
            for j in range(k):
                members = X[labels == j]
                if members.size:
                    new[j] = members.mean(axis=0)
                else:
                    # Re-seed an empty cluster at the point farthest from its center.
                    far = np.argmax(np.min(_sq_distances(X, new), axis=1))
                    new[j] = X[far]
            shift = np.max(np.linalg.norm(new - centers, axis=1))
            centers = new
            if shift <= self.tol:
                break
        labels = np.argmin(_sq_distances(X, centers), axis=1)
        inertia = float(np.sum((X - centers[labels]) ** 2))
        return centers, labels, inertia, it

    def fit(self, X: ArrayLike, y: ArrayLike | None = None) -> KMeans:
        """Cluster ``X``.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
        y : ignored

        Returns
        -------
        KMeans
            The fitted estimator.
        """
        if self.init not in ("k-means++", "random"):
            raise ValueError(
                f"init must be 'k-means++' or 'random'; got {self.init!r}."
            )
        k = check_positive_int(self.n_clusters, "n_clusters")
        n_init = check_positive_int(self.n_init, "n_init")
        check_positive_int(self.max_iter, "max_iter")
        check_positive_float(self.tol, "tol", allow_zero=True)
        X = check_array(X)
        if k > X.shape[0]:
            raise ValueError(
                f"n_clusters={k} is larger than the number of samples ({X.shape[0]})."
            )
        rng = check_random_state(self.random_state)
        best = None
        for _ in range(n_init):
            result = self._lloyd(X, self._seed(X, k, rng), rng)
            if best is None or result[2] < best[2]:
                best = result
        self.cluster_centers_, self.labels_, self.inertia_, self.n_iter_ = best
        self.n_features_in_ = X.shape[1]
        return self

    def predict(self, X: ArrayLike) -> np.ndarray:
        """Assign each row of ``X`` to its nearest learned center."""
        check_is_fitted(self, "cluster_centers_")
        X = check_array(X)
        check_n_features(self, X)
        return np.argmin(_sq_distances(X, self.cluster_centers_), axis=1)

    def fit_predict(self, X: ArrayLike, y: ArrayLike | None = None) -> np.ndarray:
        """Fit and return the training labels."""
        return self.fit(X).labels_

    def transform(self, X: ArrayLike) -> np.ndarray:
        """Return the Euclidean distance from each row to every center."""
        check_is_fitted(self, "cluster_centers_")
        X = check_array(X)
        check_n_features(self, X)
        return np.sqrt(_sq_distances(X, self.cluster_centers_))
