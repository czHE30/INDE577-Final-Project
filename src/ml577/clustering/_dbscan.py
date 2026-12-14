"""DBSCAN: density-based clustering with explicit noise."""

from __future__ import annotations

from collections import deque

import numpy as np

from .._validation import (
    ArrayLike,
    check_array,
    check_positive_float,
    check_positive_int,
    check_real,
)
from ..base import BaseEstimator
from ..neighbors import pairwise_distances

__all__ = ["DBSCAN", "NOISE"]

NOISE = -1


class DBSCAN(BaseEstimator):
    r"""Density-Based Spatial Clustering of Applications with Noise.

    A point is a **core point** if its :math:`\varepsilon`-neighborhood
    :math:`N_\varepsilon(x) = \{x' : d(x, x') \le \varepsilon\}` (which includes
    the point itself) contains at least ``min_samples`` points. Clusters are the
    connected components of core points, where two core points are connected if
    each lies in the other's neighborhood; **border points** (non-core points
    within :math:`\varepsilon` of a core point) join the cluster of the first
    core point that reaches them; all remaining points are **noise**
    (label ``-1``).

    Unlike K-means, DBSCAN does not need the number of clusters, can find
    non-convex clusters, and flags outliers, but it struggles when clusters have
    very different densities, and :math:`\varepsilon` depends on feature scale.

    Parameters
    ----------
    eps : float, default=0.5
        Neighborhood radius.
    min_samples : int, default=5
        Minimum neighborhood size (including the point) for a core point.
    p : float, default=2
        Minkowski exponent of the distance (2 = Euclidean).

    Attributes
    ----------
    labels_ : numpy.ndarray of shape (n_samples,)
        Cluster index of each point; noise is ``-1``. Clusters are numbered in
        the order they are discovered, scanning points by index, so results are
        deterministic.
    core_sample_indices_ : numpy.ndarray
        Indices of the core points.
    n_clusters_ : int
        Number of clusters found (noise excluded).
    n_features_in_ : int
        Number of features seen during ``fit``.

    Notes
    -----
    This implementation computes the full pairwise distance matrix, which uses
    O(n^2) memory; it is intended for data sets of up to a few thousand rows.
    """

    def __init__(self, eps: float = 0.5, min_samples: int = 5, p: float = 2) -> None:
        self.eps = eps
        self.min_samples = min_samples
        self.p = p

    def fit(self, X: ArrayLike, y: ArrayLike | None = None) -> DBSCAN:
        """Cluster ``X``.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Data to cluster.
        y : ignored
            Present for API consistency.

        Returns
        -------
        self : DBSCAN
            The fitted estimator.

        Raises
        ------
        ValueError
            If ``eps`` is not a finite positive number, ``min_samples`` is
            smaller than 1, or ``X`` is not a finite non-empty 2-D array.
        """
        eps = check_positive_float(self.eps, "eps")
        min_samples = check_positive_int(self.min_samples, "min_samples")
        check_real(self.p, "p", low=1)  # Minkowski distances need p >= 1
        X = check_array(X)
        n = X.shape[0]
        neighborhoods = [
            np.flatnonzero(row <= eps) for row in pairwise_distances(X, X, self.p)
        ]
        is_core = np.array([nb.size >= min_samples for nb in neighborhoods])

        labels = np.full(n, NOISE, dtype=int)
        cluster = 0
        for i in range(n):
            if labels[i] != NOISE or not is_core[i]:
                continue
            # Breadth-first expansion from an unlabeled core point.
            labels[i] = cluster
            queue = deque([i])
            while queue:
                j = queue.popleft()
                if not is_core[j]:
                    continue  # border points do not expand the cluster
                for q in neighborhoods[j]:
                    if labels[q] == NOISE:
                        labels[q] = cluster
                        queue.append(q)
            cluster += 1

        self.labels_ = labels
        self.core_sample_indices_ = np.flatnonzero(is_core)
        self.n_clusters_ = cluster
        self.n_features_in_ = X.shape[1]
        return self

    def fit_predict(self, X: ArrayLike, y: ArrayLike | None = None) -> np.ndarray:
        """Fit the model and return the cluster label of each row.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Data to cluster.
        y : ignored
            Present for API consistency.

        Returns
        -------
        numpy.ndarray of shape (n_samples,)
            ``labels_`` after fitting: cluster indices ``0, 1, ...`` and
            ``-1`` (:data:`NOISE`) for noise points.

        Raises
        ------
        ValueError
            If ``eps`` is not a finite positive number, ``min_samples`` is
            smaller than 1, or ``X`` is not a finite non-empty 2-D array.

        Notes
        -----
        DBSCAN has no ``predict`` method: the clusters are defined only for
        the points it was fitted on.
        """
        return self.fit(X).labels_
