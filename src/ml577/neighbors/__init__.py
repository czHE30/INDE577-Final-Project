"""Nearest-neighbor methods for classification and regression."""

from ._knn import KNeighborsClassifier, KNeighborsRegressor, pairwise_distances

__all__ = ["KNeighborsClassifier", "KNeighborsRegressor", "pairwise_distances"]
