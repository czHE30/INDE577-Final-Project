"""Gradient boosting with regression trees as weak learners."""

from __future__ import annotations

from collections.abc import Iterator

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
from ..base import BaseEstimator, RegressorMixin
from ..trees import DecisionTreeRegressor

__all__ = ["GradientBoostingRegressor"]


class GradientBoostingRegressor(RegressorMixin, BaseEstimator):
    r"""Gradient-boosted regression trees for squared-error loss.

    Boosting builds an additive model :math:`F_M(x) = F_0 + \nu\sum_{m=1}^M
    h_m(x)` stage by stage. For the loss :math:`L = \tfrac12 (y - F)^2` the
    negative gradient at stage :math:`m` is the residual
    :math:`r_i = y_i - F_{m-1}(x_i)`; a shallow regression tree :math:`h_m` is
    fitted to these residuals and added with shrinkage (learning rate)
    :math:`\nu`. :math:`F_0` is the training mean, the best constant.
    Unlike a random forest, which averages independent deep trees to reduce
    variance, boosting adds dependent shallow trees to reduce bias.

    Parameters
    ----------
    n_estimators : int, default=100
        Number of boosting stages ``M``.
    learning_rate : float, default=0.1
        Shrinkage ``nu`` applied to each tree; smaller values need more stages
        but usually generalize better.
    max_depth : int, default=3
        Depth of each weak-learner tree.
    min_samples_leaf : int, default=1
        Minimum samples in each leaf of the weak learners.
    subsample : float, default=1.0
        Fraction of rows drawn (without replacement) for each stage; values
        below 1 give stochastic gradient boosting.
    random_state : None, int or numpy.random.Generator, default=None
        Controls row subsampling.

    Attributes
    ----------
    init_ : float
        Initial constant prediction ``F_0``.
    estimators_ : list of DecisionTreeRegressor
        The fitted weak learners.
    train_score_ : numpy.ndarray of shape (n_estimators,)
        Training mean squared error after each stage.
    feature_importances_ : numpy.ndarray of shape (n_features,)
        Mean impurity-based importance over stages.
    n_features_in_ : int
        Number of features seen during ``fit``.
    """

    def __init__(
        self,
        n_estimators: int = 100,
        learning_rate: float = 0.1,
        max_depth: int = 3,
        min_samples_leaf: int = 1,
        subsample: float = 1.0,
        random_state: SeedLike = None,
    ) -> None:
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.max_depth = max_depth
        self.min_samples_leaf = min_samples_leaf
        self.subsample = subsample
        self.random_state = random_state

    def fit(self, X: ArrayLike, y: ArrayLike) -> GradientBoostingRegressor:
        """Fit the boosted ensemble.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
        y : array-like of shape (n_samples,)

        Returns
        -------
        GradientBoostingRegressor
        """
        n_stages = check_positive_int(self.n_estimators, "n_estimators")
        nu = check_positive_float(self.learning_rate, "learning_rate")
        check_positive_int(self.max_depth, "max_depth")
        check_positive_int(self.min_samples_leaf, "min_samples_leaf")
        check_real(self.subsample, "subsample", low=0, high=1, low_inclusive=False)
        X, y = check_X_y(X, y)
        rng = check_random_state(self.random_state)
        n = X.shape[0]
        n_sub = max(1, int(round(self.subsample * n)))

        # Build the ensemble in local variables; assign only after success.
        init = float(y.mean())
        F = np.full(n, init)
        estimators, scores = [], []
        for _ in range(n_stages):
            residual = y - F  # negative gradient of 0.5 * (y - F)^2
            idx = rng.choice(n, n_sub, replace=False) if n_sub < n else np.arange(n)
            tree = DecisionTreeRegressor(
                max_depth=self.max_depth, min_samples_leaf=self.min_samples_leaf
            )
            tree.fit(X[idx], residual[idx])
            F += nu * tree.predict(X)
            estimators.append(tree)
            scores.append(float(np.mean((y - F) ** 2)))
        self.init_ = init
        self.estimators_ = estimators
        self.train_score_ = np.asarray(scores)
        self.feature_importances_ = np.mean(
            [t.feature_importances_ for t in estimators], axis=0
        )
        self.n_features_in_ = X.shape[1]
        return self

    def staged_predict(self, X: ArrayLike) -> Iterator[np.ndarray]:
        """Yield predictions after each boosting stage (for learning curves).

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)

        Yields
        ------
        numpy.ndarray of shape (n_samples,)
        """
        check_is_fitted(self, "estimators_")
        X = check_array(X)
        check_n_features(self, X)
        F = np.full(X.shape[0], self.init_)
        for tree in self.estimators_:
            F = F + self.learning_rate * tree.predict(X)
            yield F

    def predict(self, X: ArrayLike) -> np.ndarray:
        """Return ``F_0 + nu * sum_m h_m(X)``."""
        check_is_fitted(self, "estimators_")
        X = check_array(X)
        check_n_features(self, X)
        F = np.full(X.shape[0], self.init_)
        for tree in self.estimators_:
            F += self.learning_rate * tree.predict(X)
        return F
