"""Random forests: bagged, feature-subsampled decision trees."""

from __future__ import annotations

import numpy as np

from .._validation import (
    ArrayLike,
    SeedLike,
    check_array,
    check_bool,
    check_is_fitted,
    check_n_features,
    check_positive_int,
    check_random_state,
    check_X_y,
)
from ..base import BaseEstimator, ClassifierMixin, RegressorMixin
from ..trees import DecisionTreeClassifier, DecisionTreeRegressor

__all__ = ["RandomForestClassifier", "RandomForestRegressor"]

_FOREST_DOC = """
    Parameters
    ----------
    n_estimators : int, default=100
        Number of trees.
    max_depth : int or None, default=None
        Maximum depth of each tree.
    min_samples_split : int, default=2
        Minimum samples needed to split a node.
    min_samples_leaf : int, default=1
        Minimum samples in each leaf.
    max_features : None, "sqrt", "log2", int or float
        Features examined at each split (see the class default).
    bootstrap : bool, default=True
        Whether each tree is trained on a bootstrap resample of the data.
    oob_score : bool, default=False
        If True (requires ``bootstrap``), estimate generalization performance
        from out-of-bag samples, i.e. the training rows each tree did not see.
    random_state : None, int or numpy.random.Generator, default=None
        Controls bootstrap resampling and per-split feature subsampling.

    Attributes
    ----------
    estimators_ : list of decision trees
        The fitted trees.
    feature_importances_ : numpy.ndarray of shape (n_features,)
        Mean of the trees' impurity-based importances.
    oob_score_ : float
        Out-of-bag score (accuracy or R^2); only when ``oob_score=True``.
    n_features_in_ : int
        Number of features seen during ``fit``.
"""


class _BaseForest(BaseEstimator):
    _tree_class: type = DecisionTreeRegressor

    def __init__(
        self,
        n_estimators: int = 100,
        max_depth: int | None = None,
        min_samples_split: int = 2,
        min_samples_leaf: int = 1,
        max_features: int | float | str | None = "sqrt",
        bootstrap: bool = True,
        oob_score: bool = False,
        random_state: SeedLike = None,
    ) -> None:
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf
        self.max_features = max_features
        self.bootstrap = bootstrap
        self.oob_score = oob_score
        self.random_state = random_state

    def _validate_params(self) -> tuple[int, bool, bool]:
        """Return ``(n_estimators, bootstrap, oob_score)`` after checking them."""
        n_trees = check_positive_int(self.n_estimators, "n_estimators")
        bootstrap = check_bool(self.bootstrap, "bootstrap")
        oob_score = check_bool(self.oob_score, "oob_score")
        if oob_score and not bootstrap:
            raise ValueError("oob_score=True requires bootstrap=True.")
        return n_trees, bootstrap, oob_score

    def _fit_trees(
        self, X: np.ndarray, y: np.ndarray, n_trees: int, bootstrap: bool
    ) -> tuple[list, list[np.ndarray]]:
        """Fit every tree; return the trees and the in-bag row indices of each.

        Nothing is stored on the estimator here, so a tree that fails to fit
        (for example because of a bad ``max_depth``) leaves no partial forest.
        """
        rng = check_random_state(self.random_state)
        n = X.shape[0]
        estimators, in_bag = [], []
        for _ in range(n_trees):
            idx = rng.integers(0, n, size=n) if bootstrap else np.arange(n)
            tree = self._tree_class(
                max_depth=self.max_depth,
                min_samples_split=self.min_samples_split,
                min_samples_leaf=self.min_samples_leaf,
                max_features=self.max_features,
                random_state=rng,  # shared generator: trees differ, run reproducible
            )
            tree.fit(X[idx], y[idx])
            estimators.append(tree)
            in_bag.append(idx)
        return estimators, in_bag

    def _store_fit(self, X: np.ndarray, estimators: list, oob: float | None) -> None:
        """Copy the results of a successful fit onto the estimator."""
        self.estimators_ = estimators
        self.feature_importances_ = np.mean(
            [t.feature_importances_ for t in estimators], axis=0
        )
        self.n_features_in_ = X.shape[1]
        if oob is not None:
            self.oob_score_ = oob
        elif hasattr(self, "oob_score_"):
            del self.oob_score_  # left over from an earlier fit with oob_score=True

    def _check_X(self, X: ArrayLike) -> np.ndarray:
        check_is_fitted(self, "estimators_")
        X = check_array(X)
        check_n_features(self, X)
        return X


class RandomForestClassifier(ClassifierMixin, _BaseForest):
    __doc__ = r"""Random forest classifier: an average of decorrelated classification
    trees.

    Each tree is grown on a bootstrap resample, and at each split it examines
    only a random subset of ``max_features`` features. Averaging many such
    high-variance, low-bias trees reduces variance: for :math:`B` trees with
    variance :math:`\sigma^2` and pairwise correlation :math:`\rho`, the
    average has variance :math:`\rho\sigma^2 + (1-\rho)\sigma^2/B`, and feature
    subsampling lowers :math:`\rho`. The forest predicts the class with the
    largest mean predicted probability across trees (soft voting).
""" + _FOREST_DOC.replace(
        'max_features : None, "sqrt", "log2", int or float',
        'max_features : None, "sqrt", "log2", int or float, default="sqrt"',
    )
    _tree_class = DecisionTreeClassifier

    def fit(self, X: ArrayLike, y: ArrayLike) -> RandomForestClassifier:
        """Fit the forest.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Training features.
        y : array-like of shape (n_samples,)
            Class labels (any type that ``numpy.unique`` can sort).

        Returns
        -------
        self : RandomForestClassifier
            The fitted estimator.

        Raises
        ------
        ValueError
            If ``n_estimators`` is not a positive integer, ``oob_score=True``
            is combined with ``bootstrap=False``, a tree hyperparameter is
            invalid, or ``X`` and ``y`` are not valid arrays with the same
            number of samples.
        """
        n_trees, bootstrap, oob_score = self._validate_params()
        X, y = check_X_y(X, y, y_numeric=False)
        classes, y_idx = np.unique(y, return_inverse=True)
        estimators, in_bag = self._fit_trees(X, y_idx, n_trees, bootstrap)
        oob_result = None
        if oob_score:
            k = classes.size
            votes = np.zeros((X.shape[0], k))
            for tree, idx in zip(estimators, in_bag, strict=True):
                oob = np.setdiff1d(np.arange(X.shape[0]), idx)
                if oob.size:
                    votes[oob[:, None], tree.classes_[None, :]] += tree.predict_proba(
                        X[oob]
                    )
            seen = votes.sum(axis=1) > 0
            oob_result = float(np.mean(np.argmax(votes[seen], 1) == y_idx[seen]))
        self.classes_ = classes
        self._store_fit(X, estimators, oob_result)
        return self

    def predict_proba(self, X: ArrayLike) -> np.ndarray:
        r"""Return the mean class probabilities over trees, shape (n, n_classes).

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Samples to classify.

        Returns
        -------
        numpy.ndarray of shape (n_samples, n_classes)
            Average of the trees' leaf class proportions (columns ordered as
            ``classes_``); each row sums to one.

        Raises
        ------
        NotFittedError
            If called before ``fit``.
        ValueError
            If ``X`` is not a finite 2-D array or has a different number of
            features than the training data.

        Notes
        -----
        :math:`P(y = c \mid x) = \frac{1}{B}\sum_{b=1}^{B} P_b(y = c \mid x)`,
        where :math:`P_b` is tree :math:`b`'s predicted probability. A tree
        whose bootstrap sample missed a class contributes zero for that class.
        """
        X = self._check_X(X)
        proba = np.zeros((X.shape[0], self.classes_.size))
        for tree in self.estimators_:
            # A bootstrap sample can miss a class: map the tree's columns back.
            proba[:, tree.classes_] += tree.predict_proba(X)
        return proba / len(self.estimators_)

    def predict(self, X: ArrayLike) -> np.ndarray:
        """Return the class with the highest mean probability.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Samples to classify.

        Returns
        -------
        numpy.ndarray of shape (n_samples,)
            Labels from ``classes_`` (soft voting; ties go to the class that
            comes first in ``classes_``).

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


class RandomForestRegressor(RegressorMixin, _BaseForest):
    __doc__ = r"""Random forest regressor: the mean prediction of decorrelated
    regression trees.

    Trees are grown on bootstrap resamples with per-split feature subsampling,
    and the forest predicts :math:`\hat y(x) = \frac{1}{B}\sum_b T_b(x)`.
""" + _FOREST_DOC.replace(
        'max_features : None, "sqrt", "log2", int or float',
        'max_features : None, "sqrt", "log2", int or float, default=1.0',
    )
    _tree_class = DecisionTreeRegressor

    def __init__(
        self,
        n_estimators: int = 100,
        max_depth: int | None = None,
        min_samples_split: int = 2,
        min_samples_leaf: int = 1,
        max_features: int | float | str | None = 1.0,
        bootstrap: bool = True,
        oob_score: bool = False,
        random_state: SeedLike = None,
    ) -> None:
        super().__init__(
            n_estimators=n_estimators,
            max_depth=max_depth,
            min_samples_split=min_samples_split,
            min_samples_leaf=min_samples_leaf,
            max_features=max_features,
            bootstrap=bootstrap,
            oob_score=oob_score,
            random_state=random_state,
        )

    def fit(self, X: ArrayLike, y: ArrayLike) -> RandomForestRegressor:
        """Fit the forest.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Training features.
        y : array-like of shape (n_samples,)
            Real-valued targets.

        Returns
        -------
        self : RandomForestRegressor
            The fitted estimator.

        Raises
        ------
        ValueError
            If ``n_estimators`` is not a positive integer, ``oob_score=True``
            is combined with ``bootstrap=False``, a tree hyperparameter is
            invalid, or ``X`` and ``y`` are not valid arrays with the same
            number of samples.
        """
        n_trees, bootstrap, oob_score = self._validate_params()
        X, y = check_X_y(X, y)
        estimators, in_bag = self._fit_trees(X, y, n_trees, bootstrap)
        oob_result = None
        if oob_score:
            total = np.zeros(X.shape[0])
            count = np.zeros(X.shape[0])
            for tree, idx in zip(estimators, in_bag, strict=True):
                oob = np.setdiff1d(np.arange(X.shape[0]), idx)
                if oob.size:
                    total[oob] += tree.predict(X[oob])
                    count[oob] += 1
            seen = count > 0
            pred = total[seen] / count[seen]
            resid = np.sum((y[seen] - pred) ** 2)
            tot = np.sum((y[seen] - y[seen].mean()) ** 2)
            oob_result = float(1 - resid / tot) if tot > 0 else 0.0
        self._store_fit(X, estimators, oob_result)
        return self

    def predict(self, X: ArrayLike) -> np.ndarray:
        r"""Return the mean tree prediction for each row of ``X``.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Samples to predict.

        Returns
        -------
        numpy.ndarray of shape (n_samples,)
            :math:`\hat y(x) = \frac{1}{B}\sum_b T_b(x)` (float64).

        Raises
        ------
        NotFittedError
            If called before ``fit``.
        ValueError
            If ``X`` is not a finite 2-D array or has a different number of
            features than the training data.
        """
        X = self._check_X(X)
        return np.mean([tree.predict(X) for tree in self.estimators_], axis=0)
