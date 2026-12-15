"""Classification and regression trees (CART) grown by greedy impurity reduction."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass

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
    check_X_y,
)
from ..base import BaseEstimator, ClassifierMixin, RegressorMixin

__all__ = ["DecisionTreeClassifier", "DecisionTreeRegressor", "Tree"]

_LEAF = -1


@dataclass
class Tree:
    """Array representation of a fitted binary tree.

    Node ``i`` is a leaf when ``feature[i] == -1``. Otherwise samples with
    ``x[feature[i]] <= threshold[i]`` go to ``left[i]`` and the rest go to
    ``right[i]``.

    Attributes
    ----------
    feature : numpy.ndarray of int
        Split feature of each node (-1 for leaves).
    threshold : numpy.ndarray of float
        Split threshold of each node (NaN for leaves).
    left, right : numpy.ndarray of int
        Child node indices (-1 for leaves).
    value : numpy.ndarray
        Prediction stored at each node: class probabilities of shape
        (n_nodes, n_classes) for classification, the mean target of shape
        (n_nodes,) for regression.
    impurity : numpy.ndarray of float
        Impurity of the training samples that reached each node.
    n_samples : numpy.ndarray of int
        Number of training samples that reached each node.
    depth : numpy.ndarray of int
        Depth of each node (root = 0).
    """

    feature: np.ndarray
    threshold: np.ndarray
    left: np.ndarray
    right: np.ndarray
    value: np.ndarray
    impurity: np.ndarray
    n_samples: np.ndarray
    depth: np.ndarray

    @property
    def node_count(self) -> int:
        """Total number of nodes (internal nodes plus leaves)."""
        return int(self.feature.size)


def _gini(counts: np.ndarray, n: np.ndarray) -> np.ndarray:
    p = counts / n[..., None]
    return 1.0 - np.sum(p**2, axis=-1)


def _entropy(counts: np.ndarray, n: np.ndarray) -> np.ndarray:
    p = counts / n[..., None]
    with np.errstate(divide="ignore", invalid="ignore"):
        logp = np.where(p > 0, np.log2(p), 0.0)
    return -np.sum(p * logp, axis=-1)


class _BaseDecisionTree(BaseEstimator):
    _criteria: tuple[str, ...] = ()

    def __init__(
        self,
        criterion: str,
        max_depth: int | None = None,
        min_samples_split: int = 2,
        min_samples_leaf: int = 1,
        max_features: int | float | str | None = None,
        min_impurity_decrease: float = 0.0,
        random_state: SeedLike = None,
    ) -> None:
        self.criterion = criterion
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf
        self.max_features = max_features
        self.min_impurity_decrease = min_impurity_decrease
        self.random_state = random_state

    # ----- hooks implemented by the subclasses -------------------------------
    def _node_value(self, idx: np.ndarray) -> np.ndarray | float:
        raise NotImplementedError

    def _node_impurity(self, idx: np.ndarray) -> float:
        raise NotImplementedError

    def _split_impurities(
        self, idx_sorted: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """Impurity of the left and right child for every split position."""
        raise NotImplementedError

    # ----- shared machinery ---------------------------------------------------
    def _validate_params(self, n_features: int) -> None:
        if self.criterion not in self._criteria:
            raise ValueError(
                f"criterion must be one of {self._criteria}; got {self.criterion!r}."
            )
        if self.max_depth is not None:
            check_positive_int(self.max_depth, "max_depth")
        check_positive_int(self.min_samples_split, "min_samples_split", minimum=2)
        check_positive_int(self.min_samples_leaf, "min_samples_leaf")
        check_positive_float(
            self.min_impurity_decrease, "min_impurity_decrease", allow_zero=True
        )
        self._n_split_features = self._resolve_max_features(n_features)

    def _resolve_max_features(self, n_features: int) -> int:
        mf = self.max_features
        if mf is None:
            return n_features
        if mf == "sqrt":
            return max(1, int(np.sqrt(n_features)))
        if mf == "log2":
            return max(1, int(np.log2(n_features)))
        if isinstance(mf, float) and not isinstance(mf, bool):
            if not 0.0 < mf <= 1.0:
                raise ValueError(f"float max_features must be in (0, 1]; got {mf}.")
            return max(1, int(mf * n_features))
        if isinstance(mf, (int, np.integer)) and not isinstance(mf, bool):
            if not 1 <= mf <= n_features:
                raise ValueError(
                    f"int max_features must be in [1, {n_features}]; got {mf}."
                )
            return int(mf)
        raise ValueError(
            "max_features must be None, 'sqrt', 'log2', an int, or a float; "
            f"got {mf!r}."
        )

    def _best_split(
        self, idx: np.ndarray, parent_impurity: float
    ) -> tuple[float, int, float, np.ndarray, np.ndarray] | None:
        """Search the candidate features for the split with the largest gain.

        Returns ``(gain, feature, threshold, left_idx, right_idx)`` or ``None``
        when no split satisfies ``min_samples_leaf``.
        """
        n = idx.size
        msl = self.min_samples_leaf
        n_left = np.arange(1, n)
        n_right = n - n_left
        if self._n_split_features < self.n_features_in_:
            features = self._rng.choice(
                self.n_features_in_, self._n_split_features, replace=False
            )
        else:
            features = np.arange(self.n_features_in_)

        best = None
        best_gain = 0.0
        for j in features:
            x = self._X[idx, j]
            order = np.argsort(x, kind="stable")
            xs = x[order]
            valid = (xs[:-1] < xs[1:]) & (n_left >= msl) & (n_right >= msl)
            if not valid.any():
                continue
            imp_left, imp_right = self._split_impurities(idx[order])
            weighted = n_left * imp_left + n_right * imp_right
            weighted = np.where(valid, weighted, np.inf)
            pos = int(np.argmin(weighted))
            gain = n * parent_impurity - weighted[pos]
            if gain > best_gain + 1e-12:
                threshold = 0.5 * (xs[pos] + xs[pos + 1])
                if threshold >= xs[pos + 1]:  # floating-point midpoint guard
                    threshold = xs[pos]
                best_gain = gain
                best = (
                    gain,
                    int(j),
                    float(threshold),
                    idx[order[: pos + 1]],
                    idx[order[pos + 1 :]],
                )
        return best

    def _grow(self, X: np.ndarray) -> None:
        n_total = X.shape[0]
        feature, threshold, left, right = [], [], [], []
        value, impurity, n_samples, depth = [], [], [], []
        importances = np.zeros(self.n_features_in_)

        def new_node(idx: np.ndarray, d: int) -> int:
            feature.append(_LEAF)
            threshold.append(np.nan)
            left.append(_LEAF)
            right.append(_LEAF)
            value.append(self._node_value(idx))
            impurity.append(self._node_impurity(idx))
            n_samples.append(idx.size)
            depth.append(d)
            return len(feature) - 1

        root = new_node(np.arange(n_total), 0)
        stack = [(root, np.arange(n_total))]
        while stack:
            node, idx = stack.pop()
            d, imp = depth[node], impurity[node]
            if (
                (self.max_depth is not None and d >= self.max_depth)
                or idx.size < self.min_samples_split
                or idx.size < 2 * self.min_samples_leaf
                or imp <= 1e-12
            ):
                continue
            split = self._best_split(idx, imp)
            if split is None:
                continue
            gain, j, thr, left_idx, right_idx = split
            if gain / n_total < self.min_impurity_decrease:
                continue
            feature[node], threshold[node] = j, thr
            importances[j] += gain
            left_node = new_node(left_idx, d + 1)
            right_node = new_node(right_idx, d + 1)
            left[node], right[node] = left_node, right_node
            # Push right first so the left subtree is numbered first.
            stack.append((right_node, right_idx))
            stack.append((left_node, left_idx))

        self.tree_ = Tree(
            feature=np.asarray(feature, dtype=int),
            threshold=np.asarray(threshold, dtype=float),
            left=np.asarray(left, dtype=int),
            right=np.asarray(right, dtype=int),
            value=np.asarray(value, dtype=float),
            impurity=np.asarray(impurity, dtype=float),
            n_samples=np.asarray(n_samples, dtype=int),
            depth=np.asarray(depth, dtype=int),
        )
        total = importances.sum()
        self.feature_importances_ = importances / total if total > 0 else importances

    def _fit(self, X: np.ndarray) -> None:
        # The caller has already run _validate_params, before setting any
        # fitted attribute, so bad hyperparameters never leave partial state.
        self.n_features_in_ = X.shape[1]
        self._rng = check_random_state(self.random_state)
        self._X = X
        try:
            self._grow(X)
        finally:
            # Do not keep a reference to the training data in the fitted model.
            del self._X, self._rng

    def apply(self, X: ArrayLike) -> np.ndarray:
        """Return the index of the leaf that each row of ``X`` falls into.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Samples to route through the tree.

        Returns
        -------
        numpy.ndarray of shape (n_samples,)
            Integer node index (into the arrays of ``tree_``) of the leaf
            reached by each row. A row goes left when
            ``x[feature] <= threshold``.

        Raises
        ------
        NotFittedError
            If called before ``fit``.
        ValueError
            If ``X`` is not a finite 2-D array or has a different number of
            features than the training data.
        """
        check_is_fitted(self, "tree_")
        X = check_array(X)
        check_n_features(self, X)
        t = self.tree_
        node = np.zeros(X.shape[0], dtype=int)
        active = t.feature[node] != _LEAF
        while active.any():
            rows = np.flatnonzero(active)
            cur = node[rows]
            go_left = X[rows, t.feature[cur]] <= t.threshold[cur]
            node[rows] = np.where(go_left, t.left[cur], t.right[cur])
            active = t.feature[node] != _LEAF
        return node

    def get_depth(self) -> int:
        """Return the maximum depth of the fitted tree.

        Returns
        -------
        int
            Depth of the deepest leaf; a tree that is a single leaf has
            depth 0.

        Raises
        ------
        NotFittedError
            If called before ``fit``.
        """
        check_is_fitted(self, "tree_")
        return int(self.tree_.depth.max())

    def get_n_leaves(self) -> int:
        """Return the number of leaves of the fitted tree.

        Returns
        -------
        int
            Number of nodes with no children.

        Raises
        ------
        NotFittedError
            If called before ``fit``.
        """
        check_is_fitted(self, "tree_")
        return int(np.sum(self.tree_.feature == _LEAF))

    def export_text(
        self, feature_names: Sequence[str] | None = None, decimals: int = 3
    ) -> str:
        """Return a human-readable description of the fitted tree.

        Parameters
        ----------
        feature_names : sequence of str, optional
            Names used instead of ``x[0]``, ``x[1]``, ...
        decimals : int, default=3
            Number of decimals for thresholds and leaf values.

        Returns
        -------
        str
            One line per node, indented by depth. Internal nodes appear twice
            (``name <= threshold`` and ``name > threshold``); leaves show the
            majority class (classifier) or the mean target (regressor) and
            the number of training samples.

        Raises
        ------
        NotFittedError
            If called before ``fit``.
        ValueError
            If ``feature_names`` does not have one name per feature.
        """
        check_is_fitted(self, "tree_")
        t = self.tree_
        names = (
            list(feature_names)
            if feature_names is not None
            else [f"x[{j}]" for j in range(self.n_features_in_)]
        )
        if len(names) != self.n_features_in_:
            raise ValueError("feature_names must have one name per feature.")
        lines: list[str] = []

        def leaf_text(i: int) -> str:
            if t.value.ndim == 2:
                label = self.classes_[int(np.argmax(t.value[i]))]
                label = label.item() if isinstance(label, np.generic) else label
                return f"class: {label!r}"
            return f"value: {t.value[i]:.{decimals}f}"

        def walk(i: int, indent: str) -> None:
            if t.feature[i] == _LEAF:
                lines.append(f"{indent}|--- {leaf_text(i)} (n={t.n_samples[i]})")
                return
            name, thr = names[t.feature[i]], t.threshold[i]
            lines.append(f"{indent}|--- {name} <= {thr:.{decimals}f}")
            walk(t.left[i], indent + "|   ")
            lines.append(f"{indent}|--- {name} >  {thr:.{decimals}f}")
            walk(t.right[i], indent + "|   ")

        walk(0, "")
        return "\n".join(lines)


_TREE_PARAMS_DOC = """
    Parameters
    ----------
    criterion : str
        Impurity measure (see the class description).
    max_depth : int or None, default=None
        Maximum depth; ``None`` grows until leaves are pure or too small.
    min_samples_split : int, default=2
        Minimum number of samples a node needs to be split.
    min_samples_leaf : int, default=1
        Minimum number of samples in each child.
    max_features : None, "sqrt", "log2", int or float, default=None
        Number of randomly chosen features examined at each split. ``None``
        examines all features (a deterministic tree); smaller values give the
        decorrelated trees used by random forests. If none of the sampled
        features can split a node (for example, all are constant there), the
        node becomes a leaf; scikit-learn instead keeps drawing more features.
    min_impurity_decrease : float, default=0.0
        Split only if the weighted impurity decrease, divided by the number of
        training samples, is at least this large.
    random_state : None, int or numpy.random.Generator, default=None
        Controls the feature subsampling when ``max_features`` is set.
"""


class DecisionTreeClassifier(ClassifierMixin, _BaseDecisionTree):
    __doc__ = (
        r"""Classification tree grown by greedy minimization of Gini or entropy.

    At each node the tree considers every feature :math:`j` and every threshold
    :math:`t` halfway between consecutive sorted values, and chooses the split
    that maximizes the impurity decrease

    .. math::

        \Delta = n\,I(S) - n_L\,I(S_L) - n_R\,I(S_R),

    where :math:`I` is the Gini index :math:`1 - \sum_k p_k^2` or the entropy
    :math:`-\sum_k p_k \log_2 p_k` of the class proportions :math:`p_k`. Leaves
    predict the class proportions of their training samples.
"""
        + _TREE_PARAMS_DOC.replace(
            "criterion : str", 'criterion : {"gini", "entropy"}, default="gini"'
        )
        + """
    Attributes
    ----------
    classes_ : numpy.ndarray of shape (n_classes,)
        Class labels.
    tree_ : Tree
        The fitted tree structure.
    feature_importances_ : numpy.ndarray of shape (n_features,)
        Total impurity decrease contributed by each feature, normalized to
        sum to one.
    n_features_in_ : int
        Number of features seen during ``fit``.
"""
    )
    _criteria = ("gini", "entropy")

    def __init__(
        self,
        criterion: str = "gini",
        max_depth: int | None = None,
        min_samples_split: int = 2,
        min_samples_leaf: int = 1,
        max_features: int | float | str | None = None,
        min_impurity_decrease: float = 0.0,
        random_state: SeedLike = None,
    ) -> None:
        super().__init__(
            criterion=criterion,
            max_depth=max_depth,
            min_samples_split=min_samples_split,
            min_samples_leaf=min_samples_leaf,
            max_features=max_features,
            min_impurity_decrease=min_impurity_decrease,
            random_state=random_state,
        )

    def _impurity_fn(self) -> Callable[[np.ndarray, np.ndarray], np.ndarray]:
        return _gini if self.criterion == "gini" else _entropy

    def _node_value(self, idx: np.ndarray) -> np.ndarray:
        counts = np.bincount(self._y[idx], minlength=self.classes_.size)
        return counts / idx.size

    def _node_impurity(self, idx: np.ndarray) -> float:
        counts = np.bincount(self._y[idx], minlength=self.classes_.size)
        return float(self._impurity_fn()(counts[None, :], np.array([idx.size]))[0])

    def _split_impurities(
        self, idx_sorted: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        onehot = self._onehot[idx_sorted]
        left = np.cumsum(onehot, axis=0)[:-1]
        right = onehot.sum(axis=0) - left
        n_left = np.arange(1, idx_sorted.size)
        n_right = idx_sorted.size - n_left
        fn = self._impurity_fn()
        return fn(left, n_left), fn(right, n_right)

    def fit(self, X: ArrayLike, y: ArrayLike) -> DecisionTreeClassifier:
        """Grow the tree on training data.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Training features.
        y : array-like of shape (n_samples,)
            Class labels (any type that ``numpy.unique`` can sort).

        Returns
        -------
        self : DecisionTreeClassifier
            The fitted estimator.

        Raises
        ------
        ValueError
            If a hyperparameter is invalid (unknown ``criterion``,
            ``max_features`` out of range, non-positive sizes), or ``X`` and
            ``y`` are not valid arrays with the same number of samples.
        """
        X, y = check_X_y(X, y, y_numeric=False)
        self._validate_params(X.shape[1])
        self.classes_, self._y = np.unique(y, return_inverse=True)
        self._onehot = np.eye(self.classes_.size)[self._y]
        try:
            self._fit(X)
        finally:
            del self._y, self._onehot
        return self

    def predict_proba(self, X: ArrayLike) -> np.ndarray:
        """Return the class proportions of the leaf reached by each row.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Samples to classify.

        Returns
        -------
        numpy.ndarray of shape (n_samples, n_classes)
            For each row, the fraction of the leaf's training samples in each
            class (columns ordered as ``classes_``); each row sums to one.

        Raises
        ------
        NotFittedError
            If called before ``fit``.
        ValueError
            If ``X`` is not a finite 2-D array or has a different number of
            features than the training data.
        """
        leaves = self.apply(X)  # validates X and the fitted state first
        return self.tree_.value[leaves]

    def predict(self, X: ArrayLike) -> np.ndarray:
        """Return the majority class of the leaf reached by each row.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Samples to classify.

        Returns
        -------
        numpy.ndarray of shape (n_samples,)
            Labels from ``classes_``; ties go to the class that comes first
            in ``classes_``.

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


class DecisionTreeRegressor(RegressorMixin, _BaseDecisionTree):
    __doc__ = (
        r"""Regression tree grown by greedy minimization of squared error.

    Each split maximizes the decrease in the within-node sum of squared errors
    :math:`\sum_{i \in S}(y_i - \bar y_S)^2`, i.e. ``criterion="squared_error"``
    uses node variance as the impurity. Leaves predict the mean target of their
    training samples, which is the constant that minimizes squared error. The
    variances come from running sums of :math:`y` and :math:`y^2`, which lose
    precision for targets with a huge offset (around :math:`10^7` and above);
    subtract a constant from such targets before fitting.
"""
        + _TREE_PARAMS_DOC.replace(
            "criterion : str", 'criterion : {"squared_error"}, default="squared_error"'
        )
        + """
    Attributes
    ----------
    tree_ : Tree
        The fitted tree structure.
    feature_importances_ : numpy.ndarray of shape (n_features,)
        Normalized total variance reduction contributed by each feature.
    n_features_in_ : int
        Number of features seen during ``fit``.
"""
    )
    _criteria = ("squared_error",)

    def __init__(
        self,
        criterion: str = "squared_error",
        max_depth: int | None = None,
        min_samples_split: int = 2,
        min_samples_leaf: int = 1,
        max_features: int | float | str | None = None,
        min_impurity_decrease: float = 0.0,
        random_state: SeedLike = None,
    ) -> None:
        super().__init__(
            criterion=criterion,
            max_depth=max_depth,
            min_samples_split=min_samples_split,
            min_samples_leaf=min_samples_leaf,
            max_features=max_features,
            min_impurity_decrease=min_impurity_decrease,
            random_state=random_state,
        )

    def _node_value(self, idx: np.ndarray) -> float:
        return float(self._y[idx].mean())

    def _node_impurity(self, idx: np.ndarray) -> float:
        return float(self._y[idx].var())

    def _split_impurities(
        self, idx_sorted: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        y = self._y[idx_sorted]
        n = y.size
        n_left = np.arange(1, n)
        n_right = n - n_left
        s_left = np.cumsum(y)[:-1]
        q_left = np.cumsum(y**2)[:-1]
        s_right = y.sum() - s_left
        q_right = (y**2).sum() - q_left
        var_left = np.maximum(q_left / n_left - (s_left / n_left) ** 2, 0.0)
        var_right = np.maximum(q_right / n_right - (s_right / n_right) ** 2, 0.0)
        return var_left, var_right

    def fit(self, X: ArrayLike, y: ArrayLike) -> DecisionTreeRegressor:
        """Grow the tree on training data.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Training features.
        y : array-like of shape (n_samples,)
            Real-valued targets.

        Returns
        -------
        self : DecisionTreeRegressor
            The fitted estimator.

        Raises
        ------
        ValueError
            If a hyperparameter is invalid (unknown ``criterion``,
            ``max_features`` out of range, non-positive sizes), or ``X`` and
            ``y`` are not valid arrays with the same number of samples.
        """
        X, y = check_X_y(X, y)
        self._validate_params(X.shape[1])
        self._y = y
        try:
            self._fit(X)
        finally:
            del self._y
        return self

    def predict(self, X: ArrayLike) -> np.ndarray:
        """Return the mean target of the leaf reached by each row.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Samples to predict.

        Returns
        -------
        numpy.ndarray of shape (n_samples,)
            Mean training target of the leaf each row falls into (float64).

        Raises
        ------
        NotFittedError
            If called before ``fit``.
        ValueError
            If ``X`` is not a finite 2-D array or has a different number of
            features than the training data.
        """
        leaves = self.apply(X)  # validates X and the fitted state first
        return self.tree_.value[leaves]
