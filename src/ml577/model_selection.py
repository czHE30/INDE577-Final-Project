"""Leakage-safe cross-validation, grouped splitting and bootstrap uncertainty."""

from __future__ import annotations

from collections.abc import Callable, Iterator

import numpy as np

from ._validation import (
    ArrayLike,
    SeedLike,
    check_bool,
    check_positive_int,
    check_random_state,
    check_real,
)
from .preprocessing import StandardScaler, kfold_indices

__all__ = [
    "cross_val_score",
    "bootstrap_ci",
    "group_train_test_split",
    "group_kfold_indices",
]


def cross_val_score(
    make_estimator: Callable[[], object],
    X: ArrayLike,
    y: ArrayLike,
    score: Callable[[np.ndarray, np.ndarray], float] | None = None,
    *,
    n_splits: int = 5,
    standardize: bool = True,
    random_state: SeedLike = None,
) -> np.ndarray:
    """K-fold cross-validated scores, refitting preprocessing inside each fold.

    In every fold the scaler is fitted on that fold's training rows only, so
    the validation rows never influence preprocessing (no leakage).

    Parameters
    ----------
    make_estimator : callable
        Zero-argument function returning a fresh, unfitted estimator.
    X : array-like of shape (n_samples, n_features)
        Features (converted to float).
    y : array-like of shape (n_samples,)
        Targets or class labels.
    score : callable, optional
        Metric ``score(y_true, y_pred) -> float`` computed on each validation
        fold; defaults to the estimator's own ``score`` method (R^2 for
        regressors, accuracy for classifiers).
    n_splits : int, default=5
        Number of folds.
    standardize : bool, default=True
        Whether to standardize features inside each fold.
    random_state : None, int or numpy.random.Generator, default=None
        Seed for the fold assignment.

    Returns
    -------
    numpy.ndarray of shape (n_splits,)
        One score per fold (float64), in fold order.

    Raises
    ------
    TypeError
        If ``n_splits`` is not an integer.
    ValueError
        If ``n_splits`` is smaller than 2 or larger than ``n_samples``.
    """
    X = np.asarray(X, dtype=float)
    y = np.asarray(y)
    check_positive_int(n_splits, "n_splits", minimum=2)
    standardize = check_bool(standardize, "standardize")
    scores = []
    for train_idx, val_idx in kfold_indices(len(X), n_splits, random_state):
        X_tr, X_val = X[train_idx], X[val_idx]
        if standardize:
            scaler = StandardScaler().fit(X_tr)
            X_tr, X_val = scaler.transform(X_tr), scaler.transform(X_val)
        model = make_estimator().fit(X_tr, y[train_idx])
        if score is None:
            scores.append(model.score(X_val, y[val_idx]))
        else:
            scores.append(score(y[val_idx], model.predict(X_val)))
    return np.asarray(scores, dtype=float)


def bootstrap_ci(
    y_true: ArrayLike,
    y_pred: ArrayLike,
    metric: Callable[[np.ndarray, np.ndarray], float],
    *,
    n_resamples: int = 2000,
    level: float = 0.95,
    random_state: SeedLike = None,
) -> tuple[float, float, float]:
    """Percentile bootstrap confidence interval for a test-set metric.

    Test rows are resampled with replacement and the metric is recomputed on
    each resample; the interval reflects sampling variability of the test set
    (not of model training).

    Parameters
    ----------
    y_true, y_pred : array-like of shape (n_samples,)
        Targets and predictions (or scores) on the test set.
    metric : callable
        ``metric(y_true, y_pred) -> float``.
    n_resamples : int, default=2000
        Number of bootstrap resamples.
    level : float, default=0.95
        Confidence level in (0, 1).
    random_state : None, int or numpy.random.Generator, default=None
        Seed for the resampling.

    Returns
    -------
    estimate, lower, upper : float
        The metric on the full test set and the interval bounds.

    Raises
    ------
    ValueError
        If ``y_true`` and ``y_pred`` have different lengths, ``level`` is not
        in (0, 1), or ``n_resamples`` is smaller than 1.

    Notes
    -----
    The bounds are the ``(1 - level) / 2`` and ``(1 + level) / 2`` quantiles
    of the resampled metric values. Resamples on which ``metric`` raises
    ``ValueError`` or returns a non-finite value (for example AUC on a
    resample with a single class, which recent scikit-learn versions report
    as NaN with a warning) are skipped.
    """
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    if y_true.shape[0] != y_pred.shape[0]:
        raise ValueError("y_true and y_pred must have the same length.")
    check_real(level, "level", low=0, high=1, low_inclusive=False, high_inclusive=False)
    n_resamples = check_positive_int(n_resamples, "n_resamples")
    rng = check_random_state(random_state)
    n = y_true.shape[0]
    stats = []
    for _ in range(n_resamples):
        idx = rng.integers(0, n, size=n)
        try:
            value = float(metric(y_true[idx], y_pred[idx]))
        except ValueError:  # e.g. AUC on a resample with a single class
            continue
        if np.isfinite(value):  # some metrics return NaN instead of raising
            stats.append(value)
    if not stats:
        raise ValueError(
            f"metric failed on all {n_resamples} bootstrap resamples (it raised "
            "ValueError or returned NaN/inf), "
            "so no interval can be computed (for example, AUC when the test set "
            "has a single class)."
        )
    alpha = (1.0 - level) / 2.0
    lower, upper = np.quantile(stats, [alpha, 1.0 - alpha])
    return float(metric(y_true, y_pred)), float(lower), float(upper)


def _check_groups(groups: ArrayLike, n_samples: int | None = None) -> np.ndarray:
    """Validate a 1-D vector of group labels and return its integer codes.

    Parameters
    ----------
    groups : array-like of shape (n_samples,)
        Group label of every sample (strings or numbers).
    n_samples : int, optional
        Expected length; checked when given.

    Returns
    -------
    numpy.ndarray of shape (n_samples,)
        Integer codes ``0..n_groups-1`` (in sorted order of the labels).

    Raises
    ------
    TypeError
        If the labels cannot be compared with each other (mixed types).
    ValueError
        If ``groups`` is not one-dimensional, has the wrong length, contains
        missing values, or has fewer than two distinct groups.
    """
    g = np.asarray(groups)
    if g.ndim != 1:
        raise ValueError(f"groups must be 1-dimensional; got shape {g.shape}.")
    if n_samples is not None and g.shape[0] != n_samples:
        raise ValueError(
            f"groups has {g.shape[0]} entries but the arrays have {n_samples} samples."
        )
    if g.dtype.kind == "f" and not np.all(np.isfinite(g)):
        raise ValueError("groups contains NaN or infinite values.")
    if g.dtype == object and any(v is None for v in g):
        raise ValueError("groups contains missing values (None).")
    try:
        _, codes = np.unique(g, return_inverse=True)
    except TypeError as exc:
        raise TypeError("groups must contain labels of a single type.") from exc
    if codes.size == 0 or codes.max() < 1:
        raise ValueError("groups must contain at least two distinct groups.")
    return codes.ravel()


def group_train_test_split(
    *arrays: ArrayLike,
    groups: ArrayLike,
    test_size: float = 0.25,
    random_state: SeedLike = None,
) -> list[np.ndarray]:
    """Split arrays into training and test subsets so that no group is split.

    Every group (for example all models released by one developer) goes
    entirely to the training side or entirely to the test side. Groups are
    shuffled, and the test side takes the shortest prefix of the shuffled
    groups whose row count is closest to ``test_size * n_samples``. Because
    whole groups move together, the test share in rows is only approximately
    ``test_size``; large groups make it coarser.

    Parameters
    ----------
    *arrays : array-like
        Arrays with the same first dimension (for example ``X`` and ``y``).
    groups : array-like of shape (n_samples,)
        Group label of every sample (keyword-only). At least two distinct
        groups are required.
    test_size : float, default=0.25
        Target fraction of samples (rows, not groups) in the test split, in
        (0, 1).
    random_state : None, int or numpy.random.Generator, default=None
        Seed that makes the split reproducible.

    Returns
    -------
    list of numpy.ndarray
        ``[a_train, a_test, b_train, b_test, ...]`` in the order given.

    Raises
    ------
    ValueError
        If no arrays are given, lengths differ, ``test_size`` is not in
        (0, 1), or ``groups`` is not 1-D, has the wrong length, contains
        missing values or has fewer than two distinct groups.
    TypeError
        If ``test_size`` is not a real number or ``groups`` mixes label types.

    See Also
    --------
    ml577.preprocessing.train_test_split : Row-level random split.
    group_kfold_indices : Grouped K-fold cross-validation.

    Examples
    --------
    >>> import numpy as np
    >>> X = np.arange(12.0).reshape(6, 2)
    >>> g = np.array(["a", "a", "b", "b", "c", "c"])
    >>> X_tr, X_te, g_tr, g_te = group_train_test_split(
    ...     X, g, groups=g, test_size=0.3, random_state=0
    ... )
    >>> set(g_tr.tolist()) & set(g_te.tolist())
    set()
    """
    if not arrays:
        raise ValueError("At least one array is required.")
    arrays_np = [np.asarray(a) for a in arrays]
    n = arrays_np[0].shape[0]
    if any(a.shape[0] != n for a in arrays_np):
        raise ValueError("All arrays must have the same number of samples.")
    if isinstance(test_size, bool) or not isinstance(
        test_size, (int, float, np.number)
    ):
        raise TypeError(f"test_size must be a real number; got {test_size!r}.")
    if not 0.0 < float(test_size) < 1.0:
        raise ValueError(f"test_size must be in (0, 1); got {test_size}.")
    codes = _check_groups(groups, n)
    rng = check_random_state(random_state)

    order = rng.permutation(codes.max() + 1)  # shuffled group codes
    sizes = np.bincount(codes)[order]
    cum = np.cumsum(sizes)
    # Number of test groups k in 1..n_groups-1 whose row count is closest to
    # the target, so that both sides keep at least one group.
    target = float(test_size) * n
    k = int(np.argmin(np.abs(cum[:-1] - target))) + 1
    test_mask = np.isin(codes, order[:k])
    test_idx = np.flatnonzero(test_mask)
    train_idx = np.flatnonzero(~test_mask)
    out = []
    for a in arrays_np:
        out.extend([a[train_idx], a[test_idx]])
    return out


def group_kfold_indices(
    groups: ArrayLike, n_splits: int = 5, random_state: SeedLike = None
) -> Iterator[tuple[np.ndarray, np.ndarray]]:
    """Return ``(train_idx, val_idx)`` pairs for grouped K-fold cross-validation.

    Each group appears in exactly one validation fold and never on both sides
    of a split. Groups are shuffled and then assigned, one at a time, to the
    fold that currently has the fewest rows, which keeps fold sizes (in rows)
    roughly balanced even when groups have very different sizes.

    Parameters
    ----------
    groups : array-like of shape (n_samples,)
        Group label of every sample (strings or numbers).
    n_splits : int, default=5
        Number of folds (>= 2 and <= the number of distinct groups).
    random_state : None, int or numpy.random.Generator, default=None
        Seed for the shuffle of the groups.

    Returns
    -------
    iterator of (numpy.ndarray, numpy.ndarray)
        One ``(train_idx, val_idx)`` pair of integer index arrays into the
        samples per fold.

    Raises
    ------
    ValueError
        If ``groups`` is not one-dimensional, contains missing values, has
        fewer than two distinct groups, or ``n_splits`` exceeds the number of
        groups. The arguments are checked when the function is called, before
        the first fold is drawn (as in ``kfold_indices``).
    TypeError
        If ``n_splits`` is not an integer or ``groups`` mixes label types.
    """
    codes = _check_groups(groups)
    n_splits = check_positive_int(n_splits, "n_splits", minimum=2)
    n_groups = int(codes.max()) + 1
    if n_splits > n_groups:
        raise ValueError(
            f"n_splits={n_splits} is larger than the number of groups ({n_groups})."
        )
    rng = check_random_state(random_state)
    sizes = np.bincount(codes)
    fold_of_group = np.empty(n_groups, dtype=int)
    fold_rows = np.zeros(n_splits, dtype=int)
    for g in rng.permutation(n_groups):
        f = int(np.argmin(fold_rows))  # ties go to the lowest fold index
        fold_of_group[g] = f
        fold_rows[f] += sizes[g]
    fold_of_row = fold_of_group[codes]
    return iter(
        [
            (np.flatnonzero(fold_of_row != f), np.flatnonzero(fold_of_row == f))
            for f in range(n_splits)
        ]
    )
