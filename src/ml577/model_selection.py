"""Leakage-safe cross-validation and bootstrap uncertainty for test metrics."""

from __future__ import annotations

from collections.abc import Callable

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

__all__ = ["cross_val_score", "bootstrap_ci"]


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
    ``ValueError`` (for example AUC on a resample with a single class) are
    skipped.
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
            stats.append(metric(y_true[idx], y_pred[idx]))
        except ValueError:  # e.g. AUC on a resample with a single class
            continue
    if not stats:
        raise ValueError(
            f"metric raised ValueError on all {n_resamples} bootstrap resamples, "
            "so no interval can be computed (for example, AUC when the test set "
            "has a single class)."
        )
    alpha = (1.0 - level) / 2.0
    lower, upper = np.quantile(stats, [alpha, 1.0 - alpha])
    return float(metric(y_true, y_pred)), float(lower), float(upper)
