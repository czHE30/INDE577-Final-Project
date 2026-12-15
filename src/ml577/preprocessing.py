"""Preprocessing utilities: standardization and leakage-safe data splitting."""

from __future__ import annotations

from collections.abc import Iterator

import numpy as np

from ._validation import (
    ArrayLike,
    SeedLike,
    check_array,
    check_is_fitted,
    check_n_features,
    check_positive_int,
    check_random_state,
    check_real,
)
from .base import BaseEstimator

__all__ = ["StandardScaler", "train_test_split", "kfold_indices"]


def kfold_indices(
    n_samples: int, n_splits: int = 5, random_state: SeedLike = None
) -> Iterator[tuple[np.ndarray, np.ndarray]]:
    """Return ``(train_idx, val_idx)`` pairs for shuffled K-fold cross-validation.

    Every sample appears in exactly one validation fold. Use this on the
    training split only, so that model selection never sees the test split.

    Parameters
    ----------
    n_samples : int
        Number of samples to split.
    n_splits : int, default=5
        Number of folds (>= 2 and <= ``n_samples``).
    random_state : None, int or numpy.random.Generator, default=None
        Seed for the shuffle.

    Returns
    -------
    iterator of (numpy.ndarray, numpy.ndarray)
        One ``(train_idx, val_idx)`` pair of integer index arrays per fold;
        ``val_idx`` has about ``n_samples / n_splits`` entries and
        ``train_idx`` holds the rest.

    Raises
    ------
    TypeError
        If ``n_samples`` or ``n_splits`` is not an integer.
    ValueError
        If ``n_splits`` is smaller than 2 or larger than ``n_samples``. The
        arguments are checked when the function is called, before the first
        fold is drawn.
    """
    # Validate eagerly (a generator body would only run on the first next()).
    n_samples = check_positive_int(n_samples, "n_samples")
    n_splits = check_positive_int(n_splits, "n_splits", minimum=2)
    if n_splits > n_samples:
        raise ValueError(
            f"n_splits must be between 2 and n_samples={n_samples}; got {n_splits}."
        )
    return _kfold_folds(n_samples, n_splits, random_state)


def _kfold_folds(
    n_samples: int, n_splits: int, random_state: SeedLike
) -> Iterator[tuple[np.ndarray, np.ndarray]]:
    perm = check_random_state(random_state).permutation(n_samples)
    folds = np.array_split(perm, n_splits)
    for i, val_idx in enumerate(folds):
        train_idx = np.concatenate([f for j, f in enumerate(folds) if j != i])
        yield train_idx, val_idx


class StandardScaler(BaseEstimator):
    """Standardize features to zero mean and unit variance.

    ``z = (x - mean) / std`` where ``mean`` and ``std`` are learned **only**
    from the data passed to :meth:`fit` (normally the training split), so the
    test split never influences preprocessing.

    Attributes
    ----------
    mean_ : numpy.ndarray of shape (n_features,)
        Per-feature training mean.
    scale_ : numpy.ndarray of shape (n_features,)
        Per-feature training standard deviation (constant features get 1).
    n_features_in_ : int
        Number of features seen during ``fit``.
    """

    def fit(self, X: ArrayLike, y: ArrayLike | None = None) -> StandardScaler:
        """Learn the per-feature mean and standard deviation of ``X``.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Training data.
        y : ignored
            Present for API consistency.

        Returns
        -------
        self : StandardScaler
            The fitted scaler.

        Raises
        ------
        ValueError
            If ``X`` is not a finite non-empty 2-D array.

        Notes
        -----
        ``scale_`` is the population standard deviation (``ddof=0``, as in
        ``numpy.std``); features with zero standard deviation get a scale of
        1 so that they are only centered.
        """
        X = check_array(X)
        self.mean_ = X.mean(axis=0)
        scale = X.std(axis=0)
        scale[scale == 0.0] = 1.0
        self.scale_ = scale
        self.n_features_in_ = X.shape[1]
        return self

    def transform(self, X: ArrayLike) -> np.ndarray:
        """Standardize ``X`` with the statistics learned in ``fit``.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Data to transform.

        Returns
        -------
        numpy.ndarray of shape (n_samples, n_features)
            ``(X - mean_) / scale_`` (float64).

        Raises
        ------
        NotFittedError
            If called before ``fit``.
        ValueError
            If ``X`` is not a finite 2-D array or has a different number of
            features than the training data.
        """
        check_is_fitted(self, "mean_")
        X = check_array(X)
        check_n_features(self, X)
        return (X - self.mean_) / self.scale_

    def fit_transform(self, X: ArrayLike, y: ArrayLike | None = None) -> np.ndarray:
        """Fit to ``X`` and return the standardized ``X``.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Training data.
        y : ignored
            Present for API consistency.

        Returns
        -------
        numpy.ndarray of shape (n_samples, n_features)
            The same as ``fit(X).transform(X)``.

        Raises
        ------
        ValueError
            If ``X`` is not a finite non-empty 2-D array.
        """
        return self.fit(X).transform(X)

    def inverse_transform(self, Z: ArrayLike) -> np.ndarray:
        """Map standardized data back to the original units.

        Parameters
        ----------
        Z : array-like of shape (n_samples, n_features)
            Standardized data, for example the output of :meth:`transform`.

        Returns
        -------
        numpy.ndarray of shape (n_samples, n_features)
            ``Z * scale_ + mean_`` (float64).

        Raises
        ------
        NotFittedError
            If called before ``fit``.
        ValueError
            If ``Z`` is not a finite 2-D array, or its number of columns does
            not broadcast against ``mean_`` (NumPy's broadcasting error).
        """
        check_is_fitted(self, "mean_")
        Z = check_array(Z, name="Z")
        return Z * self.scale_ + self.mean_


def train_test_split(
    *arrays: ArrayLike,
    test_size: float = 0.25,
    random_state: SeedLike = None,
    stratify: ArrayLike | None = None,
) -> list[np.ndarray]:
    """Randomly split arrays into training and test subsets.

    Parameters
    ----------
    *arrays : array-like
        Arrays with the same first dimension (for example ``X`` and ``y``).
    test_size : float, default=0.25
        Fraction of samples placed in the test split, in (0, 1).
    random_state : None, int or numpy.random.Generator, default=None
        Seed that makes the split reproducible.
    stratify : array-like of shape (n_samples,), default=None
        If given, class proportions of this label vector are preserved in both
        splits.

    Returns
    -------
    list of numpy.ndarray
        ``[a_train, a_test, b_train, b_test, ...]`` in the order given.

    Raises
    ------
    ValueError
        If no arrays are given, lengths differ, ``test_size`` is not in
        (0, 1), ``stratify`` has a different length, or the split leaves no
        training or no test samples.

    Notes
    -----
    Without ``stratify`` the test split has ``max(1, round(test_size * n))``
    rows. With ``stratify`` each class contributes ``round(test_size * n_c)``
    of its ``n_c`` rows to the test split (Python rounds halves to the even
    integer, so 0.5 rounds to 0), and both splits are shuffled.
    """
    if not arrays:
        raise ValueError("At least one array is required.")
    arrays = [np.asarray(a) for a in arrays]
    n = arrays[0].shape[0]
    if any(a.shape[0] != n for a in arrays):
        raise ValueError("All arrays must have the same number of samples.")
    check_real(
        test_size, "test_size", low=0, high=1, low_inclusive=False, high_inclusive=False
    )
    rng = check_random_state(random_state)

    if stratify is None:
        perm = rng.permutation(n)
        n_test = max(1, int(round(test_size * n)))
        test_idx, train_idx = perm[:n_test], perm[n_test:]
    else:
        labels = np.asarray(stratify)
        if labels.shape[0] != n:
            raise ValueError("stratify must have the same length as the arrays.")
        test_parts, train_parts = [], []
        for cls in np.unique(labels):
            idx = rng.permutation(np.flatnonzero(labels == cls))
            n_test = int(round(test_size * idx.size))
            test_parts.append(idx[:n_test])
            train_parts.append(idx[n_test:])
        test_idx = rng.permutation(np.concatenate(test_parts))
        train_idx = rng.permutation(np.concatenate(train_parts))

    if train_idx.size == 0:
        raise ValueError("test_size leaves no samples for training.")
    if test_idx.size == 0:
        raise ValueError(
            "test_size leaves no samples for testing; increase test_size "
            "(with stratify, every class rounds to zero test rows)."
        )
    out = []
    for a in arrays:
        out.extend([a[train_idx], a[test_idx]])
    return out
