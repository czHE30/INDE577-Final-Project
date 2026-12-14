"""Tests for cross-validation and bootstrap confidence intervals."""

from __future__ import annotations

import numpy as np
import pytest

from ml577.linear_models import LinearRegression
from ml577.model_selection import bootstrap_ci, cross_val_score
from ml577.preprocessing import kfold_indices


def test_cross_val_score_perfect_linear_data():
    X = np.arange(40.0).reshape(-1, 2)
    y = X @ np.array([1.0, 2.0]) + 3.0
    scores = cross_val_score(LinearRegression, X, y, n_splits=4, random_state=0)
    assert scores.shape == (4,)
    np.testing.assert_allclose(scores, 1.0)


def test_cross_val_score_custom_metric_and_reproducibility():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(60, 3))
    y = X[:, 0] + rng.normal(scale=0.5, size=60)

    def mse(a, b):
        return float(np.mean((a - b) ** 2))

    a = cross_val_score(LinearRegression, X, y, mse, random_state=1)
    b = cross_val_score(LinearRegression, X, y, mse, random_state=1)
    np.testing.assert_array_equal(a, b)
    assert np.all(a > 0)


def test_bootstrap_ci_contains_estimate_and_is_reproducible():
    rng = np.random.default_rng(1)
    y = rng.integers(0, 2, size=200)
    pred = np.where(rng.random(200) < 0.8, y, 1 - y)

    def acc(a, b):
        return float(np.mean(a == b))

    est, lo, hi = bootstrap_ci(y, pred, acc, n_resamples=500, random_state=0)
    assert lo <= est <= hi
    assert 0.7 < est < 0.9
    assert bootstrap_ci(y, pred, acc, n_resamples=500, random_state=0) == (est, lo, hi)


def test_bootstrap_ci_rejects_bad_input():
    with pytest.raises(ValueError, match="same length"):
        bootstrap_ci([1, 2], [1], lambda a, b: 0.0)
    with pytest.raises(ValueError, match="level"):
        bootstrap_ci([1, 2], [1, 2], lambda a, b: 0.0, level=1.5)


@pytest.mark.parametrize(
    "n_samples, n_splits, error",
    [
        (10, 2.5, TypeError),
        (10, True, TypeError),
        (10, "3", TypeError),
        (10, 1, ValueError),
        (10, 11, ValueError),
        (10.0, 2, TypeError),
    ],
)
def test_kfold_indices_rejects_bad_n_splits_immediately(n_samples, n_splits, error):
    # The error is raised by the call itself, before any fold is requested.
    with pytest.raises(error, match="n_s"):
        kfold_indices(n_samples, n_splits)


def test_bootstrap_ci_reports_when_every_resample_fails():
    def always_fails(a, b):
        raise ValueError("undefined on this resample")

    with pytest.raises(ValueError, match="all 50 bootstrap resamples"):
        bootstrap_ci([0, 1, 1], [0, 1, 0], always_fails, n_resamples=50, random_state=0)


def test_bootstrap_ci_skips_resamples_where_the_metric_returns_nan():
    # Mimics a metric that returns NaN (with no exception) when a resample
    # has a single class, as roc_auc_score does in recent scikit-learn.
    def nan_on_one_class(a, b):
        if np.unique(a).size < 2:
            return float("nan")
        return float(np.mean(a == b))

    y = np.array([0, 1] * 3)
    pred = np.array([0, 1, 1, 1, 0, 0])
    est, lo, hi = bootstrap_ci(
        y, pred, nan_on_one_class, n_resamples=500, random_state=0
    )
    assert np.isfinite([lo, hi]).all()
    assert lo <= est <= hi

    with pytest.raises(ValueError, match="all 20 bootstrap resamples"):
        bootstrap_ci(
            [1, 1, 1], [1, 0, 1], nan_on_one_class, n_resamples=20, random_state=0
        )


@pytest.mark.parametrize("level, error", [("a", TypeError), (0.0, ValueError)])
def test_bootstrap_ci_rejects_bad_level(level, error):
    with pytest.raises(error, match="level"):
        bootstrap_ci([1, 2], [1, 2], lambda a, b: 0.0, level=level)


def test_cross_val_score_standardize_must_be_bool():
    X = np.arange(20.0).reshape(-1, 2)
    with pytest.raises(TypeError, match="standardize"):
        cross_val_score(LinearRegression, X, X[:, 0], n_splits=2, standardize="yes")
