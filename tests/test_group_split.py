"""Tests for grouped train/test splitting and grouped K-fold indices."""

from __future__ import annotations

import numpy as np
import pytest

from ml577.model_selection import group_kfold_indices, group_train_test_split


def _toy(n_groups: int = 12, seed: int = 0):
    """Groups of unequal size (1..6 rows) with string labels."""
    rng = np.random.default_rng(seed)
    sizes = rng.integers(1, 7, size=n_groups)
    groups = np.repeat([f"dev{i}" for i in range(n_groups)], sizes)
    X = rng.normal(size=(groups.size, 3))
    y = rng.integers(0, 2, size=groups.size)
    return X, y, groups


# ---------------------------------------------------------------- train/test


def test_no_group_on_both_sides_and_all_rows_used():
    X, y, groups = _toy()
    X_tr, X_te, y_tr, y_te, g_tr, g_te = group_train_test_split(
        X, y, groups, groups=groups, test_size=0.3, random_state=1
    )
    assert set(g_tr).isdisjoint(set(g_te))
    assert len(X_tr) + len(X_te) == len(X)
    assert len(X_tr) == len(y_tr) == len(g_tr)
    assert len(X_te) == len(y_te) == len(g_te)
    assert len(X_te) > 0 and len(X_tr) > 0
    # Rows are kept intact (features travel with their own label and group).
    full = {tuple(r): (t, g) for r, t, g in zip(X, y, groups, strict=True)}
    for r, t, g in zip(X_te, y_te, g_te, strict=True):
        assert full[tuple(r)] == (t, g)


def test_test_share_is_close_to_target_with_equal_groups():
    groups = np.repeat(np.arange(20), 5)  # 20 groups of 5 rows
    X = np.arange(100.0).reshape(-1, 1)
    for seed in range(5):
        _, X_te = group_train_test_split(
            X, groups=groups, test_size=0.25, random_state=seed
        )
        assert len(X_te) == 25


def test_test_share_is_closest_achievable():
    X, _, groups = _toy(n_groups=15, seed=3)
    for seed in range(10):
        _, X_te = group_train_test_split(
            X, groups=groups, test_size=0.3, random_state=seed
        )
        # Never further from the target than the largest single group.
        largest = max(np.unique(groups, return_counts=True)[1])
        assert abs(len(X_te) - 0.3 * len(X)) <= largest


def test_deterministic_with_seed_and_varies_across_seeds():
    X, y, groups = _toy()
    a = group_train_test_split(X, y, groups=groups, random_state=7)
    b = group_train_test_split(X, y, groups=groups, random_state=7)
    for u, v in zip(a, b, strict=True):
        np.testing.assert_array_equal(u, v)
    tests = {
        tuple(group_train_test_split(groups, groups=groups, random_state=s)[1])
        for s in range(10)
    }
    assert len(tests) > 1


def test_two_groups_and_generator_seed():
    groups = np.array([0, 0, 0, 1])
    rng = np.random.default_rng(0)
    g_tr, g_te = group_train_test_split(groups, groups=groups, random_state=rng)
    assert set(g_tr).isdisjoint(set(g_te))
    assert len(set(g_tr)) == 1 and len(set(g_te)) == 1


@pytest.mark.parametrize("test_size", [0.0, 1.0, -0.2, 1.5])
def test_invalid_test_size_value(test_size):
    X, _, groups = _toy()
    with pytest.raises(ValueError, match="test_size"):
        group_train_test_split(X, groups=groups, test_size=test_size)


@pytest.mark.parametrize("test_size", ["0.2", None, True])
def test_invalid_test_size_type(test_size):
    X, _, groups = _toy()
    with pytest.raises(TypeError, match="test_size"):
        group_train_test_split(X, groups=groups, test_size=test_size)


def test_invalid_arrays_and_groups():
    X, y, groups = _toy()
    with pytest.raises(ValueError, match="At least one array"):
        group_train_test_split(groups=groups)
    with pytest.raises(ValueError, match="same number of samples"):
        group_train_test_split(X, y[:-1], groups=groups)
    with pytest.raises(ValueError, match="entries"):
        group_train_test_split(X, groups=groups[:-1])
    with pytest.raises(ValueError, match="1-dimensional"):
        group_train_test_split(X, groups=groups.reshape(-1, 1))
    with pytest.raises(ValueError, match="two distinct groups"):
        group_train_test_split(X, groups=np.zeros(len(X)))
    with pytest.raises(ValueError, match="NaN"):
        group_train_test_split(X[:3], groups=np.array([0.0, 1.0, np.nan]))
    with pytest.raises(ValueError, match="missing"):
        group_train_test_split(X[:3], groups=np.array(["a", None, "b"], dtype=object))
    with pytest.raises(TypeError, match="single type"):
        group_train_test_split(X[:3], groups=np.array(["a", 1, 2.5], dtype=object))
    with pytest.raises(TypeError, match="random_state"):
        group_train_test_split(X, groups=groups, random_state="seed")


# -------------------------------------------------------------------- k-fold


def test_kfold_each_group_validated_exactly_once():
    _, _, groups = _toy(n_groups=17, seed=2)
    seen = np.zeros(len(groups), dtype=int)
    folds = list(group_kfold_indices(groups, n_splits=4, random_state=0))
    assert len(folds) == 4
    for train_idx, val_idx in folds:
        assert len(val_idx) > 0
        assert set(groups[train_idx]).isdisjoint(set(groups[val_idx]))
        assert np.intersect1d(train_idx, val_idx).size == 0
        assert len(train_idx) + len(val_idx) == len(groups)
        seen[val_idx] += 1
    np.testing.assert_array_equal(seen, 1)


def test_kfold_balances_rows_with_equal_groups():
    groups = np.repeat(np.arange(10), 3)
    sizes = [len(v) for _, v in group_kfold_indices(groups, 5, random_state=1)]
    assert sizes == [6, 6, 6, 6, 6]


def test_kfold_deterministic_with_seed():
    _, _, groups = _toy()
    a = list(group_kfold_indices(groups, 3, random_state=5))
    b = list(group_kfold_indices(groups, 3, random_state=5))
    for (ta, va), (tb, vb) in zip(a, b, strict=True):
        np.testing.assert_array_equal(ta, tb)
        np.testing.assert_array_equal(va, vb)


def test_kfold_invalid_input():
    _, _, groups = _toy(n_groups=4)
    with pytest.raises(ValueError, match="larger than the number of groups"):
        list(group_kfold_indices(groups, n_splits=5))
    with pytest.raises(ValueError, match="n_splits"):
        list(group_kfold_indices(groups, n_splits=1))
    with pytest.raises(TypeError, match="n_splits"):
        list(group_kfold_indices(groups, n_splits=2.0))
    with pytest.raises(ValueError, match="two distinct groups"):
        list(group_kfold_indices(["a", "a", "a"], n_splits=2))
    with pytest.raises(ValueError, match="1-dimensional"):
        list(group_kfold_indices(np.zeros((3, 2)), n_splits=2))


def test_kfold_checks_arguments_when_called():
    # Like kfold_indices, the error comes at the call, not at the first fold.
    with pytest.raises(ValueError, match="larger than the number of groups"):
        group_kfold_indices([0, 0, 1, 1], n_splits=5)
