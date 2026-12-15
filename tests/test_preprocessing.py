"""Tests for standardization, splitting, and validation helpers."""

from __future__ import annotations

import numpy as np
import pytest

from ml577 import NotFittedError
from ml577._validation import (
    check_bool,
    check_positive_int,
    check_random_state,
    check_real,
)
from ml577.preprocessing import StandardScaler, train_test_split


def test_scaler_hand_example_and_inverse():
    X = np.array([[1.0, 10.0], [3.0, 10.0]])
    scaler = StandardScaler().fit(X)
    np.testing.assert_allclose(scaler.mean_, [2.0, 10.0])
    np.testing.assert_allclose(scaler.scale_, [1.0, 1.0])  # constant column -> 1
    Z = scaler.transform(X)
    np.testing.assert_allclose(Z, [[-1.0, 0.0], [1.0, 0.0]])
    np.testing.assert_allclose(scaler.inverse_transform(Z), X)


def test_scaler_uses_only_training_statistics():
    train = np.array([[0.0], [2.0]])
    test = np.array([[100.0]])
    scaler = StandardScaler().fit(train)
    assert scaler.transform(test)[0, 0] == pytest.approx(99.0)


def test_scaler_requires_fit():
    with pytest.raises(NotFittedError):
        StandardScaler().transform([[1.0]])


def test_split_sizes_disjointness_and_reproducibility():
    X = np.arange(100).reshape(-1, 1)
    y = np.arange(100)
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=0)
    assert len(X_te) == 20 and len(X_tr) == 80
    assert set(y_tr).isdisjoint(y_te)
    np.testing.assert_array_equal(X_tr[:, 0], y_tr)
    again = train_test_split(X, y, test_size=0.2, random_state=0)
    np.testing.assert_array_equal(again[1], X_te)


def test_stratified_split_preserves_class_proportions():
    y = np.array([0] * 80 + [1] * 20)
    _, _, y_tr, y_te = train_test_split(
        np.zeros((100, 1)), y, test_size=0.25, random_state=1, stratify=y
    )
    assert y_te.mean() == pytest.approx(0.2)
    assert y_tr.mean() == pytest.approx(0.2)


@pytest.mark.parametrize("test_size", [0.0, 1.0, -0.1])
def test_split_rejects_bad_test_size(test_size):
    with pytest.raises(ValueError, match="test_size"):
        train_test_split(np.zeros((10, 1)), test_size=test_size)


@pytest.mark.parametrize("test_size", ["0.2", None, True])
def test_split_rejects_non_numeric_test_size(test_size):
    with pytest.raises(TypeError, match="test_size"):
        train_test_split(np.zeros((10, 1)), test_size=test_size)


def test_split_rejects_length_mismatch():
    with pytest.raises(ValueError, match="same number"):
        train_test_split(np.zeros((10, 1)), np.zeros(9))


def test_random_state_helper():
    assert check_random_state(3).integers(1000) == check_random_state(3).integers(1000)
    g = np.random.default_rng(0)
    assert check_random_state(g) is g
    with pytest.raises(TypeError):
        check_random_state("seed")


def test_positive_int_helper_rejects_bool_and_float():
    with pytest.raises(TypeError):
        check_positive_int(True, "k")
    with pytest.raises(TypeError):
        check_positive_int(2.0, "k")


def test_kfold_partitions_every_sample_once():
    from ml577.preprocessing import kfold_indices

    seen = []
    for train_idx, val_idx in kfold_indices(23, n_splits=5, random_state=0):
        assert set(train_idx).isdisjoint(val_idx)
        assert len(train_idx) + len(val_idx) == 23
        seen.extend(val_idx)
    assert sorted(seen) == list(range(23))
    with pytest.raises(ValueError, match="n_splits"):
        list(kfold_indices(3, n_splits=5))


def test_real_helper_bounds_and_messages():
    assert check_real(0, "m", low=0, high=1, high_inclusive=False) == 0.0
    assert check_real(np.float32(0.5), "m", low=0, high=1) == 0.5
    with pytest.raises(ValueError, match=r"m must be a real number in \[0, 1\); got 1"):
        check_real(1, "m", low=0, high=1, high_inclusive=False)
    with pytest.raises(ValueError, match="> 0"):
        check_real(0.0, "s", low=0, low_inclusive=False)
    with pytest.raises(ValueError, match="finite"):
        check_real(np.nan, "x")
    for bad in (True, np.bool_(False), "1", None, [1.0]):
        with pytest.raises(TypeError, match="real number"):
            check_real(bad, "x")


def test_bool_helper_accepts_only_bools():
    assert check_bool(True, "flag") is True
    assert check_bool(np.bool_(False), "flag") is False
    for bad in (0, 1, "yes", None, 1.0):
        with pytest.raises(TypeError, match="flag must be True or False"):
            check_bool(bad, "flag")


def test_standard_scaler_get_params_is_empty():
    # StandardScaler has no hyperparameters; get_params must not pick up the
    # *args of object.__init__.
    assert StandardScaler().get_params() == {}


def test_stratified_split_refuses_an_empty_test_set():
    # 5 rows per class and test_size=0.1: each class rounds to 0 test rows.
    X = np.arange(20.0).reshape(10, 2)
    y = np.array([0] * 5 + [1] * 5)
    with pytest.raises(ValueError, match="no samples for testing"):
        train_test_split(X, y, test_size=0.1, stratify=y, random_state=0)
