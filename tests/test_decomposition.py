"""Correctness tests for PCA."""

from __future__ import annotations

import numpy as np
import pytest
from sklearn.decomposition import PCA as SkPCA

from ml577.decomposition import PCA


def test_points_on_a_line_have_one_component():
    # Points on y = x: all variance lies along (1, 1)/sqrt(2).
    t = np.array([-2.0, -1.0, 0.0, 1.0, 2.0])
    X = np.column_stack([t, t]) + np.array([3.0, -1.0])
    pca = PCA().fit(X)
    np.testing.assert_allclose(pca.components_[0], np.array([1, 1]) / np.sqrt(2))
    np.testing.assert_allclose(pca.explained_variance_ratio_, [1.0, 0.0], atol=1e-12)
    # Variance of t*sqrt(2) with ddof=1: 2 * var(t) = 2 * 2.5 = 5.
    assert pca.explained_variance_[0] == pytest.approx(5.0)
    np.testing.assert_allclose(pca.mean_, [3.0, -1.0])


def test_matches_eigendecomposition_of_covariance():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(200, 4)) @ rng.normal(size=(4, 4))
    pca = PCA().fit(X)
    eigvals = np.sort(np.linalg.eigvalsh(np.cov(X, rowvar=False)))[::-1]
    np.testing.assert_allclose(pca.explained_variance_, eigvals)


def test_matches_scikit_learn_up_to_sign():
    rng = np.random.default_rng(1)
    X = rng.normal(size=(150, 5)) @ rng.normal(size=(5, 5))
    ours = PCA(n_components=3).fit(X)
    ref = SkPCA(n_components=3).fit(X)
    np.testing.assert_allclose(ours.explained_variance_, ref.explained_variance_)
    np.testing.assert_allclose(
        np.abs(ours.components_), np.abs(ref.components_), atol=1e-10
    )
    np.testing.assert_allclose(
        np.abs(ours.transform(X)), np.abs(ref.transform(X)), atol=1e-8
    )


def test_components_are_orthonormal_and_scores_uncorrelated():
    rng = np.random.default_rng(2)
    X = rng.normal(size=(100, 6)) @ rng.normal(size=(6, 6))
    pca = PCA().fit(X)
    np.testing.assert_allclose(
        pca.components_ @ pca.components_.T, np.eye(6), atol=1e-10
    )
    scores = pca.transform(X)
    cov = np.cov(scores, rowvar=False)
    np.testing.assert_allclose(cov, np.diag(np.diag(cov)), atol=1e-8)


def test_full_rank_reconstruction_is_exact_and_error_decreases_with_k():
    rng = np.random.default_rng(3)
    X = rng.normal(size=(50, 4))
    errors = [PCA(n_components=k).fit(X).reconstruction_error(X) for k in range(1, 5)]
    assert errors[-1] == pytest.approx(0.0, abs=1e-20)
    assert all(a >= b for a, b in zip(errors, errors[1:], strict=False))


def test_float_n_components_keeps_enough_variance():
    rng = np.random.default_rng(4)
    X = rng.normal(size=(100, 5)) * np.array([10, 5, 1, 0.5, 0.1])
    pca = PCA(n_components=0.95).fit(X)
    assert pca.explained_variance_ratio_.sum() >= 0.95
    assert pca.n_components_ < 5


def test_sign_convention_is_deterministic():
    rng = np.random.default_rng(5)
    X = rng.normal(size=(40, 3))
    a = PCA().fit(X).components_
    b = PCA().fit(X.copy()).components_
    np.testing.assert_array_equal(a, b)
    for row in a:
        assert row[np.argmax(np.abs(row))] > 0


@pytest.mark.parametrize("n_components", [0, 4, 1.5, "all"])
def test_rejects_bad_n_components(n_components):
    with pytest.raises((ValueError, TypeError)):
        PCA(n_components=n_components).fit(
            np.random.default_rng(0).normal(size=(10, 3))
        )


def test_inverse_transform_checks_width():
    pca = PCA(n_components=2).fit(np.random.default_rng(0).normal(size=(10, 3)))
    with pytest.raises(ValueError, match="components"):
        pca.inverse_transform(np.zeros((2, 3)))


def test_bad_n_components_on_refit_keeps_the_previous_fit():
    rng = np.random.default_rng(4)
    X = rng.normal(size=(20, 3))
    pca = PCA(n_components=2).fit(X)
    mean, Z = pca.mean_.copy(), pca.transform(X)
    with pytest.raises(ValueError, match="n_components"):
        pca.set_params(n_components=5).fit(X + 10.0)
    np.testing.assert_array_equal(pca.mean_, mean)
    np.testing.assert_array_equal(pca.transform(X), Z)
