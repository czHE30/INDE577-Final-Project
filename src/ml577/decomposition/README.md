# `ml577.decomposition`

Principal component analysis (PCA) via the singular value decomposition.

| Class | Task | Implementation |
|---|---|---|
| `PCA` | dimensionality reduction | thin SVD of the centered data, deterministic sign convention |

Source: [`_pca.py`](_pca.py). Tests: [`tests/test_decomposition.py`](../../../tests/test_decomposition.py).
Used in notebooks [04](../../../examples/04_pca_benchmarks_and_listings.ipynb) (benchmark and
listing structure, PCA + KNN) and [05](../../../examples/05_clustering_market_segments.ipynb)
(two-dimensional display of the clusters).

## Idea

When features are correlated, the data occupy fewer directions than there are
features. PCA finds a new set of orthogonal axes, ordered by how much of the
data's variance lies along each. Keeping only the first few axes compresses
the data while losing as little variance as possible.

## Two equivalent definitions

Let $X_c$ be the centered data ($n$ rows) and $S = X_c^\top X_c/(n-1)$ its
sample covariance.

* **Maximum variance.** $v_1 = \arg\max_{\lVert v\rVert = 1} v^\top S v$ is
  the top eigenvector of $S$; each later direction maximizes the variance
  among directions orthogonal to the earlier ones.
* **Best low-rank reconstruction.** Projecting onto the first $k$ directions
  minimizes $\lVert X_c - X_c V_k V_k^\top\rVert_F^2$.

## Algorithm

1. Center: $X_c = X - \bar x$ (stored in `mean_`).
2. Thin SVD: $X_c = U \Sigma V^\top$. The rows of $V^\top$ are the principal
   axes, and the explained variances are $\sigma_j^2/(n-1)$, the eigenvalues
   of $S$.
3. Sign convention: an axis and its negative describe the same direction, so
   each axis is flipped if needed to make its largest-magnitude loading
   positive. The signs therefore do not depend on the SVD routine
   (unless two loadings of an axis are almost tied in magnitude): refitting
   gives identical results, and other machines agree up to floating-point
   rounding.
4. Keep $k$ components: an int keeps that many; a float in (0, 1) keeps the
   smallest number whose cumulative explained-variance ratio reaches it;
   `None` keeps $\min(n, p)$.

Scores are $Z = (X - \bar x)V_k$ (`transform`), and the rank-$k$
reconstruction is $\hat X = Z V_k^\top + \bar x$ (`inverse_transform`).

## Parameters and learned state

* `n_components`: int, float in (0, 1), or `None`.
* `components_` (shape `(n_components, n_features)`), `explained_variance_`,
  `explained_variance_ratio_`, `singular_values_`, `mean_`, `n_components_`,
  `n_features_in_`.
* Methods: `fit`, `transform`, `fit_transform`, `inverse_transform`,
  `reconstruction_error` (mean squared error of the rank-$k$
  reconstruction).

## Practical notes

* PCA is not scale invariant: standardize features measured in different
  units, otherwise the feature with the largest variance dominates.
* Components are linear combinations; PCA cannot find curved or clustered
  structure.
* High variance is not the same as relevance to a prediction target, so check
  a downstream model (notebook 04 does this with KNN) before replacing the
  features with a few components. Fit PCA on training data only.

## What the tests check

* Points on a line have exactly one non-zero component.
* Explained variances match the eigendecomposition of the covariance matrix,
  and components match scikit-learn up to sign.
* Components are orthonormal and the scores are uncorrelated.
* Full-rank reconstruction is exact, and the reconstruction error decreases
  as components are added.
* A float `n_components` keeps enough variance.
* The sign convention is deterministic.
* Invalid `n_components` and a wrong width in `inverse_transform` raise clear
  errors.
