# `ml577.clustering`

Two unsupervised clustering algorithms with different ideas of what a cluster
is.

| Class | A cluster is ... | Implementation |
|---|---|---|
| `KMeans` | a group of points close to a common center | Lloyd's algorithm, k-means++ seeding, several restarts |
| `DBSCAN` | a dense region, separated from others by sparse regions | core points chained by breadth-first search; outliers labelled noise |

Sources: [`_kmeans.py`](_kmeans.py), [`_dbscan.py`](_dbscan.py).
Tests: [`tests/test_clustering.py`](../../../tests/test_clustering.py).
Used in notebook [05](../../../examples/05_clustering_market_segments.ipynb).

## K-means

**Objective.** Choose $K$ centers $\mu_1, \dots, \mu_K$ and an assignment
$c(i)$ of every point to minimize the within-cluster sum of squares
(inertia):

$$J = \sum_{i=1}^n \lVert x_i - \mu_{c(i)} \rVert^2 .$$

**Lloyd's algorithm.** Alternate two steps, each of which can only lower $J$:

1. assign every point to its nearest center;
2. move every center to the mean of its points.

Stop when no center moves more than `tol` or after `max_iter` iterations. If a
cluster becomes empty, its center is re-seeded at the point farthest from its
nearest center.

**Seeding and restarts.** Lloyd's algorithm converges, but only to a local
minimum that depends on the starting centers. With `init="k-means++"` the
first center is a random data point and each further center is drawn with
probability proportional to its squared distance from the centers already
chosen, which spreads the seeds out. The whole procedure is repeated `n_init`
times and the run with the lowest inertia is kept.

**Hyperparameters.** `n_clusters`, `init` (`"k-means++"` or `"random"`),
`n_init`, `max_iter`, `tol`, `random_state`.

**Learned state and methods.** `cluster_centers_`, `labels_`, `inertia_`,
`n_iter_`, `n_features_in_`; `predict` (nearest center), `fit_predict`,
`transform` (distance to every center).

**Assumptions.** Roughly spherical clusters of similar size; sensitive to
feature scale and to outliers; always returns exactly $K$ groups, even when
the data have no cluster structure. $K$ must be chosen, e.g. with the elbow of
the inertia curve and the silhouette score as in notebook 05.

## DBSCAN

**Definitions.** The $\varepsilon$-neighborhood of $x$ is
$N_\varepsilon(x) = \{x' : d(x, x') \le \varepsilon\}$ and includes $x$
itself.

* A **core point** has at least `min_samples` points in its neighborhood.
* Two core points are connected if each lies in the other's neighborhood;
  a cluster is a connected group of core points.
* A **border point** is not core but lies within $\varepsilon$ of a core
  point; it joins the cluster of the first core point that reaches it.
* All other points are **noise** (label `-1`).

**Algorithm.**

1. Compute all pairwise distances and each point's neighborhood.
2. Mark core points.
3. For each core point not yet labelled, start a new cluster and expand it by
   breadth-first search: every unlabelled point in the neighborhood of a core
   point joins the cluster, and core points found this way are expanded in
   turn (border points are not expanded).

**Hyperparameters.** `eps`, `min_samples`, `p` (Minkowski exponent of the
distance).

**Learned state.** `labels_`, `core_sample_indices_`, `n_clusters_`,
`n_features_in_`; method `fit_predict`. DBSCAN has no `predict` for new
points.

**Strengths and limits.** No need to choose the number of clusters; finds
non-convex clusters; flags outliers. But $\varepsilon$ depends on the feature
scale, a single $\varepsilon$ struggles when clusters have very different
densities, and the full distance matrix uses $O(n^2)$ memory, so this
implementation is meant for data sets of up to a few thousand rows. A
k-distance plot (each point's distance to its `min_samples`-th nearest
neighbor, sorted) helps choose $\varepsilon$, as in notebook 05.

## What the tests check

* K-means: a four-point hand example (two points per cluster); separated blobs are recovered; inertia
  matches its definition and decreases with $K$; with one cluster the center
  is the mean; the seed makes results reproducible; random initialization
  also works; invalid hyperparameters raise errors.
* DBSCAN: a hand example with core, border and noise points; the two
  interleaved "moons" are found where K-means fails; on blobs with two
  outliers the partition (up to relabelling), the noise points and the core
  points are identical to scikit-learn's DBSCAN; a tiny $\varepsilon$ makes every point noise;
  invalid hyperparameters raise errors.
