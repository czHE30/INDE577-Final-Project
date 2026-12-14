# `ml577.neighbors`

K-nearest-neighbor (KNN) classification and regression.

| Name | Task | Implementation |
|---|---|---|
| `KNeighborsClassifier` | classification | (weighted) majority vote of the k nearest training points |
| `KNeighborsRegressor` | regression | (weighted) mean target of the k nearest training points |
| `pairwise_distances` | helper | vectorized Minkowski distances between two sets of rows |

Source: [`_knn.py`](_knn.py). Tests: [`tests/test_neighbors.py`](../../../tests/test_neighbors.py).
Used in notebooks [01](../../../examples/01_regression_llm_prices.ipynb) (regression),
[02](../../../examples/02_classification_open_weights.ipynb) (classification) and
[04](../../../examples/04_pca_benchmarks_and_listings.ipynb) (KNN on PCA scores);
notebook [05](../../../examples/05_clustering_market_segments.ipynb) uses
`pairwise_distances` for the DBSCAN k-distance plot.

## Idea

Similar inputs should have similar outputs. KNN learns nothing in advance: it
stores the training set and, for a new point, looks at the k training points
closest to it. A small k follows the training data closely (low bias, high
variance); a large k averages over a wider neighborhood (smoother, higher
bias).

## Definitions

Distance (Minkowski, `p=2` Euclidean, `p=1` Manhattan):

$$d(a, b) = \Big(\sum_j |a_j - b_j|^p\Big)^{1/p}.$$

With $N_k(x)$ the k nearest training points to $x$ and weights $w_i = 1$
(`weights="uniform"`) or $w_i = 1/d(x, x_i)$ (`weights="distance"`):

* classifier: $\hat y(x) = \arg\max_c \sum_{i \in N_k(x)} w_i\,1[y_i = c]$, and
  `predict_proba` returns the normalized weighted votes;
* regressor: $\hat y(x) = \sum_{i \in N_k(x)} w_i y_i \big/ \sum_{i \in N_k(x)} w_i$.

## Implementation details

* Euclidean distances use the expansion
  $\lVert a\rVert^2 + \lVert b\rVert^2 - 2a^\top b$ (one matrix product,
  clipped at zero before the square root); other values of `p` use
  broadcasting.
* `kneighbors` sorts with a stable sort, so ties in distance are broken by
  training order and results are deterministic.
* With distance weights, a query that exactly matches a training point
  (distance 0) gives all of the weight to the exact match(es).
* Vote ties are broken in favour of the class that comes first in `classes_`.

## Hyperparameters

`n_neighbors` (must not exceed the number of training samples), `weights`,
`p` (at least 1).

## Learned state

`X_train_`, `y_train_`, `classes_` (classifier), `n_features_in_`.

## Practical notes

Distances depend on the scale of each feature, so standardize first (the
notebooks fit the scaler on the training data only). Prediction cost grows
with the size of the training set, and in many dimensions all points become
roughly equally far apart; notebook 04 tests whether KNN on a few PCA scores
does as well as KNN on all features.

## What the tests check

* `pairwise_distances` matches a hand example.
* With k = 1 the classifier memorizes the training data.
* A regression prediction matches a hand calculation, and distance weights
  give an exact match all of the weight.
* Predictions match scikit-learn for uniform and distance weights.
* `kneighbors` returns sorted distances.
* Invalid hyperparameters raise clear errors.
