# `ml577.trees`

Classification and regression trees (CART), grown greedily from scratch.

| Class | Task | Split criterion | Leaf prediction |
|---|---|---|---|
| `DecisionTreeClassifier` | classification | Gini index or entropy | class proportions (majority class for `predict`) |
| `DecisionTreeRegressor` | regression | squared error (node variance) | mean target |
| `Tree` | fitted structure | — | arrays describing every node |

Source: [`_cart.py`](_cart.py). Tests: [`tests/test_trees.py`](../../../tests/test_trees.py).
Used in notebooks [01](../../../examples/01_regression_llm_prices.ipynb) (regression tree) and
[02](../../../examples/02_classification_open_weights.ipynb) (classification tree), and as the
building block of every model in [`ml577.ensembles`](../ensembles/README.md).

## Idea

A tree asks a sequence of yes/no questions of the form "is feature $j$ at most
$t$?". Each question splits the training rows into two groups that are purer
(more homogeneous in the target) than before. The result is a set of
rectangular regions with one constant prediction each, which is easy to read
(`export_text`) but, if grown deep, follows the noise in the training data.

## Split rule

At a node with sample set $S$ ($n$ rows), every candidate split into $S_L$
and $S_R$ is scored by the impurity decrease

$$\Delta = n\,I(S) - n_L\,I(S_L) - n_R\,I(S_R),$$

with impurity

* Gini: $I = 1 - \sum_k p_k^2$, entropy: $I = -\sum_k p_k \log_2 p_k$, where
  $p_k$ are the class proportions in the node;
* squared error: $I = \frac{1}{n}\sum_{i \in S}(y_i - \bar y_S)^2$, the node
  variance.

Candidate thresholds lie halfway between consecutive distinct sorted values of
a feature. The split with the largest $\Delta$ over all candidate features and
thresholds is chosen.

## Algorithm

1. Start with all training rows in the root.
2. For each candidate feature, sort the node's rows once and compute the
   impurity of every left/right partition in one pass with cumulative sums
   (cumulative class counts for classification; cumulative sums of $y$ and
   $y^2$ for regression). Partitions that would leave fewer than
   `min_samples_leaf` rows on a side, or that fall between equal values, are
   skipped.
3. Split the node if the best decrease divided by the total number of training
   rows is at least `min_impurity_decrease`, and push both children on a
   stack.
4. A node becomes a leaf when it reaches `max_depth`, has fewer than
   `min_samples_split` rows (or fewer than `2 * min_samples_leaf`), is pure,
   or has no valid split.

With `max_features` set, each split examines only a random subset of the
features (drawn with `random_state`); this is what random forests use.

## Hyperparameters

`criterion`, `max_depth`, `min_samples_split`, `min_samples_leaf`,
`max_features` (`None`, `"sqrt"`, `"log2"`, an int, or a fraction in (0, 1]),
`min_impurity_decrease`, `random_state`.

## Learned state and methods

* `tree_`: a `Tree` with one entry per node in the arrays `feature`
  (`-1` for a leaf), `threshold`, `left`, `right`, `value`, `impurity`,
  `n_samples` and `depth`. Rows with `x[feature] <= threshold` go left.
* `feature_importances_`: total impurity decrease contributed by each feature,
  normalized to sum to one.
* `classes_` (classifier), `n_features_in_`.
* `apply(X)` (leaf index of each row), `get_depth()`, `get_n_leaves()`,
  `export_text(feature_names=...)` (the tree as indented text).

## Practical notes

Trees need no feature scaling and handle interactions automatically, but a
fully grown tree has high variance: small changes in the data can change the
splits. Limit `max_depth` or `min_samples_leaf` (tuned by cross-validation in
the notebooks) or average many trees in a random forest. Impurity-based
importances favour features with many distinct values.

## What the tests check

* Gini and entropy match hand calculations.
* A stump finds the obvious threshold, and a regression stump predicts the
  two group means.
* A fully grown tree fits its training data.
* Compared with scikit-learn at the same depth: the regression tree gives the
  same predictions and feature importances (to 1e-10); the classification
  trees (Gini and entropy) reach the same training accuracy and agree on more
  than 97% of new points (ties between equally good splits may be broken
  differently).
* Depth and leaf-size limits are respected; a constant target gives a single
  leaf.
* Feature importances point to the informative feature.
* `max_features` with a fixed seed is reproducible.
* `export_text` uses the given feature names.
* Invalid hyperparameters raise clear errors.
