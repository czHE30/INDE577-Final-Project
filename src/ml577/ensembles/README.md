# `ml577.ensembles`

Ensembles of the decision trees in [`ml577.trees`](../trees/README.md).

| Class | Task | Ensemble type |
|---|---|---|
| `RandomForestClassifier` | classification | bagging + random feature subsets, soft voting |
| `RandomForestRegressor` | regression | bagging + random feature subsets, averaging |
| `GradientBoostingRegressor` | regression | gradient boosting of shallow trees (squared-error loss) |

Sources: [`_forest.py`](_forest.py), [`_boosting.py`](_boosting.py).
Tests: [`tests/test_ensembles.py`](../../../tests/test_ensembles.py).
Used in notebooks [01](../../../examples/01_regression_llm_prices.ipynb) (random forest and
gradient boosting for prices) and [02](../../../examples/02_classification_open_weights.ipynb)
(random forest classifier).

## Two ways to combine trees

A deep tree has low bias but high variance; a shallow tree has low variance
but high bias. The two ensembles attack different halves of this trade-off:

* a **random forest** averages many deep, *decorrelated* trees to reduce
  variance;
* **gradient boosting** adds many shallow, *dependent* trees, each correcting
  the errors of the ones before it, to reduce bias.

## Random forest

**Why averaging helps.** For $B$ trees with variance $\sigma^2$ and pairwise
correlation $\rho$, the average has variance

$$\rho\sigma^2 + \frac{1-\rho}{B}\sigma^2 .$$

More trees shrink the second term; making the trees less alike shrinks $\rho$.

**Algorithm.** For $b = 1, \dots, B$ (`n_estimators`):

1. draw a bootstrap sample of $n$ rows with replacement (`bootstrap=True`;
   otherwise use all rows);
2. grow a tree on it, examining only `max_features` randomly chosen features
   at each split (default `"sqrt"` for classification, `1.0`, i.e. all
   features, for regression).

All trees share one random generator seeded by `random_state`, so the trees
differ from each other but the whole forest is reproducible.

**Prediction.** The classifier averages the trees' class probabilities and
predicts the most probable class (soft voting); the regressor averages the
trees' predictions, $\hat y(x) = \frac{1}{B}\sum_b T_b(x)$.

**Out-of-bag (OOB) score.** Each bootstrap sample leaves out about
$(1 - 1/n)^n \approx 37\%$ of the rows. With `oob_score=True`, every row is
predicted only by the trees that did not see it, giving a free estimate of
generalization performance (`oob_score_`: accuracy or $R^2$).

**Hyperparameters.** `n_estimators`, `max_depth`, `min_samples_split`,
`min_samples_leaf`, `max_features`, `bootstrap`, `oob_score`,
`random_state`.

**Learned state.** `estimators_`, `feature_importances_` (mean of the trees'
impurity-based importances), `oob_score_`, `classes_` (classifier),
`n_features_in_`.

## Gradient boosting

**Model.** An additive model built stage by stage,

$$F_M(x) = F_0 + \nu \sum_{m=1}^{M} h_m(x),$$

where $F_0$ is the training mean (the best constant) and $\nu$ is the
learning rate (shrinkage).

**Algorithm.** For the loss $L = \tfrac12 (y - F)^2$ the negative gradient at
stage $m$ is the residual $r_i = y_i - F_{m-1}(x_i)$. Each stage

1. computes the residuals of the current model;
2. optionally draws a fraction `subsample` of the rows without replacement
   (stochastic gradient boosting);
3. fits a regression tree of depth `max_depth` to the residuals;
4. adds the tree, multiplied by $\nu$, to the model.

`train_score_` records the training mean squared error after every stage, and
`staged_predict(X)` yields the predictions after each stage, which gives the
validation curve used to choose the number of stages.

**Hyperparameters.** `n_estimators` ($M$), `learning_rate` ($\nu$),
`max_depth`, `min_samples_leaf`, `subsample`, `random_state` (row
subsampling).

**Learned state.** `init_` ($F_0$), `estimators_`, `train_score_`,
`feature_importances_`, `n_features_in_`.

## Practical notes

* Forests are hard to overfit by adding trees; their main knobs are
  `max_features` and leaf size.
* Boosting can overfit if it runs too long: a smaller learning rate needs more
  stages but usually generalizes better. Choose the number of stages on
  validation data (`staged_predict`).
* Neither method needs feature scaling.

## What the tests check

* A forest beats a single deep tree on held-out data.
* A one-tree forest without bootstrap equals a single decision tree.
* Forest probabilities are valid and the OOB score is reasonable for
  classification and regression; a class missing from a bootstrap sample is
  handled; `oob_score` requires `bootstrap`.
* The seed controls the forest's randomness.
* The first boosting stage equals the mean plus a shrunken tree; the training
  error decreases and `staged_predict` agrees with `predict`.
* Boosting generalizes on the Friedman benchmark; stochastic boosting is
  reproducible with a seed.
* Invalid hyperparameters raise clear errors.
