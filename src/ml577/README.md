# `ml577` package guide

This folder is the library. Each subpackage holds one family of algorithms;
the private modules (`_linear.py`, `_cart.py`, ...) contain the
implementations and the subpackage `__init__.py` re-exports the public classes.
Each algorithm subpackage also has its own README (linked in the table) with
the idea behind the method, its objective, the algorithm step by step, the
hyperparameters and learned attributes, practical notes, and what the tests
check.

| Subpackage / module | Public API | Core computation |
|---|---|---|
| [`linear_models`](linear_models/README.md) | `LinearRegression`, `LogisticRegression` | least squares by normal equations (`lstsq`) or batch gradient descent with an optional ridge penalty; softmax cross-entropy minimized by gradient descent |
| [`neural_networks`](neural_networks/README.md) | `MLPClassifier` | fully connected network, ReLU / tanh / sigmoid hidden layers, softmax output, backpropagation, mini-batch SGD with momentum, L2 penalty, early stopping |
| [`neighbors`](neighbors/README.md) | `KNeighborsClassifier`, `KNeighborsRegressor`, `pairwise_distances` | vectorized Minkowski distances, uniform or inverse-distance weighting |
| [`trees`](trees/README.md) | `DecisionTreeClassifier`, `DecisionTreeRegressor`, `Tree` | CART: greedy binary splits chosen by Gini, entropy or squared error, searched in one pass per feature with cumulative sums |
| [`ensembles`](ensembles/README.md) | `RandomForestClassifier`, `RandomForestRegressor`, `GradientBoostingRegressor` | bootstrap aggregation with random feature subsets and out-of-bag scores; gradient boosting of regression trees on residuals with shrinkage and subsampling |
| [`decomposition`](decomposition/README.md) | `PCA` | SVD of the centered data with a deterministic sign convention |
| [`clustering`](clustering/README.md) | `KMeans`, `DBSCAN` | Lloyd's algorithm with k-means++ seeding and several restarts; density-based clustering by breadth-first expansion of core points |
| `preprocessing` | `StandardScaler`, `train_test_split`, `kfold_indices` | scaling with training statistics, (stratified) splits, K-fold indices |
| `model_selection` | `cross_val_score`, `bootstrap_ci` | K-fold CV with the scaler refitted inside each fold; percentile bootstrap intervals |
| `pipeline` | `Pipeline`, `make_pipeline` | chains transformers and a final estimator; `fit` fits each step on the previous step's output, `predict` / `score` pass new data through the fitted steps only (used for PCA + KNN in notebook 04) |
| `datasets` | `load_openrouter_models`, `load_openrouter_market_day`, `text_llm_table`, `FEATURE_DESCRIPTIONS` | loading the committed OpenRouter data and building the modelling table (needs pandas) |
| `base` | `BaseEstimator`, `RegressorMixin`, `ClassifierMixin` | `get_params` / `set_params` from the constructor signature; default `score` |
| `_validation` | `NotFittedError` and input checks | shared validation used by every estimator |

## Conventions every estimator follows

1. The constructor only stores hyperparameters (no validation, no work), so
   `get_params` / `set_params` work for every class.
2. `fit(X, y)` validates the inputs and hyperparameters, learns, stores the
   learned state in attributes ending in `_`, and returns `self`.
3. `predict` / `transform` first check that the model is fitted
   (`NotFittedError` otherwise) and that `X` has as many features as during
   `fit`.
4. Classifiers accept any label type (strings included), expose `classes_` and
   `predict_proba`, and return labels of the original type.
5. Randomness comes only from `random_state` through
   `_validation.check_random_state`, so a fixed seed reproduces the result.

## Adding an estimator

Subclass `BaseEstimator` (plus `RegressorMixin` or `ClassifierMixin`), follow
the conventions above, use the helpers in `_validation.py`, write a NumPy-style
docstring that states the objective, export the class from its subpackage, and
add it to the parametrized lists in `tests/test_api_contract.py` so that it is
checked against the shared contract.
