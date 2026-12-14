# `ml577.linear_models`

Linear models trained directly from their objective functions.

| Class | Task | Implementation |
|---|---|---|
| `LinearRegression` | regression | normal equations (`solver="normal"`) or full-batch gradient descent (`solver="gd"`), optional ridge penalty |
| `LogisticRegression` | binary and multiclass classification | softmax cross-entropy with an L2 penalty, full-batch gradient descent |

Source: [`_linear.py`](_linear.py). Tests: [`tests/test_linear_models.py`](../../../tests/test_linear_models.py).
Used in notebooks [01](../../../examples/01_regression_llm_prices.ipynb) (linear regression),
[02](../../../examples/02_classification_open_weights.ipynb) and
[03](../../../examples/03_neural_network_top50_adoption.ipynb) (logistic regression).

## Linear regression

**Idea.** Predict the target as a weighted sum of the features plus an
intercept, and choose the weights that make the squared prediction errors as
small as possible.

**Objective.**

$$J(w, b) = \frac{1}{n}\sum_{i=1}^{n} (y_i - x_i^\top w - b)^2 + \alpha \lVert w \rVert_2^2$$

The intercept $b$ is never penalized.

**Algorithm.**

* `solver="normal"`: center $X$ and $y$, then solve
  $(X_c^\top X_c + n\alpha I)\,w = X_c^\top y_c$ with `numpy.linalg.lstsq`,
  which also handles collinear (rank-deficient) features. The intercept is
  $b = \bar y - \bar x^\top w$. This is the exact minimizer.
* `solver="gd"`: start from zero and repeat $w \leftarrow w - \eta \nabla_w J$,
  $b \leftarrow b - \eta \nabla_b J$ for `max_iter` epochs, stopping early when
  the loss improves by less than `tol`. The loss after every epoch is stored
  in `loss_curve_`, so the path towards the closed-form solution can be
  plotted.

**Hyperparameters.** `solver`, `alpha` (ridge strength), `learning_rate`,
`max_iter` and `tol` (gradient descent only), `fit_intercept`.

**Learned state.** `coef_`, `intercept_`, `loss_curve_`, `n_iter_`,
`n_features_in_`.

**Practical notes.** Gradient descent converges only when the learning rate is
small relative to the largest eigenvalue of $2X^\top X/n$, so standardize the
features first. If the loss becomes infinite or NaN, `fit` raises a
`FloatingPointError` that suggests lowering the learning rate, instead of
returning meaningless weights.

## Logistic regression

**Idea.** Give every class a linear score and turn the scores into
probabilities with the softmax function. With two classes this is ordinary
(sigmoid) logistic regression.

**Model and objective.**

$$P(y = k \mid x) = \operatorname{softmax}(W^\top x + b)_k, \qquad
J(W, b) = -\frac{1}{n}\sum_{i=1}^n \log P(y_i \mid x_i) + \frac{\alpha}{2}\lVert W \rVert_F^2$$

**Algorithm.** Full-batch gradient descent. The gradient of the mean
cross-entropy with respect to the scores is $(\hat P - Y)/n$, where $Y$ is the
one-hot label matrix. The objective is convex, so a small enough step size
reaches the global minimum.

**Hyperparameters.** `learning_rate`, `max_iter`, `alpha` (a small positive
value keeps the weights finite when the classes are linearly separable),
`tol`.

**Learned state.** `classes_`, `coef_` (shape `(n_features, n_classes)`),
`intercept_`, `loss_curve_`, `n_iter_`, `n_features_in_`.

**Methods.** `decision_function` (linear scores), `predict_proba`, `predict`.

## What the tests check

* An exact line is recovered, and a two-point example matches a hand
  calculation.
* The normal equations and the ridge penalty match scikit-learn.
* Gradient descent converges to the closed-form solution; divergence is
  reported; collinear features do not crash.
* The cross-entropy part of the weight gradient used in `fit`,
  $X^\top(\hat P - Y)/n$, re-derived in the test, matches finite differences
  (the penalty term and the intercept gradient are not checked there);
  the logistic-regression probabilities match scikit-learn, its loss
  decreases, and it separates three well-separated blobs.
* Invalid linear-regression hyperparameters and single-class targets for
  logistic regression raise clear errors.
