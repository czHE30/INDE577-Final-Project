# `ml577.neural_networks`

A fully connected feed-forward neural network (multilayer perceptron) for
classification, trained with backpropagation.

| Class | Task | Implementation |
|---|---|---|
| `MLPClassifier` | binary and multiclass classification | dense hidden layers (ReLU, tanh or sigmoid), softmax output, mini-batch SGD with momentum, L2 penalty |

Source: [`_mlp.py`](_mlp.py). Tests: [`tests/test_neural_networks.py`](../../../tests/test_neural_networks.py).
Used in notebook [03](../../../examples/03_neural_network_top50_adoption.ipynb).

## Idea

A linear model draws one straight boundary between classes. A hidden layer
first maps the inputs through many learned linear functions followed by a
non-linear activation; the output layer is then a softmax (logistic)
regression on these learned features. Stacking layers lets the network
represent curved decision boundaries, for example XOR, which no linear model
can fit.

## Model and objective

For hidden layers $\ell = 1, \dots, L-1$:

$$z^{(\ell)} = a^{(\ell-1)} W^{(\ell)} + b^{(\ell)}, \qquad a^{(\ell)} = \sigma(z^{(\ell)}), \qquad a^{(0)} = x,$$

and the output layer applies softmax. Training minimizes the mean
cross-entropy plus an L2 penalty on the weights:

$$J = -\frac{1}{n}\sum_i \log \hat p_{i, y_i} + \frac{\alpha}{2}\sum_\ell \lVert W^{(\ell)} \rVert_F^2 .$$

## Algorithm

1. **Initialization.** He initialization ($\mathcal N(0, 2/\text{fan\_in})$)
   for ReLU and Glorot initialization ($\mathcal N(0, 2/(\text{fan\_in} +
   \text{fan\_out}))$) for tanh and sigmoid, so activations neither vanish nor
   explode at the start. Biases start at zero.
2. **Forward pass** on a shuffled mini-batch.
3. **Backpropagation.** The output error is
   $\delta^{(L)} = (\hat P - Y)/m$ for a batch of size $m$, and for hidden
   layers $\delta^{(\ell)} = (\delta^{(\ell+1)} W^{(\ell+1)\top}) \odot
   \sigma'(z^{(\ell)})$. The weight gradient of layer $\ell$ is
   $a^{(\ell-1)\top}\delta^{(\ell)} + \alpha W^{(\ell)}$.
4. **Momentum update.** $v \leftarrow \mu v - \eta \nabla$, then
   $W \leftarrow W + v$ (and the same for the biases).
5. After each epoch the full-training-set objective is appended to
   `loss_curve_`. Training stops after `max_epochs`, or earlier when this
   training loss has not improved by more than `tol` for `n_iter_no_change`
   consecutive epochs. A non-finite loss raises `FloatingPointError`.

The stopping rule uses the training loss. To choose the number of epochs or
the penalty on held-out data, use a validation split or cross-validation:
notebook 03 plots validation loss against epochs for three penalties
(section 5) and chooses the architecture and penalty by 5-fold
cross-validation (section 6).

## Hyperparameters

`hidden_layer_sizes`, `activation`, `learning_rate`, `max_epochs`,
`batch_size`, `alpha` (L2 strength), `momentum` (in $[0, 1)$), `tol`,
`n_iter_no_change`, `random_state` (controls initialization and shuffling).

## Learned state

`classes_`, `coefs_` (one weight matrix per layer, shape
`(n_units_in, n_units_out)`), `intercepts_`, `loss_curve_`, `n_iter_`,
`n_features_in_`.

## Practical notes

Standardize the inputs: gradient descent converges poorly when features have
very different scales. A network is not automatically better than logistic
regression on tabular data with few features; notebook 03 compares the two.

## What the tests check

* Backpropagation gradients, computed in the test with the same formulas as
  `fit` and the package's own forward pass and loss, match finite differences
  for a two-hidden-layer network with tanh and with sigmoid activations.
* Softmax rows sum to one and stay finite for large scores.
* The network learns XOR, which no linear model can fit.
* Weight shapes follow the architecture.
* The same seed gives the same network and a different seed a different one.
* Invalid hyperparameters raise clear errors.
