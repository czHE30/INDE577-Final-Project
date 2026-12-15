# ml577: machine learning from first principles, applied to the LLM market

[![CI](https://github.com/czHE30/INDE577-Final-Project/actions/workflows/ci.yml/badge.svg)](https://github.com/czHE30/INDE577-Final-Project/actions/workflows/ci.yml)

`ml577` is a small machine-learning library written from scratch in NumPy,
together with a set of teaching notebooks that apply every algorithm to one
real data set: the **OpenRouter catalog of large language models** (prices,
capabilities, hosting, benchmarks) and its **daily usage rankings**.

The project has two goals:

1. **Understand the algorithms.** Each method, from linear regression to
   DBSCAN, is implemented from its mathematical definition, documented,
   validated against trusted libraries and tested. scikit-learn is used only
   as a reference in tests and for evaluation metrics, never as the model.
2. **Answer real questions about the AI-model market.** What determines the
   price of an LLM API? Can we tell open-weight from proprietary models from
   their listings? Which models reach the daily top 50? Do benchmark scores
   measure one ability or many? What market segments exist?

---

## Contents

- [Quick start](#quick-start)
- [Repository layout](#repository-layout)
- [Notebooks and algorithms](#notebooks-and-algorithms)
- [The package](#the-package)
- [Testing and continuous integration](#testing-and-continuous-integration)
- [Data: source, license, and rebuild](#data-source-license-and-rebuild)
- [Main findings](#main-findings)
- [Ethics, privacy and licensing](#ethics-privacy-and-licensing)
- [Known limitations](#known-limitations)

---

## Quick start

The project uses [uv](https://docs.astral.sh/uv/) for a reproducible,
locked environment (Python 3.11 or newer; `.python-version` pins 3.12).

```bash
git clone https://github.com/czHE30/INDE577-Final-Project.git
cd INDE577-Final-Project
uv sync --locked              # creates .venv with the exact versions in uv.lock
uv run pytest                 # run the test suite
uv run ruff check .           # lint (also covers the notebooks)
uv run ruff format --check .  # formatting check
```

To work with the notebooks interactively, open `examples/` in VS Code (with
the Python and Jupyter extensions) and select the `.venv` interpreter, or start
JupyterLab on top of the project environment with
`uv run --with jupyterlab jupyter lab` (uv downloads JupyterLab the first time;
the locked environment itself only contains the kernel). To re-execute all
notebooks top to bottom from the command line:

```bash
uv run python scripts/run_notebooks.py        # all notebooks (about 10 minutes)
uv run python scripts/run_notebooks.py 03     # only notebooks whose name starts with 03
```

The notebooks read the committed files in `data/`, so no download, account or
API key is needed. The same steps are run by CI on fresh Linux, macOS and
Windows machines, and give the same printed results on all three.

## Repository layout

```
.
├── README.md                 this file
├── LICENSE                   MIT license for the code
├── pyproject.toml            package metadata, dependency groups, ruff and pytest config
├── uv.lock                   locked dependency versions
├── src/ml577/                the library (see "The package")
│   ├── linear_models/        LinearRegression, LogisticRegression
│   ├── neural_networks/      MLPClassifier
│   ├── neighbors/            KNeighborsClassifier, KNeighborsRegressor
│   ├── trees/                DecisionTreeClassifier, DecisionTreeRegressor
│   ├── ensembles/            RandomForest{Classifier,Regressor}, GradientBoostingRegressor
│   ├── decomposition/        PCA
│   ├── clustering/           KMeans, DBSCAN
│   ├── datasets/             loaders and feature engineering for the OpenRouter data
│   ├── preprocessing.py      StandardScaler, train_test_split, kfold_indices
│   ├── model_selection.py    leakage-safe cross_val_score, bootstrap_ci, grouped splits
│   ├── pipeline.py           Pipeline, make_pipeline (chain a transformer and a model)
│   ├── base.py               BaseEstimator (get/set_params), score mixins
│   └── _validation.py        input checks and NotFittedError
├── examples/                 applied notebooks 00-05 (executed, with outputs)
├── tests/                    pytest suite for the package, the data and the notebooks
├── data/                     committed OpenRouter extract and data/README.md
├── scripts/                  dataset builder, notebook runner and output check
└── .github/workflows/ci.yml  lint, format, tests and notebook execution on every push and pull request
```

## Notebooks and algorithms

Every notebook states a question, documents the data and features, explores
them, explains the algorithm (intuition and mathematics), imports the model
from `ml577`, explains preprocessing and the train/validation/test split,
evaluates with appropriate metrics and uncertainty, interprets the results, and
discusses assumptions and limitations. Alongside the market data, notebooks
01-05 also show most algorithms on a small toy problem whose answer is known
(01: random forest and boosting on a noisy sine curve; 02: the four
classifiers on two interleaving "moons"; 03: XOR; 04: a correlated
two-dimensional cloud; 05: K-means vs DBSCAN on moons with outliers), so that
their behaviour can be seen directly: decision boundaries, variance
reduction by averaging, boosting stage by stage, principal axes, and what
K-means and DBSCAN call a cluster.

| Notebook | Question | Algorithms (from `ml577`) |
|---|---|---|
| [`00_dataset_tour`](examples/00_dataset_tour.ipynb) | How is the OpenRouter data set organized? Units, keys, joins, missingness, sample construction, caveats | (data exploration) |
| [`01_regression_llm_prices`](examples/01_regression_llm_prices.ipynb) | What explains the price of an LLM API? | Linear regression (normal equations and gradient descent), KNN regression, regression tree, random forest, gradient boosting |
| [`02_classification_open_weights`](examples/02_classification_open_weights.ipynb) | Can a listing reveal whether a model is open-weight? Does the answer hold for developers never seen in training? | Logistic regression, KNN classification, classification tree, random forest |
| [`03_neural_network_top50_adoption`](examples/03_neural_network_top50_adoption.ipynb) | Which models reach the daily top 50? | Multilayer perceptron, compared with logistic regression |
| [`04_pca_benchmarks_and_listings`](examples/04_pca_benchmarks_and_listings.ipynb) | Do benchmarks measure one ability? How redundant are the listing features? | PCA, PCA + KNN |
| [`05_clustering_market_segments`](examples/05_clustering_market_segments.ipynb) | What market segments exist, and which models are outliers? | K-means, DBSCAN (PCA for display) |

Required algorithms and where they are used:

| Algorithm | Class | Notebook(s) |
|---|---|---|
| Linear regression | `linear_models.LinearRegression` | 01 |
| Logistic regression | `linear_models.LogisticRegression` | 02, 03 |
| Neural network | `neural_networks.MLPClassifier` | 03 |
| K-nearest neighbors | `neighbors.KNeighborsClassifier`, `KNeighborsRegressor` | 01, 02, 04 |
| Classification and regression trees | `trees.DecisionTreeClassifier`, `DecisionTreeRegressor` | 01, 02 |
| Random forest | `ensembles.RandomForestClassifier`, `RandomForestRegressor` | 01, 02 |
| Other ensemble method | `ensembles.GradientBoostingRegressor` | 01 |
| PCA | `decomposition.PCA` | 04, 05 |
| K-means | `clustering.KMeans` | 05 |
| DBSCAN | `clustering.DBSCAN` | 05 |

## The package

All estimators share one interface, modelled on scikit-learn so that it is
familiar:

```python
from ml577.ensembles import RandomForestRegressor

model = RandomForestRegressor(n_estimators=200, max_features=0.33, random_state=0)
model.fit(X_train, y_train)  # returns self; learned state ends in "_"
y_hat = model.predict(X_test)
model.score(X_test, y_test)  # R^2 for regressors, accuracy for classifiers
model.get_params()
model.set_params(max_depth=5)
```

Design rules followed throughout:

* **Implemented, not wrapped.** The core computations are our own: normal
  equations and gradient descent; softmax cross-entropy; backpropagation with
  momentum SGD; vectorized distance computations; CART split search with
  cumulative sums; bootstrap aggregation with out-of-bag scoring; gradient
  boosting on residuals; PCA via the SVD; Lloyd's algorithm with k-means++
  seeding; DBSCAN by breadth-first expansion of core points.
* **Explicit fitted state.** Everything learned is stored in attributes ending
  in `_` (`coef_`, `tree_`, `components_`, `labels_`, `loss_curve_`, ...).
  Calling `predict` before `fit` raises `ml577.NotFittedError`.
* **Input validation with helpful errors.** Wrong dimensions, NaN or infinite
  values, mismatched lengths, a different number of features at prediction
  time, and invalid hyperparameters raise `ValueError` or `TypeError` with a
  message that names the problem.
* **Reproducibility.** Every stochastic estimator takes `random_state` (an
  integer seed or a `numpy.random.Generator`). An integer seed gives the same
  result on every fit. A `Generator` object is used as is and advances with
  each fit, so refitting with the same object gives a different (but still
  reproducible) result; pass an integer for identical refits.
* **Documentation.** NumPy-style docstrings on every public class and
  function, including the objective being optimized, and type hints
  throughout. Use, e.g., `from ml577.trees import DecisionTreeClassifier`
  followed by `help(DecisionTreeClassifier)`.

Every algorithm subpackage has its own guide: the idea, the objective, the
algorithm step by step, hyperparameters, learned attributes, practical notes
and what the tests check. See
[`linear_models`](src/ml577/linear_models/README.md),
[`neural_networks`](src/ml577/neural_networks/README.md),
[`neighbors`](src/ml577/neighbors/README.md),
[`trees`](src/ml577/trees/README.md),
[`ensembles`](src/ml577/ensembles/README.md),
[`decomposition`](src/ml577/decomposition/README.md) and
[`clustering`](src/ml577/clustering/README.md), and the
[package guide](src/ml577/README.md) for the shared conventions.

Supporting modules: `preprocessing` (scaling, stratified splitting, K-fold
indices), `model_selection` (cross-validation that refits the scaler inside
every fold to avoid leakage, percentile-bootstrap confidence intervals for
test metrics, and train/test and K-fold splits that keep each group, here a
developer, on one side), `pipeline` (`make_pipeline(PCA(k),
KNeighborsClassifier(15))` fits PCA inside each cross-validation fold, as in
notebook 04), and `datasets` (loaders for the committed data and the
feature-engineering function `text_llm_table` used by notebooks 01-05).

## Testing and continuous integration

`uv run pytest` runs the suite in `tests/`:

* **Analytically checkable examples:** exact recovery of a known line,
  two-point hand calculations, hand-computed impurities and split thresholds,
  PCA on points that lie on a line, K-means and DBSCAN hand examples (core,
  border and noise points).
* **Agreement with trusted libraries:** linear regression (with and without a
  ridge penalty), logistic regression, KNN, decision trees, PCA and DBSCAN are
  compared with scikit-learn on the same data. Gradient boosting matches
  scikit-learn's predictions to 1e-10, the random forests reach accuracy and
  R^2 within 0.03 of scikit-learn's, a forest with the randomness switched off
  equals a single tree, and K-means finds the same clusters (adjusted Rand
  index 1).
* **Gradient checks:** logistic-regression gradients and the neural network's
  backpropagation are compared with finite differences, and the network must
  solve XOR.
* **API contract (parametrized over every estimator):** unfitted errors,
  output shapes, wrong feature counts, NaN / 1-D / length errors, determinism
  under a fixed seed, string class labels, probabilities, `get_params` /
  `set_params`. Invalid hyperparameters and labels (NaN, infinite or missing)
  raise a clear error, and a fit of linear or logistic regression, a forest or
  boosting that fails part-way leaves no half-fitted model behind (a previous
  fit is kept).
* **Splitting and pipelines:** grouped splits never put a group on both sides;
  a pipeline gives the same predictions as running its steps by hand.
* **Documentation:** every public class, method and function must have a
  NumPy-style docstring with `Parameters` and `Returns` (or `Yields`) sections
  (`tests/test_docstrings.py`).
* **Data and notebooks:** the committed data files have the documented size,
  unique keys and the SHA-256 hashes recorded in `data/manifest.json`; every notebook is valid, fully executed, free of error
  outputs and imports its algorithms from `ml577`, and together the notebooks
  cover every required algorithm.

GitHub Actions ([`.github/workflows/ci.yml`](.github/workflows/ci.yml)) runs on
every push and pull request, in two jobs:

1. **lint and test** (Linux, macOS and Windows; Python 3.11 and 3.12):
   installs the locked environment from scratch with `uv sync --locked`, then
   runs `ruff check` (package, tests and notebooks), `ruff format --check` and
   `pytest`.
2. **execute notebooks** (Linux, macOS and Windows): runs every notebook from
   top to bottom in a fresh kernel (`scripts/run_notebooks.py`), checks the
   executed notebooks with `tests/test_notebooks.py`, and checks with
   `scripts/check_notebook_outputs.py` that every printed result matches the
   committed notebook, so the numbers quoted in the notebooks and in this
   README cannot drift from what the code produces.

To reproduce the second job locally:

```bash
uv run python scripts/run_notebooks.py
uv run python scripts/check_notebook_outputs.py
```

## Data: source, license, and rebuild

**Source.** [OpenRouter](https://openrouter.ai) is a marketplace that routes API
requests to hundreds of LLMs from many providers. The data come from its
public model catalog (snapshot of 2026-11-23) and its daily usage rankings
(2025-01-01 to 2026-11-22), which had been collected through the OpenRouter
API and organized into panels before this project. The benchmark indices are
Artificial Analysis scores as distributed through the catalog.

**License and citation.** OpenRouter licenses the data returned by its Data
API (daily rankings, benchmarks) under CC BY 4.0: *Source: OpenRouter
(openrouter.ai/rankings), as of 2026-11-23. Licensed under CC BY 4.0.* The
model-catalog fields (prices, context lengths, capabilities, providers) come
from OpenRouter's public catalog API, which that license does not cover; they
are included only to make this course project reproducible. See
[`data/README.md`](data/README.md) for which columns fall under which terms.
Benchmark indices: *Source: Artificial Analysis (artificialanalysis.ai) via
OpenRouter (openrouter.ai/rankings).*

**What is committed** (documented column by column in
[`data/README.md`](data/README.md)):

| File | Rows | Unit |
|---|---|---|
| `openrouter_models.csv` | 743 | one catalog model (45 columns: identity, technical attributes, prices, hosting, benchmarks, per-model usage summaries) |
| `openrouter_market_day.csv` | 689 | one day of market-wide aggregates |
| `source_inventory.csv` | 14 | one table of the source release (unit, key, time span) |
| `manifest.json` | – | SHA-256 hashes and row counts of every input and output |

The columns are copied verbatim from the source release; all feature
engineering happens in `ml577.datasets.text_llm_table` and is explained in
notebook 00. The model-by-day usage panel is deliberately **not**
redistributed: only per-model summaries and market-wide daily aggregates are
included.

**Rebuild.** With a copy of the source release, the data files can be
regenerated (and compared with `manifest.json`) by

```bash
uv run python scripts/build_openrouter_dataset.py --source PATH/TO/panels_2026-11-24
```

The source release itself is not public. Without it, the same kind of data
can be collected again from the OpenRouter endpoints listed in
[`data/README.md`](data/README.md#re-collecting-from-the-openrouter-api), but
the catalog changes every day, so a new collection gives a different snapshot
and will not reproduce the committed files or their hashes. The committed
files are therefore the reference for every result in this repository.

## Main findings

* **Prices (01).** Listing features explain less than half of the variation in
  log output prices (test R^2 at most 0.46). The best model (random forest) has a test RMSE of 0.58 in
  log10 units, i.e. a typical error of a factor of about 3.8: prices are hard to
  predict precisely.
* **Open weights (02).** Open-weight and proprietary models are easy to tell
  apart (test accuracy 0.83-0.92, AUC 0.91-0.98), mainly through prices, the
  number of API parameters and file input. Part of this comes from sibling
  models of the same developer in the training set: when whole developers are
  held out (20 grouped splits), mean accuracy drops to 0.78-0.85, and logistic
  regression (0.846, AUC 0.905) overtakes the random forest (0.810).
* **Adoption (03).** A neural network predicts top-50 membership with about
  83% accuracy (AUC 0.85), but no better than logistic regression; several
  strong predictors are partly consequences of adoption. Trained on older
  models and tested on the 67 newest, both models still rank well (AUC
  0.89-0.91; 0.85-0.90 with other cutoffs up to 90 days) but over-predict
  adoption, and without provider counts and model
  age the AUC drops to about 0.75-0.80.
* **Benchmarks (04).** Seven Artificial Analysis indices are almost
  one-dimensional: one component explains 97% of their variance.
* **Segments (05).** K-means finds three stable segments (premium proprietary,
  widely hosted open, older models with shorter context windows); DBSCAN
  shows that the market is one continuous cloud with 47 outliers.

## Ethics, privacy and licensing

* **No personal data.** The units of analysis are AI models and their
  developers; usage is aggregated token counts per model and day. The
  committed files contain no end-user, prompt or account information. Some
  developer names are public handles of individual model publishers; they are
  used only as published on OpenRouter and analyzed in aggregate.
* **License and attribution.** OpenRouter's ranking and benchmark data (Data
  API) are CC BY 4.0 and cited in every notebook and in `data/README.md`;
  benchmark indices are attributed to Artificial Analysis. The model-catalog
  fields are not under that license and are included only for this
  non-commercial course project. The model-by-day ranking panel is not redistributed,
  because the daily rankings must not be re-offered as a free competing API.
* **Representativeness.** The rankings cover only traffic routed through
  OpenRouter, so "top 50 on OpenRouter" is not the same as "most used LLM"
  overall.
* **Responsible interpretation.** The results describe associations in a
  market snapshot. They are not a quality ranking of vendors or models, and
  should not be used as one.

## Known limitations

* **Snapshot features, historical outcomes.** Catalog attributes are measured
  on 2026-11-23, while usage covers the previous 23 months; some attributes
  (prices, provider counts) react to popularity, so the analyses describe
  associations, not causal effects or forecasts.
* **Survivorship.** Models that left the catalog before the snapshot are not in
  the cross-section.
* **Small samples.** 327 paid text models for the supervised tasks and 57
  models with complete benchmark scores; test sets of about 65 models give wide
  confidence intervals, which the notebooks report.
* **Clustered observations.** Many models come from the same developer and
  share pricing policies, so observations are not independent. Notebook 02
  measures the effect by holding out whole developers (section 10); the other
  notebooks do not hold out developers, so their test scores may be optimistic
  for models from developers not in the data.
* **Scale of the implementations.** The library favours clarity over speed
  (full pairwise distance matrices in KNN and DBSCAN, node-by-node tree
  building in Python loops); it is meant for data sets of up to a few thousand rows.

## License

Code: MIT (see [`LICENSE`](LICENSE)). Data: OpenRouter; the Data API part
(rankings, benchmarks) is CC BY 4.0 and the catalog fields are not openly
licensed. See [`data/README.md`](data/README.md).
