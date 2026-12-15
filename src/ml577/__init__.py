"""ml577: machine-learning algorithms implemented from first principles with NumPy.

Subpackages
-----------
linear_models
    :class:`LinearRegression`, :class:`LogisticRegression`.
neural_networks
    :class:`MLPClassifier`.
neighbors
    :class:`KNeighborsClassifier`, :class:`KNeighborsRegressor`.
trees
    :class:`DecisionTreeClassifier`, :class:`DecisionTreeRegressor`.
ensembles
    :class:`RandomForestClassifier`, :class:`RandomForestRegressor`,
    :class:`GradientBoostingRegressor`.
decomposition
    :class:`PCA`.
clustering
    :class:`KMeans`, :class:`DBSCAN`.

Supporting modules
------------------
preprocessing
    :class:`StandardScaler`, :func:`train_test_split`, :func:`kfold_indices`.
model_selection
    :func:`cross_val_score`, :func:`bootstrap_ci`,
    :func:`group_train_test_split`, :func:`group_kfold_indices`.
pipeline
    :class:`Pipeline`, :func:`make_pipeline`.
datasets
    Loaders and feature engineering for the committed OpenRouter data.
"""

from ._validation import NotFittedError

__version__ = "1.0.0"
__all__ = ["NotFittedError", "__version__"]
