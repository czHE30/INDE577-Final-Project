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
preprocessing
    :class:`StandardScaler`, :func:`train_test_split`.
"""

from ._validation import NotFittedError

__version__ = "1.0.0"
__all__ = ["NotFittedError", "__version__"]
