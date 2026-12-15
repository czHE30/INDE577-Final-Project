"""Chain preprocessing steps and a final estimator into one estimator.

A :class:`Pipeline` is useful whenever a preprocessing step learns something
from the data (a scaler's means, PCA's components). Inside cross-validation the
whole chain must be refitted on each fold's training rows only; wrapping the
steps in one estimator makes that automatic, because
:func:`ml577.model_selection.cross_val_score` calls ``fit`` on the pipeline
once per fold.
"""

from __future__ import annotations

import copy
from collections import Counter

import numpy as np

from ._validation import ArrayLike, check_array, check_is_fitted, check_n_features
from .base import BaseEstimator

__all__ = ["Pipeline", "make_pipeline"]


def _fresh_copy(estimator: object) -> object:
    """Return a copy of ``estimator`` to fit, leaving the original untouched.

    Estimators with a working ``get_params`` are rebuilt from their
    hyperparameters (an unfitted copy); anything else, such as a class without
    constructor arguments, is deep-copied.
    """
    try:
        return type(estimator)(**estimator.get_params())
    except (AttributeError, TypeError):
        return copy.deepcopy(estimator)


class Pipeline(BaseEstimator):
    """A sequence of transformers followed by a final estimator.

    ``fit`` fits every step in order: each intermediate step is fitted on the
    output of the previous one and then transforms it, and the last step is
    fitted on the fully transformed data. ``predict``, ``predict_proba``,
    ``score`` and ``transform`` pass new data through the fitted
    intermediate steps (``transform`` only, never ``fit``) before calling the
    last step, so preprocessing statistics always come from the training data.

    Parameters
    ----------
    steps : list of (str, estimator) tuples
        The steps in order. Names must be unique non-empty strings. Every step
        except the last needs ``fit`` and ``transform`` methods; the last step
        needs ``fit``.

    Attributes
    ----------
    steps_ : list of (str, estimator) tuples
        Fitted copies of the steps. The estimators passed in ``steps`` are not
        modified: each one is copied with its hyperparameters before fitting.
    named_steps_ : dict
        The fitted steps by name.
    n_features_in_ : int
        Number of features seen during ``fit``.
    classes_ : numpy.ndarray
        Class labels of the final step, if it is a classifier.

    Notes
    -----
    ``get_params`` returns the single hyperparameter ``steps``; the
    hyperparameters of an individual step are changed by passing a new
    ``steps`` list (nested ``name__param`` names are not supported). An
    unfitted copy with the same steps is ``Pipeline(**pipe.get_params())``.

    Examples
    --------
    >>> import numpy as np
    >>> from ml577.decomposition import PCA
    >>> from ml577.neighbors import KNeighborsClassifier
    >>> from ml577.pipeline import make_pipeline
    >>> X = np.array([[0.0, 0.1], [0.2, 0.0], [1.0, 1.1], [1.2, 0.9]])
    >>> y = np.array([0, 0, 1, 1])
    >>> pipe = make_pipeline(PCA(1), KNeighborsClassifier(1)).fit(X, y)
    >>> pipe.predict([[1.1, 1.0]]).tolist()
    [1]
    """

    def __init__(self, steps: list[tuple[str, object]]) -> None:
        self.steps = steps

    def _validate_steps(self) -> list[tuple[str, object]]:
        """Check the ``steps`` hyperparameter and return it as a list."""
        if not isinstance(self.steps, (list, tuple)):
            raise TypeError(
                "steps must be a list of (name, estimator) tuples; "
                f"got {type(self.steps).__name__}."
            )
        if len(self.steps) == 0:
            raise ValueError("steps must contain at least one (name, estimator).")
        for item in self.steps:
            if not isinstance(item, tuple) or len(item) != 2:
                raise TypeError(
                    f"Each step must be a (name, estimator) tuple; got {item!r}."
                )
            name, _ = item
            if not isinstance(name, str) or not name:
                raise TypeError(f"Step names must be non-empty strings; got {name!r}.")
        names = [name for name, _ in self.steps]
        duplicates = sorted(n for n, count in Counter(names).items() if count > 1)
        if duplicates:
            raise ValueError(f"Step names must be unique; repeated: {duplicates}.")
        for name, est in self.steps[:-1]:
            if not (hasattr(est, "fit") and hasattr(est, "transform")):
                raise TypeError(
                    f"Intermediate step {name!r} must have 'fit' and 'transform' "
                    f"methods; got {type(est).__name__}."
                )
        last_name, last = self.steps[-1]
        if not hasattr(last, "fit"):
            raise TypeError(
                f"Final step {last_name!r} must have a 'fit' method; "
                f"got {type(last).__name__}."
            )
        return list(self.steps)

    def fit(self, X: ArrayLike, y: ArrayLike | None = None) -> Pipeline:
        """Fit every step in order on the training data.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Training data.
        y : array-like of shape (n_samples,), optional
            Target passed to every step's ``fit`` (transformers ignore it);
            needed when the last step is a supervised estimator.

        Returns
        -------
        self : Pipeline
            The fitted pipeline.

        Raises
        ------
        TypeError
            If ``steps`` is not a list of (name, estimator) tuples, or a step
            lacks a required method.
        ValueError
            If ``steps`` is empty or has repeated names, or ``X`` is invalid.
        """
        steps = self._validate_steps()
        X = check_array(X)
        fitted = []
        Xt = X
        for name, est in steps[:-1]:
            step = _fresh_copy(est)
            # fit then transform (not fit_transform) so that the training data
            # follow exactly the same path as new data in predict.
            step.fit(Xt, y)
            Xt = step.transform(Xt)
            fitted.append((name, step))
        last_name, last = steps[-1]
        final = _fresh_copy(last)
        if y is None:
            final.fit(Xt)
        else:
            final.fit(Xt, y)
        fitted.append((last_name, final))
        self.steps_ = fitted
        self.named_steps_ = dict(fitted)
        self.n_features_in_ = X.shape[1]
        if hasattr(final, "classes_"):
            self.classes_ = final.classes_
        elif hasattr(self, "classes_"):
            del self.classes_  # left over from an earlier fit with a classifier
        return self

    def _final(self, method: str) -> object:
        """Return the fitted final step after checking it has ``method``."""
        check_is_fitted(self, "steps_")
        name, final = self.steps_[-1]
        if not hasattr(final, method):
            raise AttributeError(
                f"The final step {name!r} ({type(final).__name__}) has no "
                f"{method!r} method."
            )
        return final

    def _transform_before_final(self, X: ArrayLike) -> np.ndarray:
        """Validate ``X`` and pass it through every fitted step except the last."""
        check_is_fitted(self, "steps_")
        Xt = check_array(X)
        check_n_features(self, Xt)
        for _, step in self.steps_[:-1]:
            Xt = step.transform(Xt)
        return Xt

    def predict(self, X: ArrayLike) -> np.ndarray:
        """Transform ``X`` with the fitted steps and predict with the last one.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)

        Returns
        -------
        numpy.ndarray of shape (n_samples,)
            Predictions of the final step.

        Raises
        ------
        NotFittedError
            If the pipeline has not been fitted.
        """
        final = self._final("predict")
        return final.predict(self._transform_before_final(X))

    def predict_proba(self, X: ArrayLike) -> np.ndarray:
        """Class probabilities of the final step (it must be a classifier).

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)

        Returns
        -------
        numpy.ndarray of shape (n_samples, n_classes)
            Columns follow ``classes_``.
        """
        final = self._final("predict_proba")
        return final.predict_proba(self._transform_before_final(X))

    def score(self, X: ArrayLike, y: ArrayLike) -> float:
        """Score of the final step on the transformed data.

        This is accuracy for a classifier and R^2 for a regressor, as defined
        by the final step's own ``score`` method.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
        y : array-like of shape (n_samples,)

        Returns
        -------
        float
        """
        final = self._final("score")
        return float(final.score(self._transform_before_final(X), y))

    def transform(self, X: ArrayLike) -> np.ndarray:
        """Pass ``X`` through every step; all steps must be transformers.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)

        Returns
        -------
        numpy.ndarray
            Output of the last step's ``transform``.
        """
        final = self._final("transform")
        return final.transform(self._transform_before_final(X))

    def fit_transform(self, X: ArrayLike, y: ArrayLike | None = None) -> np.ndarray:
        """Fit the pipeline and return the transformed training data.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Training data.
        y : array-like of shape (n_samples,), optional
            Target passed to every step's ``fit``.

        Returns
        -------
        numpy.ndarray of shape (n_samples, n_output_features)
            ``X`` passed through every fitted step, including the last one,
            which must therefore have a ``transform`` method.

        Raises
        ------
        TypeError
            If ``steps`` is invalid.
        ValueError
            If ``steps`` is empty or has repeated names, or ``X`` is invalid.
        AttributeError
            If the last step has no ``transform`` method.
        """
        return self.fit(X, y).transform(X)


def make_pipeline(*estimators: object) -> Pipeline:
    """Build a :class:`Pipeline` whose step names come from the class names.

    Each step is named after its class in lower case (``StandardScaler`` ->
    ``"standardscaler"``); repeated classes get suffixes ``-1``, ``-2``, ...

    Parameters
    ----------
    *estimators : estimator
        The steps in order; the same requirements as for :class:`Pipeline`.

    Returns
    -------
    Pipeline
        An unfitted pipeline.

    Raises
    ------
    ValueError
        If no estimator is given.
    """
    if not estimators:
        raise ValueError("make_pipeline needs at least one estimator.")
    names = [type(est).__name__.lower() for est in estimators]
    counts = Counter(names)
    seen: Counter[str] = Counter()
    unique = []
    for name in names:
        if counts[name] > 1:
            seen[name] += 1
            name = f"{name}-{seen[name]}"
        unique.append(name)
    return Pipeline(list(zip(unique, estimators, strict=True)))
