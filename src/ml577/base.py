"""Small base classes that give every estimator a common, documented API.

Every estimator in :mod:`ml577` follows the same contract:

* hyperparameters are set in ``__init__`` and stored unchanged;
* ``fit(X, y)`` validates inputs, learns parameters, stores them in attributes
  whose names end with an underscore (``coef_``, ``tree_``, ``labels_``), and
  returns ``self``;
* ``predict`` / ``transform`` raise :class:`ml577.NotFittedError` if called
  before ``fit``.
"""

from __future__ import annotations

import inspect
from typing import Any, Self

import numpy as np

from ._validation import ArrayLike, check_X_y

__all__ = ["BaseEstimator", "RegressorMixin", "ClassifierMixin"]


class BaseEstimator:
    """Provide ``get_params`` and a readable ``repr`` from ``__init__`` arguments."""

    @classmethod
    def _param_names(cls) -> list[str]:
        signature = inspect.signature(cls.__init__)
        return [
            name
            for name, p in signature.parameters.items()
            if name != "self" and p.kind not in (p.VAR_KEYWORD, p.VAR_POSITIONAL)
        ]

    def get_params(self) -> dict[str, Any]:
        """Return the estimator's hyperparameters as a dictionary.

        The names are the arguments of ``__init__``; the values are read from
        the attributes of the same name, so they reflect any later
        :meth:`set_params` call.

        Returns
        -------
        dict of str to object
            Mapping from hyperparameter name to its current value.
        """
        return {name: getattr(self, name) for name in self._param_names()}

    def set_params(self, **params: Any) -> Self:
        """Set hyperparameters and return ``self``.

        Values are stored unchanged; they are validated the next time
        ``fit`` is called. Fitted attributes are not reset.

        Parameters
        ----------
        **params
            Hyperparameter names (arguments of ``__init__``) and new values.

        Returns
        -------
        self : BaseEstimator
            The same estimator, with the new values set.

        Raises
        ------
        ValueError
            If a name is not a hyperparameter of this estimator. Names before
            the invalid one have already been set when the error is raised.
        """
        valid = set(self._param_names())
        for key, value in params.items():
            if key not in valid:
                raise ValueError(
                    f"Invalid parameter {key!r} for {type(self).__name__}. "
                    f"Valid parameters: {sorted(valid)}."
                )
            setattr(self, key, value)
        return self

    def __repr__(self) -> str:
        args = ", ".join(f"{k}={v!r}" for k, v in self.get_params().items())
        return f"{type(self).__name__}({args})"


class RegressorMixin:
    """Add an R^2 ``score`` method to regressors."""

    def score(self, X: ArrayLike, y: ArrayLike) -> float:
        r"""Return the coefficient of determination R^2 on ``(X, y)``.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Test features, passed to ``predict``.
        y : array-like of shape (n_samples,) or (n_samples, 1)
            True targets.

        Returns
        -------
        float
            R^2 of ``predict(X)`` against ``y``; 1.0 is a perfect fit and
            0.0 matches always predicting the mean of ``y``.

        Raises
        ------
        NotFittedError
            If the estimator has not been fitted (raised by ``predict``).
        ValueError
            If ``y`` is not one-dimensional (a column vector is flattened),
            its length differs from the number of rows of ``X``, or it
            contains missing values.

        Notes
        -----
        .. math::

            R^2 = 1 - \frac{\sum_i (y_i - \hat y_i)^2}{\sum_i (y_i - \bar y)^2}.

        If ``y`` is constant (zero total sum of squares) the score is
        defined as 0.0.
        """
        y_hat = self.predict(X)
        # Same rules as fit: a column vector is flattened, lengths must match.
        _, y = check_X_y(X, y)
        ss_res = np.sum((y - y_hat) ** 2)
        ss_tot = np.sum((y - y.mean()) ** 2)
        return float(1.0 - ss_res / ss_tot) if ss_tot > 0 else 0.0


class ClassifierMixin:
    """Add an accuracy ``score`` method to classifiers."""

    def score(self, X: ArrayLike, y: ArrayLike) -> float:
        """Return the mean accuracy of ``predict(X)`` against ``y``.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Test features, passed to ``predict``.
        y : array-like of shape (n_samples,) or (n_samples, 1)
            True class labels.

        Returns
        -------
        float
            Fraction of rows where the predicted label equals ``y``, in
            [0, 1].

        Raises
        ------
        NotFittedError
            If the estimator has not been fitted (raised by ``predict``).
        ValueError
            If ``y`` is not one-dimensional (a column vector is flattened),
            its length differs from the number of rows of ``X``, or it
            contains missing values.
        """
        y_hat = self.predict(X)
        # Same rules as fit: a column vector is flattened, lengths must match.
        _, y = check_X_y(X, y, y_numeric=False)
        return float(np.mean(y_hat == y))
