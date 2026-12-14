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

import numpy as np

from ._validation import ArrayLike

__all__ = ["BaseEstimator", "RegressorMixin", "ClassifierMixin"]


class BaseEstimator:
    """Provide ``get_params`` and a readable ``repr`` from ``__init__`` arguments."""

    @classmethod
    def _param_names(cls) -> list[str]:
        signature = inspect.signature(cls.__init__)
        return [
            name
            for name, p in signature.parameters.items()
            if name != "self" and p.kind != p.VAR_KEYWORD
        ]

    def get_params(self) -> dict:
        """Return the estimator's hyperparameters as a dictionary.

        Returns
        -------
        dict
            Mapping from hyperparameter name to value.
        """
        return {name: getattr(self, name) for name in self._param_names()}

    def set_params(self, **params) -> BaseEstimator:
        """Set hyperparameters and return ``self``.

        Raises
        ------
        ValueError
            If a name is not a hyperparameter of this estimator.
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
        """Return the coefficient of determination R^2 on ``(X, y)``.

        R^2 = 1 - sum((y - y_hat)^2) / sum((y - mean(y))^2).
        """
        y = np.asarray(y, dtype=float)
        y_hat = self.predict(X)
        ss_res = np.sum((y - y_hat) ** 2)
        ss_tot = np.sum((y - y.mean()) ** 2)
        return float(1.0 - ss_res / ss_tot) if ss_tot > 0 else 0.0


class ClassifierMixin:
    """Add an accuracy ``score`` method to classifiers."""

    def score(self, X: ArrayLike, y: ArrayLike) -> float:
        """Return the mean accuracy of ``predict(X)`` against ``y``."""
        return float(np.mean(self.predict(X) == np.asarray(y)))
