"""Input validation and fitted-state helpers shared by every estimator."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TypeAlias

import numpy as np
import numpy.typing as npt

#: Anything NumPy can turn into an array (lists, tuples, arrays, DataFrames).
ArrayLike: TypeAlias = npt.ArrayLike
#: Accepted values for ``random_state``: ``None``, an integer seed or a Generator.
SeedLike: TypeAlias = int | np.random.Generator | None

__all__ = [
    "ArrayLike",
    "SeedLike",
    "NotFittedError",
    "check_array",
    "check_X_y",
    "check_is_fitted",
    "check_n_features",
    "check_random_state",
    "check_positive_int",
    "check_positive_float",
    "check_real",
    "check_bool",
]


class NotFittedError(RuntimeError):
    """Raised when ``predict``-style methods are called before ``fit``."""


def check_array(X: ArrayLike, *, name: str = "X", ensure_2d: bool = True) -> np.ndarray:
    """Convert ``X`` to a finite float array and validate its shape.

    Parameters
    ----------
    X : array-like
        Input data.
    name : str, default="X"
        Name used in error messages.
    ensure_2d : bool, default=True
        If True, ``X`` must be two-dimensional with at least one row and one
        column.

    Returns
    -------
    numpy.ndarray of dtype float64
        ``X`` as a float64 array (no copy when ``X`` already is one); shape
        (n_samples, n_features) when ``ensure_2d`` is True.

    Raises
    ------
    TypeError
        If ``X`` cannot be converted to a numeric array.
    ValueError
        If ``X`` has the wrong number of dimensions, is empty, or contains
        NaN or infinite values.
    """
    try:
        arr = np.asarray(X, dtype=float)
    except (TypeError, ValueError) as exc:
        raise TypeError(f"{name} must be numeric array-like; got {type(X)!r}.") from exc
    if ensure_2d:
        if arr.ndim != 2:
            raise ValueError(
                f"{name} must be 2-dimensional (n_samples, n_features); "
                f"got shape {arr.shape}. Reshape a single feature with "
                "X.reshape(-1, 1)."
            )
        if arr.shape[0] == 0 or arr.shape[1] == 0:
            raise ValueError(f"{name} must be non-empty; got shape {arr.shape}.")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} contains NaN or infinite values.")
    return arr


def check_X_y(
    X: ArrayLike, y: ArrayLike, *, y_numeric: bool = True
) -> tuple[np.ndarray, np.ndarray]:
    """Validate a feature matrix and a target vector together.

    Parameters
    ----------
    X : array-like of shape (n_samples, n_features)
        Feature matrix.
    y : array-like of shape (n_samples,)
        Target vector.
    y_numeric : bool, default=True
        If True, ``y`` is converted to float and must be finite. If False,
        ``y`` is kept as given (class labels may be strings or integers).

    Returns
    -------
    X : numpy.ndarray of shape (n_samples, n_features)
        ``X`` as a finite float64 array.
    y : numpy.ndarray of shape (n_samples,)
        ``y`` as a float64 array if ``y_numeric`` is True, otherwise as given.
        A column vector of shape (n_samples, 1) is flattened.

    Raises
    ------
    TypeError
        If ``X`` (or a numeric ``y``) cannot be converted to a numeric array.
    ValueError
        If ``X`` is not a finite non-empty 2-D array, ``y`` is not
        one-dimensional, the numbers of samples differ, or a numeric ``y``
        contains NaN or infinite values.
    """
    X = check_array(X)
    y_arr = np.asarray(y)
    if y_arr.ndim == 2 and y_arr.shape[1] == 1:
        y_arr = y_arr.ravel()
    if y_arr.ndim != 1:
        raise ValueError(f"y must be 1-dimensional; got shape {y_arr.shape}.")
    if y_arr.shape[0] != X.shape[0]:
        raise ValueError(
            f"X and y have inconsistent numbers of samples: "
            f"{X.shape[0]} != {y_arr.shape[0]}."
        )
    if y_numeric:
        y_arr = check_array(y_arr, name="y", ensure_2d=False)
    else:
        _check_labels(y_arr)
    return X, y_arr


def _check_labels(y: np.ndarray) -> None:
    """Reject missing values (NaN, infinity or None) in a class-label vector."""
    if y.dtype.kind == "f":
        if not np.all(np.isfinite(y)):
            raise ValueError(
                "y contains NaN or infinite values; class labels must be set."
            )
    elif y.dtype.kind == "O":
        for value in y:
            if value is None:
                raise ValueError("y contains None; class labels must be set.")
            if isinstance(value, (float, np.floating)) and not np.isfinite(value):
                raise ValueError(
                    "y contains NaN or infinite values; class labels must be set."
                )


def check_is_fitted(estimator: object, attributes: str | Sequence[str]) -> None:
    """Raise :class:`NotFittedError` unless all fitted attributes exist.

    Parameters
    ----------
    estimator : object
        The estimator to inspect.
    attributes : str or sequence of str
        Names of attributes that are set by ``fit`` (by convention they end
        with an underscore).

    Raises
    ------
    NotFittedError
        If any of the attributes is missing.
    """
    if isinstance(attributes, str):
        attributes = [attributes]
    if not all(hasattr(estimator, attr) for attr in attributes):
        raise NotFittedError(
            f"This {type(estimator).__name__} instance is not fitted yet. "
            "Call 'fit' with appropriate arguments before using this method."
        )


def check_n_features(estimator: object, X: np.ndarray) -> None:
    """Check that ``X`` has the number of columns seen during ``fit``.

    Parameters
    ----------
    estimator : object
        A fitted estimator with an ``n_features_in_`` attribute.
    X : numpy.ndarray of shape (n_samples, n_features)
        Validated two-dimensional input (for example from :func:`check_array`).

    Raises
    ------
    ValueError
        If ``X.shape[1]`` differs from ``estimator.n_features_in_``.
    """
    if X.shape[1] != estimator.n_features_in_:
        raise ValueError(
            f"X has {X.shape[1]} features, but {type(estimator).__name__} "
            f"was fitted with {estimator.n_features_in_} features."
        )


def check_random_state(seed: SeedLike) -> np.random.Generator:
    """Turn ``seed`` into a :class:`numpy.random.Generator`.

    Parameters
    ----------
    seed : None, int or numpy.random.Generator
        ``None`` gives fresh entropy, an ``int`` gives a reproducible
        generator, and an existing generator is returned unchanged.

    Returns
    -------
    numpy.random.Generator
        A new generator for ``None`` or an integer, otherwise ``seed`` itself.

    Raises
    ------
    TypeError
        If ``seed`` is not ``None``, an integer or a ``numpy.random.Generator``.
    """
    if seed is None or isinstance(seed, (int, np.integer)):
        return np.random.default_rng(seed)
    if isinstance(seed, np.random.Generator):
        return seed
    raise TypeError(
        f"random_state must be None, an int, or a numpy Generator; got {seed!r}."
    )


def check_positive_int(value: object, name: str, *, minimum: int = 1) -> int:
    """Validate that ``value`` is an integer greater than or equal to ``minimum``.

    Parameters
    ----------
    value : object
        The value to check. Booleans are rejected even though ``bool`` is a
        subclass of ``int``.
    name : str
        Name used in error messages.
    minimum : int, default=1
        Smallest allowed value.

    Returns
    -------
    int
        ``value`` as a Python ``int``.

    Raises
    ------
    TypeError
        If ``value`` is not an integer (Python or NumPy), or is a boolean.
    ValueError
        If ``value`` is smaller than ``minimum``.
    """
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise TypeError(f"{name} must be an integer; got {value!r}.")
    if value < minimum:
        raise ValueError(f"{name} must be >= {minimum}; got {value}.")
    return int(value)


def check_positive_float(
    value: object, name: str, *, allow_zero: bool = False
) -> float:
    """Validate that ``value`` is a positive (or non-negative) real number.

    Parameters
    ----------
    value : object
        The value to check. Booleans are rejected.
    name : str
        Name used in error messages.
    allow_zero : bool, default=False
        If True, zero is accepted (``value >= 0``); otherwise ``value > 0``
        is required.

    Returns
    -------
    float
        ``value`` as a Python ``float``.

    Raises
    ------
    TypeError
        If ``value`` is not a real number (int, float or NumPy number), or is
        a boolean.
    ValueError
        If ``value`` is NaN, infinite, negative, or zero while ``allow_zero``
        is False.
    """
    if isinstance(value, bool) or not isinstance(value, (int, float, np.number)):
        raise TypeError(f"{name} must be a real number; got {value!r}.")
    value = float(value)
    if not np.isfinite(value) or value < 0 or (value == 0 and not allow_zero):
        bound = ">= 0" if allow_zero else "> 0"
        raise ValueError(f"{name} must be finite and {bound}; got {value}.")
    return value


def check_real(
    value: object,
    name: str,
    *,
    low: float | None = None,
    high: float | None = None,
    low_inclusive: bool = True,
    high_inclusive: bool = True,
) -> float:
    """Validate that ``value`` is a finite real number inside an interval.

    Parameters
    ----------
    value : object
        The value to check. ``bool`` is rejected even though it is an ``int``.
    name : str
        Parameter name used in error messages.
    low, high : float or None, default=None
        Interval bounds; ``None`` means unbounded on that side.
    low_inclusive, high_inclusive : bool, default=True
        Whether each bound itself is allowed.

    Returns
    -------
    float

    Raises
    ------
    TypeError
        If ``value`` is not a real number.
    ValueError
        If ``value`` is NaN, infinite, or outside the interval.
    """
    if isinstance(value, (bool, np.bool_)) or not isinstance(
        value, (int, float, np.integer, np.floating)
    ):
        raise TypeError(f"{name} must be a real number; got {value!r}.")
    number = float(value)
    too_low = low is not None and (number < low if low_inclusive else number <= low)
    too_high = high is not None and (
        number > high if high_inclusive else number >= high
    )
    if not np.isfinite(number) or too_low or too_high:
        if low is not None and high is not None:
            left = "[" if low_inclusive else "("
            right = "]" if high_inclusive else ")"
            bound = f"in {left}{low:g}, {high:g}{right}"
        elif low is not None:
            bound = f"{'>=' if low_inclusive else '>'} {low:g}"
        elif high is not None:
            bound = f"{'<=' if high_inclusive else '<'} {high:g}"
        else:
            bound = "finite"
        raise ValueError(f"{name} must be a real number {bound}; got {value!r}.")
    return number


def check_bool(value: object, name: str) -> bool:
    """Validate that ``value`` is ``True`` or ``False``.

    Parameters
    ----------
    value : object
        The value to check; Python ``bool`` and ``numpy.bool_`` are accepted.
    name : str
        Parameter name used in the error message.

    Returns
    -------
    bool
        ``value`` as a Python ``bool``.

    Raises
    ------
    TypeError
        If ``value`` is not a boolean (for example the string ``"yes"`` or the
        integer ``1``).
    """
    if not isinstance(value, (bool, np.bool_)):
        raise TypeError(f"{name} must be True or False; got {value!r}.")
    return bool(value)
