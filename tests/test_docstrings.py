"""Check that the public API has NumPy-style docstrings.

Every public function, and every public method of every public class, that
is defined in ``ml577`` must have a docstring with

* a ``Parameters`` section naming each argument (except ``self``), when the
  callable takes arguments;
* a ``Returns`` section (``Yields`` for generators), unless the return
  annotation is ``None``; methods that return ``self`` (``fit``,
  ``set_params``) must say so in that section.
"""

from __future__ import annotations

import importlib
import inspect
import re
from collections.abc import Callable

import pytest

MODULES = [
    "ml577",
    "ml577.base",
    "ml577._validation",
    "ml577.linear_models",
    "ml577.neural_networks",
    "ml577.neighbors",
    "ml577.trees",
    "ml577.ensembles",
    "ml577.decomposition",
    "ml577.clustering",
    "ml577.preprocessing",
    "ml577.model_selection",
    "ml577.pipeline",
    "ml577.datasets",
]

SECTION_HEADER = re.compile(r"^\s*(\w+)\n\s*-{3,}\s*$", re.M)


def _public_callables() -> list[tuple[str, Callable, type | None]]:
    """Collect ``(name, function, owner_class)`` for the public API."""
    found: dict[int, tuple[str, Callable, type | None]] = {}
    for mod_name in MODULES:
        module = importlib.import_module(mod_name)
        for name in module.__all__:
            obj = getattr(module, name)
            if inspect.isfunction(obj) and obj.__module__.startswith("ml577"):
                found.setdefault(id(obj), (f"{obj.__module__}.{name}", obj, None))
            elif inspect.isclass(obj) and obj.__module__.startswith("ml577"):
                for attr, func in inspect.getmembers(obj, inspect.isfunction):
                    if attr.startswith("_") or not func.__module__.startswith("ml577"):
                        continue
                    key = id(func)
                    if key not in found:
                        owner = next(c for c in obj.__mro__ if attr in vars(c))
                        found[key] = (f"{owner.__name__}.{attr}", func, owner)
    return sorted(found.values(), key=lambda item: item[0])


CALLABLES = _public_callables()


def _sections(doc: str) -> dict[str, str]:
    """Split a NumPy-style docstring into ``{section title: body}``."""
    headers = list(SECTION_HEADER.finditer(doc))
    out = {}
    for i, match in enumerate(headers):
        end = headers[i + 1].start() if i + 1 < len(headers) else len(doc)
        out[match.group(1)] = doc[match.end() : end]
    return out


def _documented(name: str, section: str) -> bool:
    """True if ``name`` starts a parameter line (``x : ...`` or ``a, x : ...``)."""
    pattern = rf"^\s*(?:\*{{0,2}}\w+\s*,\s*)*\*{{0,2}}{re.escape(name)}\s*(?:,|:|$)"
    return re.search(pattern, section, re.M) is not None


def test_public_api_was_found():
    names = {name for name, _, _ in CALLABLES}
    assert len(CALLABLES) > 40
    for expected in (
        "LogisticRegression.predict_proba",
        "KMeans.transform",
        "PCA.inverse_transform",
        "BaseEstimator.set_params",
        "RegressorMixin.score",
        "ml577._validation.check_n_features",
        "ml577.model_selection.cross_val_score",
        "ml577.datasets.openrouter.load_openrouter_market_day",
    ):
        assert expected in names


@pytest.mark.parametrize(
    ("name", "func", "owner"), CALLABLES, ids=[c[0] for c in CALLABLES]
)
def test_numpy_style_docstring(name, func, owner):
    doc = inspect.getdoc(func)
    assert doc, f"{name} has no docstring"
    summary = doc.splitlines()[0]
    assert summary.strip(), f"{name}: the first line should be a summary"
    sections = _sections(doc)
    signature = inspect.signature(func)

    params = [p for p in signature.parameters if p != "self"]
    if params:
        assert "Parameters" in sections, f"{name}: missing Parameters section"
        for param in params:
            assert _documented(param, sections["Parameters"]), (
                f"{name}: parameter {param!r} is not documented"
            )

    returns = signature.return_annotation
    if inspect.isgeneratorfunction(func):
        assert "Yields" in sections, f"{name}: generator without Yields section"
    elif returns not in (None, "None"):
        assert "Returns" in sections, f"{name}: missing Returns section"
        if owner is not None and returns in ("Self", owner.__name__):
            assert "self" in sections["Returns"], (
                f"{name} returns self; its Returns section should say so"
            )
