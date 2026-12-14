"""Structure checks for the applied notebooks in ``examples/``.

These tests do not re-run the notebooks (CI does that in a separate job with
``scripts/run_notebooks.py``); they check that the committed notebooks are
valid, fully executed, free of errors, import their models from ``ml577``, and
together cover every required algorithm.
"""

from __future__ import annotations

import ast
import re
from pathlib import Path

import nbformat
import pytest

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"
NOTEBOOKS = sorted(EXAMPLES.glob("*.ipynb"))

#: Required algorithm -> class names that count as using it.
REQUIRED = {
    "linear regression": {"LinearRegression"},
    "logistic regression": {"LogisticRegression"},
    "neural network": {"MLPClassifier"},
    "k-nearest neighbors": {"KNeighborsClassifier", "KNeighborsRegressor"},
    "decision trees": {"DecisionTreeClassifier", "DecisionTreeRegressor"},
    "random forest": {"RandomForestClassifier", "RandomForestRegressor"},
    "another ensemble": {"GradientBoostingRegressor"},
    "PCA": {"PCA"},
    "K-means": {"KMeans"},
    "DBSCAN": {"DBSCAN"},
}


def _code(nb) -> str:
    return "\n".join(c.source for c in nb.cells if c.cell_type == "code")


def _imports(nb) -> list[tuple[str, str]]:
    """``(module, name)`` for every ``from module import name`` in a notebook."""
    found = []
    for node in ast.walk(ast.parse(_code(nb))):
        if isinstance(node, ast.ImportFrom) and node.module:
            found += [(node.module, alias.name) for alias in node.names]
    return found


def test_there_are_notebooks():
    assert len(NOTEBOOKS) >= 5


@pytest.mark.parametrize("path", NOTEBOOKS, ids=lambda p: p.name)
def test_notebook_is_valid_executed_and_error_free(path):
    nb = nbformat.read(path, as_version=4)
    nbformat.validate(nb)
    code_cells = [c for c in nb.cells if c.cell_type == "code"]
    assert code_cells, "notebook has no code"
    counts = [c.execution_count for c in code_cells]
    assert None not in counts, "some code cells were never executed"
    assert counts == sorted(counts), "cells were not run top to bottom"
    for cell in code_cells:
        for out in cell.outputs:
            assert out.output_type != "error", f"error output: {out.get('ename')}"


@pytest.mark.parametrize("path", NOTEBOOKS, ids=lambda p: p.name)
def test_notebook_starts_with_a_question_and_ends_with_a_conclusion(path):
    nb = nbformat.read(path, as_version=4)
    markdown = [c.source for c in nb.cells if c.cell_type == "markdown"]
    assert markdown[0].lstrip().startswith("# "), "first cell should be a title"
    text = "\n".join(markdown).lower()
    assert "source: openrouter" in text, "data source must be cited"
    # Every notebook, the data tour included, ends with a limitations section
    # and a conclusion, each under its own level-2 heading.
    headings = [
        line.lower()
        for cell in markdown
        for line in cell.splitlines()
        if line.startswith("## ")
    ]
    assert any("limitation" in h for h in headings), "no limitations heading"
    assert any("conclusion" in h for h in headings), "no conclusion heading"


@pytest.mark.parametrize("path", NOTEBOOKS, ids=lambda p: p.name)
def test_models_come_from_the_package_not_scikit_learn(path):
    nb = nbformat.read(path, as_version=4)
    imports = _imports(nb)
    assert any(module.startswith("ml577") for module, _ in imports)
    # scikit-learn may be used for metrics only, never for estimators.
    for module, name in imports:
        if module.startswith("sklearn"):
            assert module == "sklearn.metrics", f"from {module} import {name}"
    assert not re.search(r"^import sklearn", _code(nb), re.MULTILINE)


def test_every_required_algorithm_is_used_in_some_notebook():
    used: set[str] = set()
    for path in NOTEBOOKS:
        imports = _imports(nbformat.read(path, as_version=4))
        used |= {name for module, name in imports if module.startswith("ml577")}
    missing = [name for name, classes in REQUIRED.items() if not classes & used]
    assert not missing, f"algorithms not used in any notebook: {missing}"
