"""Execute every notebook in ``examples/`` in place, top to bottom.

Usage::

    uv run python scripts/run_notebooks.py            # all notebooks
    uv run python scripts/run_notebooks.py 01 03      # names starting with 01 or 03

Each notebook runs in a fresh kernel with ``examples/`` as the working
directory, so relative paths such as ``../data/`` resolve the same way as in
Jupyter or VS Code. The run stops at the first cell that raises an error.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import nbformat
from nbclient import NotebookClient

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


def main(prefixes: list[str]) -> None:
    paths = sorted(EXAMPLES.glob("*.ipynb"))
    if prefixes:
        paths = [p for p in paths if p.name.startswith(tuple(prefixes))]
    if not paths:
        raise SystemExit("No matching notebooks found.")
    for path in paths:
        start = time.time()
        nb = nbformat.read(path, as_version=4)
        client = NotebookClient(
            nb,
            timeout=1800,
            kernel_name="python3",
            resources={"metadata": {"path": str(EXAMPLES)}},
        )
        client.execute()
        nbformat.write(nb, path)
        print(f"executed {path.name} in {time.time() - start:.0f} s")


if __name__ == "__main__":
    main(sys.argv[1:])
