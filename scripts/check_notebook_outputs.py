"""Check that re-executed notebooks reproduce the outputs committed in git.

Usage::

    uv run python scripts/run_notebooks.py           # re-execute in place
    uv run python scripts/check_notebook_outputs.py  # compare with HEAD

For every code cell, the text outputs (printed streams and plain-text results
such as tables) of the working-tree notebook are compared with those of the
version committed at ``HEAD``. Figures are not compared, because image bytes
change with library versions even when the plot is the same.

Numbers with a decimal point or an exponent are compared with a tolerance of
one unit in the last printed digit (scaled by the exponent), so that a
floating-point difference between machines that flips a rounded digit (0.8525
printed as 0.852 or 0.853) is not reported as a change. Integers must match
exactly.
Everything else must match exactly, apart from one-time notices that a fresh
machine prints on the first run (``FIRST_RUN_NOTICES``). The script exits with
status 1 and lists the differing cells if any output changed.
"""

from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

import nbformat

ROOT = Path(__file__).resolve().parents[1]
EXAMPLES = ROOT / "examples"
NUMBER = re.compile(r"[-+]?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?")
# One-time messages printed on a machine that runs the notebooks for the first
# time (not results), e.g. matplotlib building its font cache on a fresh macOS.
FIRST_RUN_NOTICES = ("Matplotlib is building the font cache",)


def text_outputs(cell: nbformat.NotebookNode) -> str:
    """Join the printed and plain-text outputs of a code cell."""
    parts = []
    for out in cell.get("outputs", []):
        if out.get("output_type") == "stream":
            lines = out.get("text", "").splitlines(keepends=True)
            parts.extend(
                line for line in lines if not line.startswith(FIRST_RUN_NOTICES)
            )
        elif "data" in out and "text/plain" in out["data"]:
            if "image/png" in out["data"]:
                continue  # a figure; its text/plain is only "<Figure ...>"
            parts.append(out["data"]["text/plain"])
        elif out.get("output_type") == "error":
            parts.append(f"ERROR {out.get('ename')}: {out.get('evalue')}")
    return "".join(parts)


def _last_digit_unit(token: str) -> float:
    """Value of one unit in the last printed digit, e.g. 0.001 for "0.852"."""
    mantissa, _, exponent = token.lower().partition("e")
    decimals = len(mantissa.split(".")[1]) if "." in mantissa else 0
    return 10.0 ** (int(exponent or 0) - decimals)


def numbers_match(a: str, b: str) -> bool:
    """True if two numeric tokens agree to one unit in the last printed digit.

    Integers (no decimal point, no exponent) must be equal, so a changed count
    such as a number of clusters is always reported.
    """
    if a == b:
        return True
    if not any(c in t for t in (a, b) for c in ".eE"):
        return False
    try:
        x, y = float(a), float(b)
    except ValueError:
        return False
    unit = max(_last_digit_unit(a), _last_digit_unit(b))
    return abs(x - y) <= unit * 1.0001


def same_text(new: str, old: str) -> bool:
    """Compare two output texts, allowing last-digit differences in numbers."""
    new_tokens, old_tokens = NUMBER.split(new), NUMBER.split(old)
    if new_tokens != old_tokens:
        return False
    return all(
        numbers_match(a, b)
        for a, b in zip(NUMBER.findall(new), NUMBER.findall(old), strict=True)
    )


def committed_notebook(path: Path) -> nbformat.NotebookNode:
    """Read the version of a notebook committed at HEAD."""
    rel = path.relative_to(ROOT).as_posix()
    raw = subprocess.run(
        ["git", "show", f"HEAD:{rel}"],
        cwd=ROOT,
        check=True,
        capture_output=True,
    ).stdout.decode("utf-8")
    return nbformat.reads(raw, as_version=4)


def main() -> int:
    """Compare every notebook in ``examples/`` and report changed cells."""
    problems = []
    for path in sorted(EXAMPLES.glob("*.ipynb")):
        new = [c for c in nbformat.read(path, 4).cells if c.cell_type == "code"]
        old = [c for c in committed_notebook(path).cells if c.cell_type == "code"]
        if len(new) != len(old):
            problems.append(f"{path.name}: {len(new)} code cells vs {len(old)}")
            continue
        changed = [
            i
            for i, (a, b) in enumerate(zip(new, old, strict=True))
            if not same_text(text_outputs(a), text_outputs(b))
        ]
        status = "ok" if not changed else f"changed code cells {changed}"
        print(f"{path.name}: {len(new)} code cells, {status}")
        if changed:
            problems.append(f"{path.name}: code cells {changed}")
    if problems:
        print("\nOutputs differ from the committed notebooks:")
        print("\n".join(f"  {p}" for p in problems))
        return 1
    print("\nAll text outputs match the committed notebooks.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
