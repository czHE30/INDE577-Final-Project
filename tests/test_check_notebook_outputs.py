"""The output check tolerates last-digit noise but not changed results."""

from __future__ import annotations

import sys
from pathlib import Path

import nbformat
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from check_notebook_outputs import same_text, text_outputs  # noqa: E402


@pytest.mark.parametrize(
    ("new", "old", "same"),
    [
        ("accuracy 0.853", "accuracy 0.852", True),  # last-digit rounding
        ("accuracy 0.854", "accuracy 0.852", False),
        ("n_clusters=4", "n_clusters=3", False),  # integers must match
        ("rows: 742", "rows: 743", False),
        ("p = 1.6e-03", "p = 1.5e-03", True),  # one unit, scaled by 1e-3
        ("p = 9.4e-03", "p = 1.5e-03", False),
        ("AUC 0.90 (k=15)", "AUC 0.90 (k=15)", True),
        ("model a", "model b", False),
    ],
)
def test_same_text(new, old, same):
    assert same_text(new, old) is same


def test_first_run_font_cache_notice_is_ignored():
    cell = nbformat.v4.new_code_cell()
    cell.outputs = [
        nbformat.v4.new_output(
            "stream",
            name="stderr",
            text="Matplotlib is building the font cache; this may take a moment.\n",
        ),
        nbformat.v4.new_output("stream", name="stdout", text="k = 3\n"),
    ]
    assert text_outputs(cell) == "k = 3\n"
