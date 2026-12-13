"""Committed notebooks must not hold error outputs (as notebook.ipynb did after 49cf659).

Run: .venv/bin/python -m pytest tests -q
"""

import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOKS = sorted([*ROOT.glob("*.ipynb"), *ROOT.glob("midterm/*.ipynb")])


def saved_errors(path):
    """'<cell number>: <error name>' for every error output saved in the notebook."""
    cells = json.loads(path.read_text())["cells"]
    return [f"cell {i}: {out['ename']}" for i, cell in enumerate(cells) if cell["cell_type"] == "code"
            for out in cell.get("outputs", []) if out.get("output_type") == "error"]


@pytest.mark.parametrize("path", NOTEBOOKS, ids=lambda p: p.name)
def test_notebook_has_no_saved_errors(path):
    errors = saved_errors(path)
    assert not errors, f"{path.name} was saved after a failed run; rerun it before committing: {errors}"
