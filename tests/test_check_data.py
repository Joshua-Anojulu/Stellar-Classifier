"""Tests for tools/check_data.py.

The check is the first thing a stranger runs after downloading the catalogue,
so it has to be right about a file it has never seen: say plainly when the file
is not the one the published numbers come from, and never claim a file is the
right one when it is not.
"""

import importlib.util
from pathlib import Path

import pandas as pd

TOOL = Path(__file__).resolve().parent.parent / "tools" / "check_data.py"


def load_tool():
    spec = importlib.util.spec_from_file_location("check_data", TOOL)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


check_data = load_tool()


def write_csv(tmp_path, rows, columns=None):
    frame = pd.DataFrame(rows)
    if columns:
        frame = frame[columns]
    path = tmp_path / "star_classification.csv"
    frame.to_csv(path, index=False)
    return path


def good_row(cls="GALAXY"):
    return {"u": 20.0, "g": 19.0, "r": 18.5, "i": 18.0, "z": 17.5,
            "redshift": 0.4, "class": cls}


def test_a_missing_file_is_reported_and_not_accepted(tmp_path, capsys):
    assert check_data.check(tmp_path / "nothing.csv") is False
    assert "missing" in capsys.readouterr().out


def test_a_file_without_the_bands_names_the_missing_column(tmp_path, capsys):
    path = write_csv(tmp_path, [good_row()], columns=["u", "g", "class"])
    assert check_data.check(path) is False
    out = capsys.readouterr().out
    assert "MISSING" in out
    assert "'r'" in out


def test_a_different_catalogue_is_not_passed_off_as_the_right_one(tmp_path, capsys):
    """Right columns, wrong file. It has to run, and it has to say so."""
    path = write_csv(tmp_path, [good_row(), good_row("STAR")])
    assert check_data.check(path) is False
    out = capsys.readouterr().out
    assert check_data.EXPECTED_MD5 in out
    assert "2 rows" in out
    assert "not byte-for-byte" in out
