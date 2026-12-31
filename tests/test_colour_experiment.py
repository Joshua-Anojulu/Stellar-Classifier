"""Tests for experiment 06, the colour-index comparison.

Experiment 06 claims three things about how it is set up: that the three
scenarios cut the data the way experiment 05 does, that no object is ever in
both halves of a scenario, and that every accuracy is reported next to the
baseline of the half it was measured on. Those are the parts where a quiet
mistake would turn a real finding into a wrong one.

The experiment file starts with a digit, so it is loaded by path, the same way
run.py does it.
"""

import importlib.util
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

EXPERIMENT = Path(__file__).resolve().parent.parent / "experiments" / "06_colour_indices.py"


def load_experiment():
    spec = importlib.util.spec_from_file_location("colour_experiment", EXPERIMENT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


colour_experiment = load_experiment()


def frame(n=400):
    """A frame with a clear bright half and a clear faint half."""
    rng = np.random.default_rng(3)
    df = pd.DataFrame({band: rng.normal(20.0, 1.5, n) for band in "ugriz"})
    df["class"] = (["GALAXY"] * 6 + ["STAR"] * 2 + ["QSO"] * 2) * (n // 10)
    return df


def test_the_three_scenarios_split_at_the_median_brightness():
    df = frame()
    found = dict((name, (train, test))
                 for name, train, test in colour_experiment.scenarios(df))
    assert list(found) == ["random split", "bright -> faint", "faint -> bright"]

    bright_train = found["bright -> faint"][0]
    assert df.loc[bright_train, "r"].max() <= df.loc[~bright_train, "r"].min()
    assert abs(bright_train.sum() - len(df) / 2) <= 1


def test_no_object_is_in_both_halves_of_a_scenario():
    df = frame()
    for name, train, test in colour_experiment.scenarios(df):
        assert not (train & test).any(), name
        assert (train | test).all(), name


def test_the_two_shift_directions_are_each_other_reversed():
    df = frame()
    found = {name: (train, test) for name, train, test in colour_experiment.scenarios(df)}
    bright_train, faint_test = found["bright -> faint"]
    faint_train, bright_test = found["faint -> bright"]
    assert np.array_equal(bright_train, bright_test)
    assert np.array_equal(faint_train, faint_test)


def test_the_whole_experiment_runs_on_a_small_frame(monkeypatch):
    """One end-to-end pass: load, make the colours, fit every feature set in
    every scenario, build the table and draw the figure. Somebody without the
    catalogue still gets this far, and a crash in the plotting or the saving
    would otherwise only show up eighteen minutes into a real run."""
    saved = {}
    monkeypatch.setattr(colour_experiment, "load_data", lambda **kw: frame(300))
    monkeypatch.setattr(colour_experiment, "save_table",
                        lambda df, name, **k: saved.setdefault(name, df))
    monkeypatch.setattr(colour_experiment, "save_figure",
                        lambda fig, *a, **k: plt.close(fig))

    table = colour_experiment.run()

    assert set(saved) == {"06_colour_indices.csv", "06_colour_indices_linear.csv"}
    assert len(table) == 9  # three feature sets in three scenarios
    assert table["accuracy"].between(0, 1).all()
    for scenario in ("random split", "bright -> faint", "faint -> bright"):
        for features in colour_experiment.FEATURE_SETS:
            assert (scenario, features) in table.index


def test_every_score_is_reported_against_the_baseline_of_its_own_test_half():
    """A test half that is 90% galaxies has a 90% baseline, and `vs baseline`
    has to be the accuracy minus that, not minus the whole set's share."""
    df = frame()
    df = colour_experiment.add_colour_indices(df)
    train = np.array([True] * 200 + [False] * 200)
    test = ~train
    df.loc[test, "class"] = ["GALAXY"] * 180 + ["STAR"] * 20

    metrics = colour_experiment.evaluate(df, ["u", "g", "r", "i", "z"], train, test)
    assert metrics["baseline"] == pytest.approx(0.9)
    assert metrics["vs baseline"] == pytest.approx(metrics["accuracy"] - 0.9)
