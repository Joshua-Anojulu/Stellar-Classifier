"""Tests for experiment 05, the brightness shift.

The headline of this project is that the forest falls below the always-galaxy rule when it is trained on
one half of the catalogue and tested on the other. So these check that the halves are the right ones,
that the random split next to them is fair, and that each score is held against the baseline of the
half it was measured on.

The experiment file starts with a digit, so it is loaded by path, the same way run.py does it.
"""

import importlib.util
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

from src.models import build_random_forest

EXPERIMENT = Path(__file__).resolve().parent.parent / "experiments" / "05_dataset_shift.py"
spec = importlib.util.spec_from_file_location("shift_experiment", EXPERIMENT)
shift_experiment = importlib.util.module_from_spec(spec)
spec.loader.exec_module(shift_experiment)

NAMES = ["bright -> faint", "faint -> bright", "random split (no shift)"]


def frame(n=400):
    """The bright half is mostly galaxies, so the two halves have very different baselines."""
    rng = np.random.default_rng(5)
    df = pd.DataFrame({band: rng.normal(20.0, 1.5, n) for band in "ugriz"})
    faint = (df["r"] > df["r"].median()).to_numpy()
    df["class"] = np.where(faint, rng.choice(["GALAXY", "STAR", "QSO"], n, p=[0.5, 0.2, 0.3]),
                           rng.choice(["GALAXY", "STAR", "QSO"], n, p=[0.8, 0.1, 0.1]))
    return df


@pytest.fixture
def ran(monkeypatch):
    """Run the experiment on the small frame. Gives the data, what each scenario got, and the table."""
    df, calls = frame(), []
    evaluate = shift_experiment.evaluate_scenario

    def note(*data):
        calls.append(data)
        return evaluate(*data)

    monkeypatch.setattr(shift_experiment, "load_data", lambda **kw: df)
    monkeypatch.setattr(shift_experiment, "evaluate_scenario", note)
    monkeypatch.setattr(shift_experiment, "save_table", lambda *a, **k: None)
    monkeypatch.setattr(shift_experiment, "save_figure", lambda fig, *a, **k: plt.close(fig))
    table = shift_experiment.run()
    assert list(table.index) == NAMES
    return df, dict(zip(NAMES, calls)), table


def test_it_trains_on_one_half_of_the_brightness_and_tests_on_the_other(ran):
    df, calls, _ = ran
    X_train, _, X_test, _ = calls["bright -> faint"]
    assert X_train["r"].max() <= df["r"].median() < X_test["r"].min()
    assert len(X_train) == len(X_test) == len(df) / 2
    there, back = calls["bright -> faint"], calls["faint -> bright"]
    assert list(there[0].index) == list(back[2].index) and list(there[2].index) == list(back[0].index)


def test_the_forest_learns_on_the_training_half_and_is_scored_on_the_other(monkeypatch):
    assert shift_experiment.build_random_forest is build_random_forest
    noted = {}

    class Noting:
        def fit(self, X, y):
            noted["learned"] = list(X.index), list(y.index)
            return self

        def predict(self, X):
            noted["scored"] = list(X.index)
            return ["GALAXY"] * len(X)

    monkeypatch.setattr(shift_experiment, "build_random_forest", Noting)
    df = frame()
    train, test = df.index[:150], df.index[150:]
    metrics = shift_experiment.evaluate_scenario(df.loc[train, list("ugriz")], df.loc[train, "class"],
                                                 df.loc[test, list("ugriz")], df.loc[test, "class"])
    assert noted == {"learned": (list(train), list(train)), "scored": list(test)}
    share = (df.loc[test, "class"] == "GALAXY").mean()
    assert metrics["accuracy"] == pytest.approx(share)
    # Of the scores only this one tells the truth from the answers: it weighs the classes by what is true.
    assert metrics["weighted_f1"] == pytest.approx(share * 2 * share / (1 + share))


def test_the_labels_belong_to_their_rows(ran):
    df, calls, _ = ran
    for name, (X_train, y_train, X_test, y_test) in calls.items():
        assert list(X_train.columns) == list(X_test.columns) == list("ugriz"), name
        for X, y in ((X_train, y_train), (X_test, y_test)):
            assert list(y) == list(df.loc[X.index, "class"]), name


def test_the_random_split_is_as_large_keeps_the_class_shares_and_is_the_same_every_time(ran, monkeypatch):
    df, calls, _ = ran
    X_train, y_train, X_test, y_test = calls["random split (no shift)"]
    assert len(X_train) == len(calls["bright -> faint"][0]), "the gap must not come from fewer rows"
    assert not set(X_train.index) & set(X_test.index)
    for share in (y_train, y_test):
        assert abs(share.value_counts() - df["class"].value_counts() / 2).max() <= 0.5
    again = []
    monkeypatch.setattr(shift_experiment, "evaluate_scenario", lambda *data: again.append(data) or {
        "accuracy": 0, "macro_f1": 0, "weighted_f1": 0, "baseline": 0, "vs baseline": 0})
    shift_experiment.run()
    assert list(again[2][0].index) == list(X_train.index)


def test_every_score_is_reported_against_the_baseline_of_its_own_test_half(ran):
    _, calls, table = ran
    baselines = {name: (data[3] == "GALAXY").mean() for name, data in calls.items()}
    assert max(baselines.values()) - min(baselines.values()) > 0.2, "or a mix-up would not show"
    for name, baseline in baselines.items():
        assert table.loc[name, "baseline"] == pytest.approx(baseline), name
        assert table.loc[name, "vs baseline"] == pytest.approx(table.loc[name, "accuracy"] - baseline), name
