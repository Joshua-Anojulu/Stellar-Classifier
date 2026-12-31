"""Tests for the shared metrics.

The point of the project is that accuracy alone is misleading on this dataset,
so the metric code and the confusion matrix have to be right.
"""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import pytest

import src.evaluate as evaluate
from src.data_loader import CLASS_ORDER
from src.evaluate import compute_metrics, confusion_df


def test_perfect_predictions_score_one():
    y = ["GALAXY", "STAR", "QSO", "GALAXY"]
    m = compute_metrics(y, list(y))
    assert m["accuracy"] == 1.0
    assert m["macro_f1"] == 1.0
    assert m["weighted_f1"] == 1.0


def test_always_guessing_galaxy_scores_high_accuracy_and_poor_macro_f1():
    """The whole reason macro-F1 is reported: a model that never finds a star
    or a quasar still gets 60% accuracy here, and macro-F1 is what exposes it."""
    y_true = ["GALAXY"] * 60 + ["STAR"] * 20 + ["QSO"] * 20
    y_pred = ["GALAXY"] * 100
    m = compute_metrics(y_true, y_pred)
    assert m["accuracy"] == pytest.approx(0.60)
    assert m["macro_f1"] < 0.26
    assert m["macro_f1"] < m["weighted_f1"] < m["accuracy"]


def test_confusion_matrix_rows_are_truth_and_columns_are_predictions():
    """One confused pair, in one direction only: true STAR predicted GALAXY.
    If the matrix were transposed this would land in the wrong cell."""
    y_true = ["STAR", "STAR", "GALAXY", "QSO"]
    y_pred = ["GALAXY", "STAR", "GALAXY", "QSO"]
    cm = confusion_df(y_true, y_pred)
    assert cm.loc["true STAR", "pred GALAXY"] == 1
    assert cm.loc["true GALAXY", "pred STAR"] == 0
    assert cm.loc["true STAR", "pred STAR"] == 1


def test_confusion_matrix_uses_the_fixed_class_order():
    """Experiments print these side by side, so the order must not follow the
    data (which would reorder the matrix whenever a class is missing)."""
    cm = confusion_df(["GALAXY", "QSO"], ["GALAXY", "QSO"])
    assert list(cm.index) == [f"true {c}" for c in CLASS_ORDER]
    assert list(cm.columns) == [f"pred {c}" for c in CLASS_ORDER]


def test_every_object_appears_once_in_the_matrix():
    y_true = ["GALAXY", "STAR", "QSO", "QSO", "STAR"]
    y_pred = ["STAR", "STAR", "GALAXY", "QSO", "GALAXY"]
    assert confusion_df(y_true, y_pred).values.sum() == len(y_true)


def test_saving_makes_the_results_folder_in_a_fresh_clone(tmp_path, monkeypatch):
    """Nothing creates results/ until something is written into it, and the
    first write has to work in a clone that has never run anything."""
    fresh = tmp_path / "results"
    monkeypatch.setattr(evaluate, "RESULTS_DIR", fresh)
    assert not fresh.exists()

    evaluate.save_table(pd.DataFrame({"a": [1.0]}), "t.csv")
    fig, ax = plt.subplots()
    ax.plot([0, 1], [0, 1])
    evaluate.save_figure(fig, "f.png")

    assert (fresh / "t.csv").exists()
    assert (fresh / "f.png").exists()
    assert not plt.get_fignums()  # save_figure closes what it saved
