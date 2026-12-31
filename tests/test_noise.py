"""Tests for the noise injection in experiment 03.

Experiment 03 claims that the noise it adds is measured in each feature's own
standard deviations. That claim is what makes the curves comparable across
features, so it is worth a test. The experiment file starts with a digit, so it
is loaded by path, the same way run.py does it.
"""

import importlib.util
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

EXPERIMENT = Path(__file__).resolve().parent.parent / "experiments" / "03_noise_robustness.py"


def load_experiment():
    spec = importlib.util.spec_from_file_location("noise_experiment", EXPERIMENT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


noise_experiment = load_experiment()
add_relative_noise = noise_experiment.add_relative_noise


def frame():
    """Two columns on very different scales: 'wide' has 100x the spread of
    'narrow'. Noise in absolute units would hit them completely differently."""
    rng = np.random.default_rng(1)
    return pd.DataFrame({
        "narrow": rng.normal(20.0, 0.1, 4000),
        "wide": rng.normal(20.0, 10.0, 4000),
    })


def test_level_zero_changes_nothing():
    X = frame()
    out = add_relative_noise(X, 0.0, X.std(), np.random.default_rng(0))
    pd.testing.assert_frame_equal(out, X)


def test_noise_is_scaled_by_each_column_own_std():
    X = frame()
    stds = X.std()
    out = add_relative_noise(X, 0.5, stds, np.random.default_rng(0))
    added = out - X
    for column in X.columns:
        assert added[column].std() == pytest.approx(0.5 * stds[column], rel=0.1)


def test_more_noise_means_more_spread():
    X = frame()
    stds = X.std()
    spreads = [
        (add_relative_noise(X, level, stds, np.random.default_rng(0)) - X)["wide"].std()
        for level in (0.1, 0.25, 1.0)
    ]
    assert spreads[0] < spreads[1] < spreads[2]


def test_noise_has_no_systematic_offset():
    """Zero-mean noise: it blurs the measurements, it does not shift them."""
    X = frame()
    added = add_relative_noise(X, 1.0, X.std(), np.random.default_rng(0)) - X
    for column in X.columns:
        assert added[column].mean() == pytest.approx(0.0, abs=0.1 * X[column].std())


def test_the_original_table_is_not_touched():
    X = frame()
    before = X.copy()
    add_relative_noise(X, 1.0, X.std(), np.random.default_rng(0))
    pd.testing.assert_frame_equal(X, before)


def test_every_model_is_scored_on_the_same_noisy_rows(monkeypatch):
    """The curves in experiment 03 are only comparable if each model meets the
    identical perturbed rows at a given noise level. Drawing fresh noise per
    model would make part of the difference between the curves luck of the
    draw. Two recording stand-ins stand in for the real models here."""
    rng = np.random.default_rng(7)
    X = pd.DataFrame({band: rng.normal(20.0, 1.0, 200) for band in "ugriz"})
    y = pd.Series(["GALAXY", "STAR"] * 100)

    seen = {}

    class Recorder:
        def __init__(self, name):
            self.name = name

        def fit(self, X, y):
            return self

        def predict(self, X):
            seen.setdefault(self.name, []).append(np.asarray(X, dtype=float).copy())
            return np.array(["GALAXY"] * len(X))

    monkeypatch.setattr(noise_experiment, "load_split", lambda **kw: (X, X, y, y))
    monkeypatch.setattr(
        noise_experiment, "get_models",
        lambda: {"first": Recorder("first"), "second": Recorder("second")},
    )
    monkeypatch.setattr(noise_experiment, "save_table", lambda *a, **k: None)
    monkeypatch.setattr(noise_experiment, "save_figure",
                        lambda fig, *a, **k: plt.close(fig))

    noise_experiment.run()

    assert len(seen["first"]) == len(noise_experiment.NOISE_LEVELS)
    for first, second in zip(seen["first"], seen["second"]):
        assert np.array_equal(first, second)
    # and the levels are not all the same rows either
    assert not np.array_equal(seen["first"][0], seen["first"][-1])
