"""Tests for loading, cleaning and splitting.

These guard the claims the whole study rests on: that the -9999 rows are gone,
that redshift is not in the default feature set, and that every experiment
really does see the same split.
"""

import numpy as np
import pandas as pd
import pytest

from src.data_loader import (
    FEATURES_WITH_REDSHIFT,
    PHOTOMETRIC_FEATURES,
    TEST_SIZE,
    get_features_and_target,
    load_data,
    split_data,
)


def make_csv(tmp_path, rows):
    """Write a tiny CSV with the same columns the real one has."""
    df = pd.DataFrame(rows)
    path = tmp_path / "star_classification.csv"
    df.to_csv(path, index=False)
    return path


def row(u=20.0, g=19.0, r=18.0, i=17.5, z=17.0, redshift=0.5, cls="GALAXY"):
    return {"u": u, "g": g, "r": r, "i": i, "z": z, "redshift": redshift, "class": cls}


def test_sentinel_rows_are_dropped(tmp_path):
    path = make_csv(tmp_path, [row(), row(u=-9999.0), row(z=-9999.0), row()])
    df = load_data(path=path)
    assert len(df) == 2
    assert (df[PHOTOMETRIC_FEATURES] != -9999.0).all().all()


def test_sentinel_rows_are_kept_when_asked(tmp_path):
    path = make_csv(tmp_path, [row(), row(u=-9999.0)])
    assert len(load_data(path=path, drop_sentinels=False)) == 2


def test_sentinel_outside_the_photometric_bands_does_not_drop_the_row(tmp_path):
    """Only the five bands are checked. A bad redshift is not a reason to throw
    away a row that has good photometry."""
    path = make_csv(tmp_path, [row(redshift=-9999.0), row()])
    assert len(load_data(path=path)) == 2


def test_index_is_reset_after_dropping(tmp_path):
    path = make_csv(tmp_path, [row(u=-9999.0), row(), row()])
    df = load_data(path=path)
    assert list(df.index) == [0, 1]


def test_missing_file_says_where_to_get_it(tmp_path):
    with pytest.raises(FileNotFoundError) as err:
        load_data(path=tmp_path / "nope.csv")
    assert "star_classification.csv" in str(err.value)


def test_default_feature_set_leaves_redshift_out():
    """The headline model must not see the spectroscopic near-label."""
    df = pd.DataFrame([row(), row(cls="STAR")])
    X, y = get_features_and_target(df)
    assert list(X.columns) == PHOTOMETRIC_FEATURES
    assert "redshift" not in X.columns
    assert "redshift" in FEATURES_WITH_REDSHIFT


def imbalanced_frame(n=600):
    rng = np.random.default_rng(0)
    classes = ["GALAXY"] * (n * 6 // 10) + ["STAR"] * (n * 2 // 10) + ["QSO"] * (n * 2 // 10)
    data = {band: rng.normal(20, 1, len(classes)) for band in PHOTOMETRIC_FEATURES}
    data["class"] = classes
    return pd.DataFrame(data)


def test_split_is_the_same_every_time():
    """Every experiment calls split_data separately; if the split moved between
    calls, no two experiments would be comparable."""
    df = imbalanced_frame()
    X, y = get_features_and_target(df)
    first = split_data(X, y)
    second = split_data(X, y)
    for a, b in zip(first, second):
        assert list(a.index) == list(b.index)


def test_split_keeps_the_class_balance_and_the_test_size():
    df = imbalanced_frame()
    X, y = get_features_and_target(df)
    X_train, X_test, y_train, y_test = split_data(X, y)

    assert len(X_test) == pytest.approx(len(df) * TEST_SIZE, abs=1)
    assert len(X_train) + len(X_test) == len(df)
    whole = y.value_counts(normalize=True)
    for part in (y_train, y_test):
        share = part.value_counts(normalize=True)
        for cls in whole.index:
            assert share[cls] == pytest.approx(whole[cls], abs=0.02)


def test_train_and_test_do_not_overlap():
    df = imbalanced_frame()
    X, y = get_features_and_target(df)
    X_train, X_test, _, _ = split_data(X, y)
    assert set(X_train.index).isdisjoint(set(X_test.index))
