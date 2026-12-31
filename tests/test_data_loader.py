"""Tests for loading, cleaning and splitting.

These guard the claims the whole study rests on: that the -9999 rows are gone,
that redshift is not in the default feature set, and that every experiment
really does see the same split.
"""

import numpy as np
import pandas as pd
import pytest

from src.data_loader import (
    COLOUR_FEATURES,
    FEATURES_WITH_REDSHIFT,
    PHOTOMETRIC_FEATURES,
    TEST_SIZE,
    add_colour_indices,
    get_features_and_target,
    load_data,
    majority_class_share,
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
    message = str(err.value)
    assert "star_classification.csv" in message
    assert "check_data" in message


def test_a_csv_without_the_bands_is_refused_by_name(tmp_path):
    """Somebody who downloads the wrong SDSS file should be told which column
    is missing, not watch a KeyError come out of the middle of an experiment."""
    path = tmp_path / "star_classification.csv"
    pd.DataFrame({"u": [20.0], "g": [19.0], "class": ["GALAXY"]}).to_csv(path, index=False)
    with pytest.raises(ValueError) as err:
        load_data(path=path)
    for band in ("r", "i", "z"):
        assert f"'{band}'" in str(err.value)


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
    """Stratified means exactly proportional, not approximately. The frame is
    600 rows at 60/20/20, so a correct test half is exactly 72/24/24 objects.
    A plain random split of the same frame lands on those three numbers about
    once in a few hundred tries, so this fails if `stratify` ever goes away."""
    df = imbalanced_frame()
    X, y = get_features_and_target(df)
    X_train, X_test, y_train, y_test = split_data(X, y)

    assert len(X_test) == pytest.approx(len(df) * TEST_SIZE, abs=1)
    assert len(X_train) + len(X_test) == len(df)
    whole = y.value_counts()
    for part in (y_train, y_test):
        counts = part.value_counts()
        for cls in whole.index:
            assert counts[cls] == round(whole[cls] * len(part) / len(df))


def test_train_and_test_do_not_overlap():
    df = imbalanced_frame()
    X, y = get_features_and_target(df)
    X_train, X_test, _, _ = split_data(X, y)
    assert set(X_train.index).isdisjoint(set(X_test.index))


def test_colour_indices_are_the_differences_between_neighbouring_bands():
    df = pd.DataFrame([row(u=21.0, g=20.0, r=19.5, i=19.0, z=18.0)])
    out = add_colour_indices(df)
    assert list(out.columns[-4:]) == COLOUR_FEATURES
    assert out.loc[0, "u_g"] == pytest.approx(1.0)
    assert out.loc[0, "g_r"] == pytest.approx(0.5)
    assert out.loc[0, "r_i"] == pytest.approx(0.5)
    assert out.loc[0, "i_z"] == pytest.approx(1.0)


def test_colour_indices_do_not_change_when_the_object_is_dimmed():
    """The reason experiment 06 exists: make every band two magnitudes fainter,
    which is what moving an object further away does, and the colours are the
    same numbers. The magnitudes are not."""
    bright = pd.DataFrame([row(), row(u=19.0, g=18.5, r=18.0, i=17.0, z=16.5)])
    faint = bright.copy()
    faint[PHOTOMETRIC_FEATURES] += 2.0

    a = add_colour_indices(bright)[COLOUR_FEATURES]
    b = add_colour_indices(faint)[COLOUR_FEATURES]
    pd.testing.assert_frame_equal(a, b)
    assert not np.allclose(bright[PHOTOMETRIC_FEATURES], faint[PHOTOMETRIC_FEATURES])


def test_colour_indices_leave_the_original_frame_alone():
    df = pd.DataFrame([row()])
    before = df.copy()
    add_colour_indices(df)
    pd.testing.assert_frame_equal(df, before)


def test_majority_class_share_is_the_one_word_rule():
    """Every headline in this project is read against this number, so it has to
    be the share of the commonest class in the set being scored, nothing else."""
    y = pd.Series(["GALAXY"] * 59 + ["STAR"] * 22 + ["QSO"] * 19)
    assert majority_class_share(y) == pytest.approx(0.59)
    assert majority_class_share(pd.Series(["STAR"] * 4 + ["GALAXY"])) == pytest.approx(0.8)
