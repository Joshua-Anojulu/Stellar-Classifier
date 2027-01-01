"""
data_loader.py
--------------
Loads and cleans the SDSS star/galaxy/quasar dataset.

This is the foundation module: every experiment gets its data from `load_data`,
and experiments 01 to 04 get their train/test split from `split_data`, two of
them through `load_split`. So they use the *exact same* data and the *exact same*
split. That reproducibility is one of the things that turns a notebook into a
research-style project.

The dataset (star_classification.csv) is the SDSS DR17-based Kaggle dataset:
100,000 objects, each labeled GALAXY, STAR, or QSO (quasar).

Photometric features (the only ones we use for the "clean" model):
    u, g, r, i, z  -- magnitudes in five SDSS filter bands.

We deliberately DO NOT use `redshift` as a clean feature. Redshift is derived
from spectroscopy and is almost a direct giveaway of the class (quasars have
high redshift, stars ~0). Including it inflates accuracy to ~98% by leaking the
answer. We study that leakage explicitly in experiment 02 -- here we keep the
default feature set honest.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split


# ---------------------------------------------------------------------------
# Constants -- defined once here so no experiment hard-codes them separately.
# ---------------------------------------------------------------------------

# The five photometric bands. This is the "clean" feature set (no leakage).
PHOTOMETRIC_FEATURES = ["u", "g", "r", "i", "z"]

# The leaked feature set used only in the leakage experiment.
FEATURES_WITH_REDSHIFT = PHOTOMETRIC_FEATURES + ["redshift"]

# Adjacent colour indices: the difference between two neighbouring bands.
# Astronomers classify on colours rather than on raw magnitudes, because a
# colour says how the light is distributed across wavelengths while a magnitude
# also carries how bright (and therefore how near) the object happens to be.
# Experiment 06 tests whether that makes a difference here.
COLOUR_FEATURES = ["u_g", "g_r", "r_i", "i_z"]

# The target column and the fixed class order we use everywhere, so that
# confusion matrices and reports line up across experiments.
TARGET = "class"
CLASS_ORDER = ["GALAXY", "STAR", "QSO"]

# SDSS uses -9999 as a sentinel for "no valid measurement". These are not real
# magnitudes; leaving them in pollutes training. We drop any row containing one.
SENTINEL_VALUE = -9999.0

# Single source of truth for the split, so experiments 01 to 04 are comparable.
RANDOM_STATE = 42
TEST_SIZE = 0.2

# Default location of the CSV relative to the repo root.
DEFAULT_DATA_PATH = Path(__file__).resolve().parent.parent / "data" / "star_classification.csv"


def load_data(path=DEFAULT_DATA_PATH, drop_sentinels=True, verbose=False):
    """Load the SDSS CSV and return a cleaned DataFrame.

    Parameters
    ----------
    path : str or Path
        Location of star_classification.csv.
    drop_sentinels : bool
        If True (default), drop rows where any photometric band equals the
        SDSS -9999 "bad measurement" sentinel. This is the one preprocessing
        improvement over the original notebook, and it is defensible: those
        rows are not real photometry.
    verbose : bool
        If True, print shape and class balance (useful when running a single
        experiment from the command line).

    Returns
    -------
    pandas.DataFrame
        The cleaned dataset, with all original columns retained.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"Could not find {path}.\n"
            f"The catalogue is not in the repo. Get star_classification.csv "
            f"(17 MB, 100,000 rows) and put it in data/.\n"
            f"Then run `python tools/check_data.py` to confirm it is the right "
            f"file; README.md > The data says where to get it."
        )

    df = pd.read_csv(path)

    missing = [c for c in PHOTOMETRIC_FEATURES + [TARGET] if c not in df.columns]
    if missing:
        raise ValueError(
            f"{path.name} is missing the column(s) {missing}. This is not the "
            f"SDSS catalogue this project expects; run "
            f"`python tools/check_data.py` to see what is wrong with it."
        )

    n_before = len(df)
    if drop_sentinels:
        # Keep only rows where every photometric band is a real measurement.
        mask = (df[PHOTOMETRIC_FEATURES] != SENTINEL_VALUE).all(axis=1)
        df = df[mask].reset_index(drop=True)

    if verbose:
        n_dropped = n_before - len(df)
        print(f"Loaded {n_before} rows from {path.name}")
        if drop_sentinels:
            print(f"Dropped {n_dropped} rows containing the {SENTINEL_VALUE} sentinel")
        print(f"Final shape: {df.shape}")
        print("Class balance:")
        print(df[TARGET].value_counts())

    return df


def get_features_and_target(df, feature_set=None):
    """Split a DataFrame into the feature matrix X and target vector y.

    Parameters
    ----------
    df : pandas.DataFrame
        Output of load_data.
    feature_set : list of str or None
        Which columns to use as features. Defaults to the clean photometric
        set (u, g, r, i, z). Pass FEATURES_WITH_REDSHIFT for the leakage study,
        or any custom subset for the ablation study.

    Returns
    -------
    (X, y) : (pandas.DataFrame, pandas.Series)
    """
    if feature_set is None:
        feature_set = PHOTOMETRIC_FEATURES
    X = df[feature_set]
    y = df[TARGET]
    return X, y


def add_colour_indices(df):
    """Return a copy of df with the four adjacent colour indices added.

    u_g = u - g, g_r = g - r, r_i = r - i, i_z = i - z. The five magnitudes
    stay in the frame, so a caller can ask for colours alone, magnitudes alone,
    or any mixture through `feature_set`.
    """
    out = df.copy()
    for name in COLOUR_FEATURES:
        left, right = name.split("_")
        out[name] = df[left] - df[right]
    return out


def majority_class_share(y):
    """Accuracy of always answering the commonest class, which here is GALAXY.

    Experiments 05 and 06 put it next to every accuracy, because on a set that
    is 59% galaxies a model has to beat 59% before it has shown anything.
    """
    return y.value_counts(normalize=True).max()


def split_data(X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE):
    """Stratified train/test split.

    Stratify on y so the GALAXY/STAR/QSO proportions are preserved in both
    splits -- important because the classes are imbalanced (~59/22/19%).
    The fixed random_state makes the split identical in experiments 01 to 04.
    (04 also takes five others on purpose, to see whether the importances hold.)
    """
    return train_test_split(
        X, y,
        test_size=test_size,
        random_state=random_state,
        stratify=y,
    )


def load_split(feature_set=None, path=DEFAULT_DATA_PATH, drop_sentinels=True, verbose=False):
    """Convenience one-liner: load, clean, select features, and split.

    Experiments 01 and 03 call exactly this. 02 and 04 compare feature sets, so they
    call the three steps themselves.

    Returns
    -------
    (X_train, X_test, y_train, y_test)
    """
    df = load_data(path=path, drop_sentinels=drop_sentinels, verbose=verbose)
    X, y = get_features_and_target(df, feature_set=feature_set)
    return split_data(X, y)


if __name__ == "__main__":
    # Running `python src/data_loader.py` gives a quick sanity check.
    df = load_data(verbose=True)
    X_train, X_test, y_train, y_test = load_split(verbose=False)
    print(f"\nTrain: {X_train.shape}, Test: {X_test.shape}")
    print(f"Features used: {list(X_train.columns)}")
