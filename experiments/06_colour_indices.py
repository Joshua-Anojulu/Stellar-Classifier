"""
Experiment 06: Colour Indices
=============================
Question: Experiment 05 showed the classifier falling below the always-galaxy
          baseline when it is moved from the bright half of the catalogue to
          the faint half. Is that the model, or is it the features? Astronomers
          classify on colours (u-g, g-r, r-i, i-z), not on raw magnitudes.
          Does switching to colours survive the shift any better?

Why colours should matter here
------------------------------
A magnitude says how bright an object looks, which mixes what the object is
with how far away it happens to be. A colour is the difference between two
magnitudes, so the brightness largely cancels and what is left is the shape of
the spectrum, which is the part that says star, galaxy or quasar. The bright
and faint halves of this catalogue differ mostly in brightness, so a feature
that ignores brightness has a chance of travelling between them.

The colours carry no new measurements: they are differences of the five
numbers the model already had. What changes is the shape the model has to
find. A random forest splits on one feature at a time, so a boundary like
"u - g > 1.2" needs a staircase of axis-aligned cuts in magnitude space and a
single cut in colour space. That is why the transform is not free for a tree.
A linear model is run alongside for exactly that reason: the same information
in rotated coordinates should barely move it, and it does not.

Feature sets compared
    5 magnitudes      u, g, r, i, z           (what experiments 01 to 05 use)
    4 colours         u-g, g-r, r-i, i-z      (brightness removed)
    4 colours + r     the colours plus one brightness anchor

Scenarios, the same three as experiment 05
    random split      test looks like training (half the rows, stratified)
    bright -> faint   train on the bright half, test on the faint half
    faint -> bright   the other direction

Every accuracy is reported next to the majority-class baseline of the half it
was measured on, because an accuracy under that baseline means the model is
beaten by always answering GALAXY.

Outputs:
    results/06_colour_indices.csv    -- accuracy, macro-F1 and baseline per cell
    results/06_colour_indices.png    -- accuracy against the baseline, grouped

Run from the repo root:
    python run.py 06
"""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from src.data_loader import (
    COLOUR_FEATURES,
    PHOTOMETRIC_FEATURES,
    RANDOM_STATE,
    TARGET,
    add_colour_indices,
    load_data,
    majority_class_share,
)
from src.models import build_logistic_regression, build_random_forest
from src.evaluate import compute_metrics, save_figure, save_table

SPLIT_BAND = "r"  # same brightness proxy as experiment 05

FEATURE_SETS = {
    "5 magnitudes": PHOTOMETRIC_FEATURES,
    "4 colours": COLOUR_FEATURES,
    "4 colours + r": COLOUR_FEATURES + ["r"],
}

# Colour of each feature set in the figure, chosen to stay apart in greyscale
# and for a red-green colour-blind reader.
BARS = {"5 magnitudes": "#c05621", "4 colours": "#2b6cb0", "4 colours + r": "#8aa9c4"}


def scenarios(df, verbose=False):
    """Return [(name, train_rows, test_rows)] as boolean masks over df. The
    brightness cut is the same median as experiment 05."""
    median_mag = df[SPLIT_BAND].median()
    is_bright = (df[SPLIT_BAND] <= median_mag).to_numpy()
    is_faint = ~is_bright

    # Random split of the same size, so the comparison is not about row counts.
    train_idx, _ = train_test_split(
        df.index, test_size=0.5, random_state=RANDOM_STATE, stratify=df[TARGET]
    )
    random_train = df.index.isin(train_idx)

    if verbose:
        print(f"Brightness cut: median {SPLIT_BAND} magnitude = {median_mag:.3f}")
        print(f"Bright half: {is_bright.sum()} objects | "
              f"Faint half: {is_faint.sum()} objects\n")

    return [
        ("random split", random_train, ~random_train),
        ("bright -> faint", is_bright, is_faint),
        ("faint -> bright", is_faint, is_bright),
    ]


def evaluate(df, features, train_rows, test_rows, build=build_random_forest):
    """Fit one model on train_rows and score it on test_rows."""
    X, y = df[features], df[TARGET]
    model = build().fit(X[train_rows], y[train_rows])
    metrics = compute_metrics(y[test_rows], model.predict(X[test_rows]))
    metrics["baseline"] = majority_class_share(y[test_rows])
    metrics["vs baseline"] = metrics["accuracy"] - metrics["baseline"]
    return metrics


def run():
    df = add_colour_indices(load_data(verbose=True))
    print()

    rows = []
    linear_rows = []
    for scenario, train_rows, test_rows in scenarios(df, verbose=True):
        for label, features in FEATURE_SETS.items():
            metrics = evaluate(df, features, train_rows, test_rows)
            rows.append({"Scenario": scenario, "Features": label, **metrics})
            print(f"{scenario:>16} | {label:>14} | "
                  f"acc {metrics['accuracy'] * 100:5.2f}%  "
                  f"macro-F1 {metrics['macro_f1'] * 100:5.2f}  "
                  f"baseline {metrics['baseline'] * 100:5.2f}%  "
                  f"{metrics['vs baseline'] * 100:+6.2f} pts")

        # The same two feature sets through a linear model. Colours plus r are
        # an invertible linear transform of the five magnitudes, so a linear
        # model sees the same information either way and should hardly move.
        for label in ("5 magnitudes", "4 colours + r"):
            metrics = evaluate(df, FEATURE_SETS[label], train_rows, test_rows,
                               build=build_logistic_regression)
            linear_rows.append({"Scenario": scenario, "Features": label, **metrics})
        print()

    table = pd.DataFrame(rows).set_index(["Scenario", "Features"])
    save_table(table, "06_colour_indices.csv")
    linear = pd.DataFrame(linear_rows).set_index(["Scenario", "Features"])
    save_table(linear, "06_colour_indices_linear.csv")

    # --- Plot -------------------------------------------------------------
    order = ["random split", "bright -> faint", "faint -> bright"]
    fig, ax = plt.subplots(figsize=(8, 4.5))
    xpos = np.arange(len(order))
    width = 0.26
    for n, (label, colour) in enumerate(BARS.items()):
        accs = [table.loc[(s, label), "accuracy"] * 100 for s in order]
        offset = (n - 1) * width
        ax.bar(xpos + offset, accs, width, label=label, color=colour)
        for x, value in zip(xpos + offset, accs):
            ax.text(x, value + 1.2, f"{value:.0f}", ha="center", va="bottom",
                    fontsize=9, color="#1a1a1a")

    # One short baseline mark per scenario: always answering GALAXY on that test half.
    for x, scenario in zip(xpos, order):
        base = table.loc[(scenario, "5 magnitudes"), "baseline"] * 100
        ax.plot([x - 1.6 * width, x + 1.6 * width], [base, base],
                color="#5b6670", linestyle="--", linewidth=1.1)
    ax.plot([], [], color="#5b6670", linestyle="--", linewidth=1.1,
            label="always guess \u201cgalaxy\u201d")

    ax.set_xticks(xpos, order)
    ax.set_ylim(0, 100)
    ax.set_ylabel("Accuracy on the test half (%)")
    ax.set_title("Colour indices under the same brightness shift", loc="left")
    ax.legend(frameon=False, fontsize=9, loc="lower left")
    ax.grid(True, axis="y", alpha=0.25)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    fig.tight_layout()
    save_figure(fig, "06_colour_indices.png")

    # --- Summary ----------------------------------------------------------
    print("=" * 72)
    print("COLOUR INDICES (accuracy %, baseline = always answer GALAXY)")
    print("=" * 72)
    print((table * 100).to_string(float_format=lambda x: f"{x:.2f}"))
    print("\nThe same question through a linear model, where colours plus r")
    print("are the five magnitudes in other coordinates:")
    print((linear * 100).to_string(float_format=lambda x: f"{x:.2f}"))
    print("\nSaved -> results/06_colour_indices.csv")
    print("Saved -> results/06_colour_indices_linear.csv")
    print("Saved -> results/06_colour_indices.png")

    return table


if __name__ == "__main__":
    run()
