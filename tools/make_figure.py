"""
make_figure.py
--------------
Draws the one chart at the top of the README from the results of a real run,
so the picture can never drift away from the numbers.

It reads:
    results/05_dataset_shift.csv        (written by `python run.py 05`)
    data/star_classification.csv        (for the always-guess-galaxy baseline)

and writes:
    docs/shift.png

Run from the repo root:
    python tools/make_figure.py
"""

from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results" / "05_dataset_shift.csv"
DATA = ROOT / "data" / "star_classification.csv"
OUT = ROOT / "docs" / "shift.png"

INK = "#1a1a1a"
MUTED = "#5b6670"
BLUE = "#2b6cb0"
ORANGE = "#c05621"

LABELS = {
    "random split (no shift)": "random split\n(test looks like training)",
    "bright -> faint": "trained on bright half,\ntested on faint half",
    "faint -> bright": "trained on faint half,\ntested on bright half",
}


def galaxy_share():
    """Share of galaxies in the dataset: the accuracy of always guessing
    'galaxy'. Computed from the CSV so the reference line is not hard-coded."""
    df = pd.read_csv(DATA, usecols=["class"])
    return (df["class"] == "GALAXY").mean() * 100


def main():
    for path in (RESULTS, DATA):
        if not path.exists():
            sys.exit(f"Missing {path}. Run `python run.py 05` first.")

    table = pd.read_csv(RESULTS, index_col=0)
    order = ["random split (no shift)", "bright -> faint", "faint -> bright"]
    acc = [table.loc[k, "accuracy"] * 100 for k in order]
    baseline = galaxy_share()

    fig, ax = plt.subplots(figsize=(10, 4.0))
    ypos = range(len(order))
    colors = [BLUE, ORANGE, ORANGE]
    ax.barh(list(ypos), acc, height=0.42, color=colors)

    # Value at the end of each bar, no second axis needed.
    for y, value in zip(ypos, acc):
        ax.text(value + 1.0, y, f"{value:.0f}%", va="center", ha="left",
                color=INK, fontsize=13, fontweight="bold")

    ax.axvline(baseline, color=MUTED, linestyle="--", linewidth=1.1)
    ax.text(baseline + 1.2, -0.62, f"always guess \u201cgalaxy\u201d: {baseline:.0f}%",
            color=MUTED, fontsize=10.5, ha="left", va="center")

    ax.set_yticks(list(ypos), [LABELS[k] for k in order], fontsize=10.5, color=INK)
    ax.invert_yaxis()
    ax.set_xlim(0, 100)
    ax.set_xticks([0, 20, 40, 60, 80, 100])
    ax.set_xlabel("Accuracy on the test half (%)", fontsize=10.5, color=MUTED)
    ax.tick_params(axis="x", colors=MUTED, labelsize=9.5)
    ax.tick_params(axis="y", length=0)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(MUTED)
    ax.set_title("Same model, same data, different split",
                 fontsize=14, color=INK, loc="left", pad=14)

    fig.tight_layout()
    OUT.parent.mkdir(exist_ok=True)
    fig.savefig(OUT, dpi=120, facecolor="white")
    plt.close(fig)
    print(f"Wrote {OUT} ({OUT.stat().st_size // 1024} KB)")


if __name__ == "__main__":
    main()
