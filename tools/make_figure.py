"""
make_figure.py
--------------
Draws the two charts in the README from the results of a real run, so the
pictures can never drift away from the numbers.

It reads:
    results/05_dataset_shift.csv     (written by `python run.py 05`)
    results/06_colour_indices.csv    (written by `python run.py 06`)

and writes:
    docs/shift.png      what the brightness shift costs
    docs/colours.png    what colour indices win back

Both experiments report the majority-class baseline of the half they were
scored on, so the dashed marks come out of the same tables as the bars.

The text is set in Inter where that is installed, and otherwise in DejaVu Sans,
which comes with matplotlib.

Run from the repo root:
    python tools/make_figure.py
"""

from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
SHIFT = ROOT / "results" / "05_dataset_shift.csv"
COLOURS = ROOT / "results" / "06_colour_indices.csv"
DOCS = ROOT / "docs"

if "Inter" in font_manager.get_font_names():
    plt.rcParams["font.family"] = "Inter"

INK = "#1a1a1a"
MUTED = "#5b6670"
BLUE = "#2b6cb0"
ORANGE = "#c05621"

SHIFT_LABELS = {
    "random split (no shift)": "random split\n(test looks like training)",
    "bright -> faint": "trained on bright half,\ntested on faint half",
    "faint -> bright": "trained on faint half,\ntested on bright half",
}
SHIFT_ORDER = ["random split (no shift)", "bright -> faint", "faint -> bright"]

COLOUR_LABELS = {
    "random split": "random split",
    "bright -> faint": "bright half to faint half",
    "faint -> bright": "faint half to bright half",
}
COLOUR_ORDER = ["random split", "bright -> faint", "faint -> bright"]


def bare(ax):
    """Leave one axis and nothing else to look at."""
    ax.set_xlim(0, 100)
    ax.set_xticks([0, 20, 40, 60, 80, 100])
    ax.tick_params(axis="x", colors=MUTED, labelsize=9.5)
    ax.tick_params(axis="y", length=0)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(MUTED)


def baseline_mark(ax, value, y, half=0.3):
    """The dashed gate a bar has to pass: always answering the commonest class
    on that same test half."""
    ax.plot([value, value], [y - half, y + half],
            color=MUTED, linestyle="--", linewidth=1.2, zorder=3)


def number(ax, value, y, size):
    """At the end of the bar and inside it, because next to it the gate can run
    through the number."""
    ax.text(value - 1.0, y, f"{value:.0f}%", va="center", ha="right",
            color="white", fontsize=size, fontweight="bold", zorder=4)


def draw_shift(table):
    acc = [table.loc[k, "accuracy"] * 100 for k in SHIFT_ORDER]
    base = [table.loc[k, "baseline"] * 100 for k in SHIFT_ORDER]

    fig, ax = plt.subplots(figsize=(10, 4.0))
    ypos = list(range(len(SHIFT_ORDER)))
    ax.barh(ypos, acc, height=0.42, color=[BLUE, ORANGE, ORANGE])

    for y, value, b in zip(ypos, acc, base):
        number(ax, value, y, 13)
        baseline_mark(ax, b, y)

    ax.text(base[0] + 1.2, -0.45, "always guess \u201cgalaxy\u201d: "
            f"{min(base):.0f} to {max(base):.0f}%",
            color=MUTED, fontsize=10.5, ha="left", va="center")
    ax.set_yticks(ypos, [SHIFT_LABELS[k] for k in SHIFT_ORDER],
                  fontsize=10.5, color=INK)
    ax.invert_yaxis()
    bare(ax)
    ax.set_xlabel("Accuracy on the test half (%)", fontsize=10.5, color=MUTED)
    ax.set_title("Same model, same data, different split",
                 fontsize=14, color=INK, loc="left", pad=14)
    fig.tight_layout()
    return fig


def draw_colours(table):
    """Two feature sets, the same three splits. The third set in the table,
    colours plus r, is left out here so the picture stays readable; it is in
    the README table."""
    series = [("5 magnitudes", ORANGE), ("4 colours", BLUE)]
    height = 0.33

    fig, ax = plt.subplots(figsize=(10, 4.4))
    for row, scenario in enumerate(COLOUR_ORDER):
        for n, (features, colour) in enumerate(series):
            y = row + (n - 0.5) * height
            value = table.loc[(scenario, features), "accuracy"] * 100
            ax.barh([y], [value], height=height * 0.88, color=colour)
            number(ax, value, y, 11.5)
        baseline_mark(ax, table.loc[(scenario, "5 magnitudes"), "baseline"] * 100,
                      row, half=0.42)

    # Name the two series once, on the first pair of bars, instead of a legend.
    for n, (features, _) in enumerate(series):
        ax.text(1.5, (n - 0.5) * height, features, va="center", ha="left",
                color="white", fontsize=10.5, fontweight="bold")

    ax.set_yticks(range(len(COLOUR_ORDER)),
                  [COLOUR_LABELS[k] for k in COLOUR_ORDER],
                  fontsize=10.5, color=INK)
    ax.invert_yaxis()
    ax.set_ylim(len(COLOUR_ORDER) - 0.15, -0.6)
    bare(ax)
    ax.text(table.loc[(COLOUR_ORDER[-1], "5 magnitudes"), "baseline"] * 100 + 1.5,
            len(COLOUR_ORDER) - 0.45, "always guess \u201cgalaxy\u201d",
            color=MUTED, fontsize=10, ha="left", va="center")
    ax.set_xlabel("Accuracy on the test half (%)", fontsize=10.5, color=MUTED)
    ax.set_title("The same five numbers, subtracted instead of used raw",
                 fontsize=14, color=INK, loc="left", pad=14)
    fig.tight_layout()
    return fig


def main():
    missing = [p for p in (SHIFT, COLOURS) if not p.exists()]
    if missing:
        names = ", ".join(p.name for p in missing)
        sys.exit(f"Missing {names}. Run `python run.py 05` and `python run.py 06` first.")

    DOCS.mkdir(exist_ok=True)
    pairs = [
        (draw_shift(pd.read_csv(SHIFT, index_col=0)), DOCS / "shift.png"),
        (draw_colours(pd.read_csv(COLOURS, index_col=[0, 1])), DOCS / "colours.png"),
    ]
    for fig, out in pairs:
        fig.savefig(out, dpi=120, facecolor="white")
        plt.close(fig)
        print(f"Wrote {out} ({out.stat().st_size // 1024} KB)")


if __name__ == "__main__":
    main()
