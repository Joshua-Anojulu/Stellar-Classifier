"""The two pictures in the README have to say which bar is which."""

from tools import make_figure


def test_each_bar_is_named_after_what_was_trained_on_and_what_was_tested():
    for scenario in ("bright -> faint", "faint -> bright"):
        learned, asked = scenario.split(" -> ")
        trained, tested = make_figure.SHIFT_LABELS[scenario].split(",")
        assert trained == f"trained on {learned} half" and tested.strip() == f"tested on {asked} half"
        assert make_figure.COLOUR_LABELS[scenario] == f"{learned} half to {asked} half"
    assert sorted(make_figure.SHIFT_ORDER) == sorted(make_figure.SHIFT_LABELS)
    assert sorted(make_figure.COLOUR_ORDER) == sorted(make_figure.COLOUR_LABELS)
