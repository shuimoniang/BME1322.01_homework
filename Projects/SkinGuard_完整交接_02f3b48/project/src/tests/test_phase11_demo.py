import random

import pytest

from skinguard.phase11_decision import in_band
from skinguard.phase11_demo import score_band


def row(case_id, probability, **extra):
    return {"id": case_id, "main": "frozen", "prob": {"frozen": probability}, **extra}


def test_score_band_includes_both_five_percent_endpoints():
    result = score_band([row("low", 0.45), row("center", 0.5), row("high", 0.55)])
    assert result["center"] == 0.5 and result["width"] == 0.05
    assert result["ids"] == ["center", "high", "low"]
    assert result["base_count"] == 3 and not result["expanded"]
    assert in_band(0.45, result) and in_band(0.55, result)
    assert not in_band(0.449999, result) and not in_band(0.550001, result)


def test_exactly_five_percent_does_not_expand():
    rows = [row(f"inside-{i}", .5 + (i % 2) * .02) for i in range(5)]
    rows += [row(f"outside-{i}", .6 + i * .003) for i in range(95)]
    result = score_band(rows)
    assert result["total"] == 100 and result["base_count"] == 5
    assert not result["expanded"] and result["width"] == .05
    assert len(result["ids"]) == 5


def test_less_than_five_percent_switches_to_fixed_wide_band():
    rows = [row("low-edge", .35), row("inside-low", .36), row("outside-low", .34),
            row("high-edge", .65), row("inside-high", .64), row("outside-high", .66),
            row("center", .5)] + [row(f"far-{i}", .8 + i * .01) for i in range(14)]
    result = score_band(rows)
    assert result["base_count"] == 1 and result["expanded"]
    assert result["width"] == pytest.approx(.15)
    assert set(result["ids"]) == {"low-edge", "inside-low", "high-edge", "inside-high", "center"}
    assert in_band(.35, result) and in_band(.65, result)
    assert not in_band(.349999, result) and not in_band(.650001, result)


def test_wide_band_has_fixed_edges_and_includes_every_tie():
    rows = [row("c", .5), row("a", .35), row("b", .65), row("a2", .35), row("b2", .65)] + [
        row(f"far-{i}", .8 + i * .01) for i in range(16)
    ]
    result = score_band(rows)
    assert result["expanded"] and result["width"] == pytest.approx(.15)
    assert set(result["ids"]) == {"a", "a2", "b", "b2", "c"}


def test_score_band_is_order_independent_and_label_independent():
    rows = [row("d", .48, malignant=True), row("b", .52, malignant=False),
            row("a", .5, malignant="hidden"), row("c", .6, malignant=None)]
    expected = score_band(rows)
    shuffled = rows[:]
    random.Random(42).shuffle(shuffled)
    assert score_band(shuffled) == expected
    changed_labels = [dict(r, malignant="changed") for r in rows]
    assert score_band(changed_labels) == expected


@pytest.mark.parametrize("bad", [
    [], [row("nan", float("nan"))], [row("inf", float("inf"))],
    [row("negative", -.01)], [row("above-one", 1.01)],
    [row("duplicate", .5), row("duplicate", .51)],
    [{"id": "missing-main", "main": "missing", "prob": {"other": .5}}],
])
def test_empty_and_invalid_scores_are_rejected(bad):
    with pytest.raises((KeyError, ValueError)):
        score_band(bad)
