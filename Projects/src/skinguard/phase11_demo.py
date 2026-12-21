"""Separate, label-blind demo rule. Never modify the study queue, labels or pilot archive."""

from copy import copy
from decimal import Decimal

from .phase11_archive import seal

SCORE_POLICY = "score50_fixed45_35_v2"


def score_band(rows):
    """Choose one of two fixed, closed intervals, using only first-round model scores."""
    if not rows:
        raise ValueError("Empty demonstration batch")
    delta = {
        r["id"]: abs(Decimal(str(r["prob"][r["main"]])) - Decimal(".5")) for r in rows
    }
    if len(delta) != len(rows) or any(not d.is_finite() or d > Decimal(".5") for d in delta.values()):
        raise ValueError("Invalid demonstration score")
    n0 = sum(d <= Decimal(".05") for d in delta.values())
    expanded = 20 * n0 < len(rows)
    width = Decimal(".15" if expanded else ".05")
    ids = sorted((k for k in delta if delta[k] <= width), key=lambda k: (delta[k], k))
    return dict(
        center=.5, width=float(width), ids=ids, base_count=n0,
        total=len(rows), expanded=expanded, policy=SCORE_POLICY,
    )


def demonstration(base):
    view=copy(base)
    view.band=score_band(list(base.rows.values()))
    view.base_run=base.run
    view.run=seal([SCORE_POLICY,base.run,view.band])
    return view
