"""Training-set filter: keep only windows two annotators labelled the SAME.

Measured 2026-09-03 on the real corpus, holding the evaluation set fixed and varying only
the training labels: training on the consensus subset beat training on one annotator's
full store by +0.208 (lda) and +0.225 (logreg) on a consensus test set, and still tied or
beat it on the OTHER annotator's full store — the test biased against it. It also detected
the polygons it never trained on BETTER, for three of four model classes.

The design constraint that shapes this function: a window the second annotator never
covered with ANY polygon is UNADJUDICATED, not a confirmed negative. Folding those into
background would manufacture false negatives out of the fact that someone did not look
there. They are dropped, and counted separately from real disagreements, because the two
mean different things and the operator needs to see both numbers.
"""
import json

import numpy as np
import pandas as pd
import pytest

from zanjerobot.ml import dataset as ds


def _store(path, feats):
    """feats: list of (class, ring). Ring is a list of [lon, lat]."""
    path.write_text(json.dumps({"type": "FeatureCollection", "features": [
        {"type": "Feature", "geometry": {"type": "Polygon", "coordinates": [ring]},
         "properties": {"class": cls, "group": "g"}} for cls, ring in feats]}))
    return path


def _box(lon0, lat0, d=0.002):
    return [[lon0, lat0], [lon0 + d, lat0], [lon0 + d, lat0 + d],
            [lon0, lat0 + d], [lon0, lat0]]


def _table(lats, lons, classes):
    n = len(lats)
    base = {"run": ["r"] * n, "side": ["port"] * n,
            "ping_start": list(range(n)), "ping_end": list(range(1, n + 1)),
            "samp_start": [0] * n, "samp_end": [9] * n,
            "centroid_lat": lats, "centroid_lon": lons,
            "s_along": [float(i) for i in range(n)],
            "depth": [1.0] * n, "ground_range": [3.0] * n, "n_signed": [0.0] * n,
            "class": classes, "group": ["g"] * n}
    for c in ds.ACOUSTIC:
        base.setdefault(c, [1.0] * n)
    return pd.DataFrame(base)


@pytest.fixture
def stores(tmp_path):
    """B agrees with A on one object and one background, calls A's second object
    BACKGROUND, and never covers A's third object at all."""
    a = _store(tmp_path / "a.geojson", [
        ("object", _box(-112.000, 33.000)),      # agreed object
        ("background", _box(-112.010, 33.000)),  # agreed background
        ("object", _box(-112.020, 33.000)),      # B says background -> disputed
        ("object", _box(-112.030, 33.000)),      # B never covers -> uncovered
    ])
    b = _store(tmp_path / "b.geojson", [
        ("object", _box(-112.000, 33.000)),
        ("background", _box(-112.010, 33.000)),
        ("background", _box(-112.020, 33.000)),
    ])
    return a, b


@pytest.fixture
def table():
    # one window inside each of the four A-polygons, in the same order
    return _table(lats=[33.001] * 4,
                  lons=[-111.999, -112.009, -112.019, -112.029],
                  classes=["object", "background", "object", "object"])


def test_keeps_only_the_rows_both_stores_label_identically(stores, table):
    a, b = stores

    out, stats = ds.consensus_filter(table, b)

    assert list(out["centroid_lon"]) == [-111.999, -112.009]
    assert list(out["class"]) == ["object", "background"]


def test_a_disagreement_is_dropped_and_counted_as_disputed(stores, table):
    """A says object, B says background. That is a real conflict — it belongs to
    adjudication, and this filter must abstain rather than pick a winner."""
    a, b = stores

    _, stats = ds.consensus_filter(table, b)

    assert stats["disputed"] == 1


def test_uncovered_is_counted_SEPARATELY_from_disputed(stores, table):
    """B drew nothing there. Not a disagreement — nobody adjudicated it. Reporting it
    as a conflict would overstate how much the annotators actually disagree."""
    a, b = stores

    _, stats = ds.consensus_filter(table, b)

    assert stats["uncovered"] == 1
    assert stats["disputed"] == 1, "the two must not be conflated"


def test_uncovered_object_is_NOT_relabelled_background(stores, table):
    """The failure that would quietly poison training: turning 'nobody looked' into a
    confirmed negative."""
    a, b = stores

    out, _ = ds.consensus_filter(table, b)

    assert -112.029 not in list(out["centroid_lon"]), "uncovered row must be dropped"
    assert (out["class"] == "background").sum() == 1, "no row was flipped to background"


def test_stats_report_the_kept_composition(stores, table):
    a, b = stores

    _, stats = ds.consensus_filter(table, b)

    assert stats["rows_in"] == 4
    assert stats["rows_out"] == 2
    assert stats["agreed_object"] == 1
    assert stats["agreed_background"] == 1


def test_row_order_and_columns_are_preserved(stores, table):
    """Downstream code indexes this frame positionally against oof arrays."""
    a, b = stores

    out, _ = ds.consensus_filter(table, b)

    assert list(out.columns) == list(table.columns)
    assert list(out.index) == [0, 1], "index must be reset, contiguous"


def test_identical_stores_keep_everything_that_is_covered(tmp_path, table):
    same = _store(tmp_path / "same.geojson", [
        ("object", _box(-112.000, 33.000)),
        ("background", _box(-112.010, 33.000)),
        ("object", _box(-112.020, 33.000)),
        ("object", _box(-112.030, 33.000)),
    ])

    out, stats = ds.consensus_filter(table, same)

    assert len(out) == 4
    assert stats["disputed"] == 0 and stats["uncovered"] == 0


def test_disjoint_store_keeps_nothing_and_says_why(tmp_path, table):
    """A store covering different ground must not silently yield an empty corpus with
    no explanation — every row is 'uncovered', and the count has to say so."""
    other = _store(tmp_path / "other.geojson", [("object", _box(-113.0, 34.0))])

    out, stats = ds.consensus_filter(table, other)

    assert len(out) == 0
    assert stats["uncovered"] == 4 and stats["disputed"] == 0
