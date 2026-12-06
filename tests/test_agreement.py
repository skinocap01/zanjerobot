import numpy as np
import pytest

from zanjerobot.ml import agreement as ag
from tests.test_overlay_figure import _write_store, frame, run_dir  # noqa: F401


def test_nesting_table_counts_agreement_in_both_directions(tmp_path, run_dir, frame):
    a = tmp_path / "mz.geojson"
    b = tmp_path / "zw.geojson"
    # a's single object sits inside b's; b has a second object a never drew.
    _write_store(a, "newsite_test_0707", [("object", 40, 50, -2, 2)], frame, "mz")
    _write_store(b, "newsite_test_0707",
                 [("object", 38, 52, -3, 3), ("object", 100, 110, -2, 2)], frame, "zw")
    t = ag.nesting_table(a, b, ["newsite_test_0707"], run_dir.parent)
    r = t.iloc[0]
    assert (r["n_a"], r["n_b"]) == (1, 2)
    assert r["agreed"] == 1
    assert r["a_only"] == 0
    assert r["b_only"] == 1


def test_nesting_table_counts_objects_landing_in_the_others_background(tmp_path,
                                                                      run_dir, frame):
    """The asymmetry that decides which store trains: an object inside the other
    annotator's BACKGROUND polygon is a known-wrong negative if that store is used."""
    a = tmp_path / "mz.geojson"
    b = tmp_path / "zw.geojson"
    _write_store(a, "newsite_test_0707", [("background", 30, 60, -5, 5)], frame, "mz")
    _write_store(b, "newsite_test_0707", [("object", 40, 50, -2, 2)], frame, "zw")
    r = ag.nesting_table(a, b, ["newsite_test_0707"], run_dir.parent).iloc[0]
    assert r["b_only_in_a_background"] == 1
    assert r["a_only_in_b_background"] == 0


def test_nesting_table_totals_across_groups(tmp_path, run_dir, frame):
    a = tmp_path / "mz.geojson"
    b = tmp_path / "zw.geojson"
    _write_store(a, "newsite_test_0707", [("object", 40, 50, -2, 2)], frame, "mz")
    _write_store(b, "newsite_test_0707", [("object", 38, 52, -3, 3)], frame, "zw")
    t = ag.nesting_table(a, b, ["newsite_test_0707"], run_dir.parent)
    assert list(t.columns) == list(ag.NESTING_COLUMNS)
    assert t["n_a"].sum() == 1 and t["agreed"].sum() == 1


def test_only_in_a_returns_the_audit_list_with_positions(tmp_path, run_dir, frame):
    a = tmp_path / "mz.geojson"
    b = tmp_path / "zw.geojson"
    _write_store(a, "newsite_test_0707",
                 [("object", 40, 50, -2, 2), ("object", 150, 160, -2, 2)], frame, "mz")
    _write_store(b, "newsite_test_0707", [("object", 38, 52, -3, 3)], frame, "zw")
    only = ag.only_in_a(a, b, "newsite_test_0707", run_dir.parent)
    assert len(only) == 1
    assert only[0]["s"] == pytest.approx(155.0, abs=1.0)
    assert only[0]["group"] == "newsite_test_0707"


def test_agreement_ignores_background_polygons_when_matching_objects(tmp_path,
                                                                    run_dir, frame):
    """Agreement is object-to-object. A b background polygon covering an a object must
    not be read as agreement."""
    a = tmp_path / "mz.geojson"
    b = tmp_path / "zw.geojson"
    _write_store(a, "newsite_test_0707", [("object", 40, 50, -2, 2)], frame, "mz")
    _write_store(b, "newsite_test_0707", [("background", 30, 60, -5, 5)], frame, "zw")
    r = ag.nesting_table(a, b, ["newsite_test_0707"], run_dir.parent).iloc[0]
    assert r["agreed"] == 0 and r["a_only"] == 1
    assert r["a_only_in_b_background"] == 1


def test_missing_store_yields_zero_counts_not_an_error(tmp_path, run_dir, frame):
    b = tmp_path / "zw.geojson"
    _write_store(b, "newsite_test_0707", [("object", 40, 50, -2, 2)], frame, "zw")
    r = ag.nesting_table(tmp_path / "absent.geojson", b, ["newsite_test_0707"],
                         run_dir.parent).iloc[0]
    assert r["n_a"] == 0 and r["n_b"] == 1 and r["b_only"] == 1
