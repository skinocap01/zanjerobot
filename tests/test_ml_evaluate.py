import json

import numpy as np
import pandas as pd
import pytest

from zanjerobot.ml import evaluate as ev


def test_pr_auc_matches_a_hand_computed_average_precision():
    """y ranked 1,0,1,0 by descending p. Average precision = mean of the precision at
    each positive's rank = (1/1 + 2/3) / 2 = 0.8333."""
    y = np.array([1, 0, 1, 0])
    p = np.array([0.9, 0.8, 0.7, 0.6])
    m = ev.window_metrics(y, p, threshold=0.65)
    assert m["pr_auc"] == pytest.approx((1.0 + 2.0 / 3.0) / 2.0, rel=1e-9)
    assert m["prevalence"] == 0.5 and m["n"] == 4
    assert m["precision"] == pytest.approx(2 / 3) and m["recall"] == 1.0


def test_window_metrics_ignores_unscored_rows():
    y = np.array([1, 0, 1, 0])
    p = np.array([0.9, 0.1, np.nan, np.nan])
    assert ev.window_metrics(y, p, 0.5)["n"] == 2


def test_window_metrics_single_class_returns_nan_not_a_crash():
    m = ev.window_metrics(np.zeros(5, int), np.linspace(0, 1, 5), 0.5)
    assert np.isnan(m["pr_auc"]) and m["n"] == 5


def test_choose_threshold_max_f1_beats_its_neighbours():
    y = np.array([0, 0, 0, 1, 1, 1])
    p = np.array([0.1, 0.2, 0.3, 0.7, 0.8, 0.9])
    thr = ev.choose_threshold(y, p, "max_f1")
    assert 0.3 < thr <= 0.7
    assert ev.window_metrics(y, p, thr)["f1"] == 1.0


def test_choose_threshold_recall_at_least_meets_the_floor():
    rng = np.random.default_rng(0)
    y = (rng.random(400) < 0.2).astype(int)
    p = np.clip(0.5 * y + rng.normal(0, 0.25, 400), 0, 1)
    thr = ev.choose_threshold(y, p, "recall_at_least", recall_at_least=0.8)
    assert ev.window_metrics(y, p, thr)["recall"] >= 0.8


def test_choose_threshold_rejects_unknown_policy():
    with pytest.raises(ValueError, match="policy"):
        ev.choose_threshold(np.array([0, 1]), np.array([0.1, 0.9]), "vibes")


def test_choose_threshold_fixed_returns_the_configured_value_whatever_the_scores():
    """`fixed` is set OUTSIDE training (2026-10-04: from the blinded adjudication grid),
    so the training scores must not move it."""
    y = np.array([0, 0, 0, 1, 1, 1])
    p = np.array([0.1, 0.2, 0.3, 0.7, 0.8, 0.9])
    assert ev.choose_threshold(y, p, "fixed", fixed=0.063) == 0.063
    assert ev.choose_threshold(np.zeros(3, int), np.zeros(3), "fixed", fixed=0.2) == 0.2


@pytest.mark.parametrize("bad", [None, 0.0, 1.0, -0.1, 1.5, float("nan")])
def test_choose_threshold_fixed_refuses_a_missing_or_impossible_value(bad):
    with pytest.raises(ValueError, match="threshold_fixed"):
        ev.choose_threshold(np.array([0, 1]), np.array([0.1, 0.9]), "fixed", fixed=bad)


def test_covered_extent_merges_overlapping_window_intervals():
    """Four windows at 1 m spacing, each 2 m wide -> union is 5 m, not 8."""
    assert ev.covered_extent_m([0.0, 1.0, 2.0, 3.0], 2.0) == pytest.approx(5.0)
    # a gap wider than the window is NOT counted
    assert ev.covered_extent_m([0.0, 100.0], 2.0) == pytest.approx(4.0)


def _planted(tmp_path):
    """Two object polygons 500 m apart; a detectable cluster in the first, a
    false-positive cluster in open water, and nothing in the second."""
    from zanjerobot.core.object_features import load_label_polys
    poly = lambda lon0, lat0: [[lon0, lat0], [lon0 + 1e-3, lat0], [lon0 + 1e-3, lat0 + 1e-3],
                               [lon0, lat0 + 1e-3], [lon0, lat0]]
    p = tmp_path / "labels.geojson"
    p.write_text(json.dumps({"type": "FeatureCollection", "features": [
        {"type": "Feature", "geometry": {"type": "Polygon", "coordinates": [poly(-112.0, 33.0)]},
         "properties": {"class": "object", "group": "r"}},
        {"type": "Feature", "geometry": {"type": "Polygon", "coordinates": [poly(-112.0, 33.02)]},
         "properties": {"class": "object", "group": "r"}}]}))
    rows = [
        # two touching windows INSIDE object polygon 0 -> one true detection
        (0, 10, 0, 20, 33.0005, -111.9995, 0.0),
        (5, 15, 10, 30, 33.0005, -111.9995, 1.0),
        # two touching windows in open water -> one false-positive cluster
        (900, 910, 0, 20, 33.010, -111.9995, 900.0),
        (905, 915, 10, 30, 33.010, -111.9995, 901.0),
    ]
    df = pd.DataFrame({
        "run": ["r"] * 4, "side": ["port"] * 4,
        "ping_start": [r[0] for r in rows], "ping_end": [r[1] for r in rows],
        "samp_start": [r[2] for r in rows], "samp_end": [r[3] for r in rows],
        "centroid_lat": [r[4] for r in rows], "centroid_lon": [r[5] for r in rows],
        "s_along": [r[6] for r in rows], "ground_range": [3.0] * 4,
    })
    return df, load_label_polys(p)


def test_object_metrics_on_planted_clusters(tmp_path):
    df, polys = _planted(tmp_path)
    m = ev.object_metrics(df, np.full(4, 0.9), 0.5, label_polys=polys, min_windows=2)
    assert m["n_object_polys"] == 2
    assert m["n_detections"] == 2
    assert m["n_hit"] == 1 and m["hit_rate"] == pytest.approx(0.5)
    assert m["n_fp_clusters"] == 1
    # labeled extent = union of [s-1, s+1] over s in {0,1,900,901} = 3 + 3 = 6 m
    assert m["labeled_extent_m"] == pytest.approx(6.0)
    assert m["fp_per_100m"] == pytest.approx(100.0 * 1 / 6.0)


def test_object_metrics_extent_counts_only_scored_rows(tmp_path):
    """fp_per_100m must charge false positives only against extent where an FP is
    POSSIBLE: a window with non-finite p (never held out by any fold, or degenerate
    features) can never produce a cluster, so its metres must not dilute the rate.
    Previously the denominator used ALL rows' s_along, unmasked."""
    df, polys = _planted(tmp_path)
    p = np.array([0.9, 0.9, np.nan, np.nan])
    m = ev.object_metrics(df, p, 0.5, label_polys=polys, min_windows=2)
    # union of [s-1, s+1] over the SCORED rows s in {0, 1} = 3 m; the unscored
    # open-water pair (s = 900, 901) contributes nothing
    assert m["labeled_extent_m"] == pytest.approx(3.0)
    assert m["n_fp_clusters"] == 0                     # NaN p never clusters


def test_object_metrics_hit_is_by_member_window_not_weighted_centroid(tmp_path):
    """A cluster spanning a concave (U-shaped) object polygon can put its
    probability-weighted centroid OUTSIDE the polygon; under the old
    centroid-in-polygon rule the same genuine detection then counted as a miss AND
    a false positive — a double penalty from one correct detection. A detection
    hits every object polygon containing at least one MEMBER window's centroid
    (the members are what was actually detected)."""
    from zanjerobot.core.object_features import load_label_polys
    ring = [[-0.0002, -0.0003], [0.0012, -0.0003], [0.0012, 0.0003],
            [0.0008, 0.0003], [0.0008, -0.0001], [0.0002, -0.0001],
            [0.0002, 0.0003], [-0.0002, 0.0003], [-0.0002, -0.0003]]
    path = tmp_path / "labels.geojson"
    path.write_text(json.dumps({"type": "FeatureCollection", "features": [
        {"type": "Feature", "geometry": {"type": "Polygon", "coordinates": [ring]},
         "properties": {"class": "object", "group": "r"}}]}))
    polys = load_label_polys(path)
    # two touching windows at the U's arm tips (lon 0.0 and 0.001, lat 0.0) with
    # equal p -> one cluster whose weighted centroid (lon 0.0005, lat 0.0) falls
    # in the notch, outside the polygon
    df = pd.DataFrame({
        "run": ["r"] * 2, "side": ["port"] * 2,
        "ping_start": [0, 5], "ping_end": [10, 15],
        "samp_start": [0, 10], "samp_end": [20, 30],
        "centroid_lat": [0.0, 0.0], "centroid_lon": [0.0, 0.001],
        "s_along": [0.0, 1.0], "ground_range": [3.0] * 2,
    })
    m = ev.object_metrics(df, np.array([0.9, 0.9]), 0.5, label_polys=polys,
                          min_windows=2)
    assert m["n_detections"] == 1
    assert m["n_hit"] == 1
    assert m["n_fp_clusters"] == 0


def test_object_metrics_reachable_rate_never_exceeds_one(tmp_path):
    """The member-window hit rule can genuinely credit an UNREACHABLE polygon (a
    1-window polygon whose window joins a neighbouring object's cluster). Such a
    hit belongs in hit_rate — the object WAS detected — but not in
    hit_rate_reachable's numerator, whose denominator excludes that polygon; mixing
    them produced a rate of 31/30 on the real corpus. Numerator and denominator
    must come from the same set."""
    from zanjerobot.core.object_features import load_label_polys
    poly = lambda lon0, lat0: [[lon0, lat0], [lon0 + 1e-3, lat0], [lon0 + 1e-3, lat0 + 1e-3],
                               [lon0, lat0 + 1e-3], [lon0, lat0]]
    path = tmp_path / "labels.geojson"
    path.write_text(json.dumps({"type": "FeatureCollection", "features": [
        {"type": "Feature", "geometry": {"type": "Polygon", "coordinates": [poly(-112.0, 33.0)]},
         "properties": {"class": "object", "group": "r"}},     # A: 2 windows -> reachable
        {"type": "Feature", "geometry": {"type": "Polygon", "coordinates": [poly(-112.0, 33.001)]},
         "properties": {"class": "object", "group": "r"}},     # B: 1 window -> unreachable
    ]}))
    # three touching windows forming ONE cluster: two in A, one in B
    df = pd.DataFrame({
        "run": ["r"] * 3, "side": ["port"] * 3,
        "ping_start": [0, 5, 10], "ping_end": [10, 15, 20],
        "samp_start": [0, 10, 20], "samp_end": [20, 30, 40],
        "centroid_lat": [33.0005, 33.0005, 33.0015],
        "centroid_lon": [-111.9995, -111.9995, -111.9995],
        "s_along": [0.0, 1.0, 2.0], "ground_range": [3.0] * 3,
    })
    m = ev.object_metrics(df, np.array([0.9, 0.9, 0.9]), 0.5,
                          label_polys=load_label_polys(path), min_windows=2)
    assert m["n_hit"] == 2                                 # both objects detected
    assert m["hit_rate"] == pytest.approx(1.0)             # 2/2 polygons
    assert m["n_object_polys_reachable"] == 1              # only A is reachable
    assert m["hit_rate_reachable"] == pytest.approx(1.0)   # 1 reachable, 1 hit — never 2/1
    assert m["n_hit_reachable"] == 1                       # the numerator, printable as 1/1


def test_object_metrics_reports_zero_detections_cleanly(tmp_path):
    df, polys = _planted(tmp_path)
    m = ev.object_metrics(df, np.full(4, 0.1), 0.9, label_polys=polys, min_windows=2)
    assert m["n_detections"] == 0 and m["n_hit"] == 0 and m["hit_rate"] == 0.0
    assert m["n_fp_clusters"] == 0 and m["fp_per_100m"] == 0.0


def test_object_metrics_reports_reachable_hit_rate_excluding_structurally_unhittable_polys(tmp_path):
    """I4: a polygon with fewer than min_windows rows present in df at all can never
    produce a detection cluster (cluster_windows enforces min_windows), so counting
    it in hit_rate's denominator understates what the detector can possibly achieve.
    hit_rate_reachable restricts the denominator to polygons that are structurally
    capable of being hit, WITHOUT replacing the original (conservative) hit_rate."""
    from zanjerobot.core.object_features import load_label_polys
    poly = lambda lon0, lat0: [[lon0, lat0], [lon0 + 1e-3, lat0], [lon0 + 1e-3, lat0 + 1e-3],
                               [lon0, lat0 + 1e-3], [lon0, lat0]]
    p = tmp_path / "labels.geojson"
    p.write_text(json.dumps({"type": "FeatureCollection", "features": [
        {"type": "Feature", "geometry": {"type": "Polygon", "coordinates": [poly(-112.0, 33.0)]},
         "properties": {"class": "object", "group": "r"}},    # HIT: 2 windows, both p>=thr
        {"type": "Feature", "geometry": {"type": "Polygon", "coordinates": [poly(-112.0, 33.02)]},
         "properties": {"class": "object", "group": "r"}},    # REACHABLE but MISSED: 2 windows, p<thr
        {"type": "Feature", "geometry": {"type": "Polygon", "coordinates": [poly(-112.0, 33.04)]},
         "properties": {"class": "object", "group": "r"}},    # UNREACHABLE: only 1 window at all
    ]}))
    rows = [
        (0, 10, 0, 20, 33.0005, -111.9995, 0.0, 0.9),
        (5, 15, 10, 30, 33.0005, -111.9995, 1.0, 0.9),
        (200, 210, 0, 20, 33.0205, -111.9995, 200.0, 0.1),
        (205, 215, 10, 30, 33.0205, -111.9995, 201.0, 0.1),
        (400, 410, 0, 20, 33.0405, -111.9995, 400.0, 0.9),
    ]
    df = pd.DataFrame({
        "run": ["r"] * 5, "side": ["port"] * 5,
        "ping_start": [r[0] for r in rows], "ping_end": [r[1] for r in rows],
        "samp_start": [r[2] for r in rows], "samp_end": [r[3] for r in rows],
        "centroid_lat": [r[4] for r in rows], "centroid_lon": [r[5] for r in rows],
        "s_along": [r[6] for r in rows], "ground_range": [3.0] * 5,
    })
    p_arr = np.array([r[7] for r in rows])
    m = ev.object_metrics(df, p_arr, 0.5, label_polys=load_label_polys(p), min_windows=2)
    assert m["n_object_polys"] == 3
    assert m["n_hit"] == 1
    assert m["hit_rate"] == pytest.approx(1 / 3)
    assert m["n_object_polys_reachable"] == 2          # the 1-window polygon is excluded
    assert m["hit_rate_reachable"] == pytest.approx(1 / 2)


def test_ablation_table_always_reports_all_three_feature_sets():
    from zanjerobot.ml import dataset as ds
    from zanjerobot.ml.cv import Split
    rng = np.random.default_rng(0)
    n = 300
    y = (rng.random(n) < 0.2).astype(int)
    data = {"class": np.where(y == 1, "object", "background"),
            "group": ["r"] * n, "s_along": np.arange(n, dtype=float)}
    for c in ds.ACOUSTIC:
        data[c] = rng.normal(size=n) + y * 1.5
    for c in ds.CONTEXT:
        data[c] = rng.normal(size=n)
    df = pd.DataFrame(data)
    idx = np.arange(n)
    split = Split([(idx[(idx % 3) != b], idx[(idx % 3) == b]) for b in range(3)],
                  "s_along-blocks", "within-survey-spatial")
    tbl = ev.ablation_table(df, split)
    assert list(tbl["feature_set"]) == ["full", "acoustic", "context"]
    # Compare against the feature sets themselves: the point of the test is that all
    # three are reported with their true widths, not that the widths are 20/17/3.
    assert list(tbl["n_features"]) == [len(ds.FEATURE_SETS[k])
                                       for k in ("full", "acoustic", "context")]
    assert (tbl["scope"] == "within-survey-spatial").all()
    # the acoustic signal is planted, the context columns are pure noise
    assert tbl.loc[tbl.feature_set == "acoustic", "pr_auc"].iloc[0] > \
           tbl.loc[tbl.feature_set == "context", "pr_auc"].iloc[0]
    assert (tbl["n_dropped_nonfinite"] == 0).all()


def test_ablation_table_drops_only_its_own_sets_nonfinite_rows_under_vgg19():
    """train-detector's non-finite drop (cli.py, ~925) runs over the MODEL's OWN
    training columns only -- for a vgg19/linear_probe model that is v000..v511, never
    the hand features. A hand-feature column like glcm_entropy can still carry NaN on
    a degenerate window, so `full`/`acoustic` here must not crash on it; they drop
    their own non-finite rows and report the count. `context` has no such column and
    must report 0 dropped, unaffected."""
    from zanjerobot.ml import dataset as ds
    from zanjerobot.ml.cv import Split
    rng = np.random.default_rng(0)
    n = 150
    y = (rng.random(n) < 0.3).astype(int)
    data = {"class": np.where(y == 1, "object", "background"),
            "group": ["r"] * n, "s_along": np.arange(n, dtype=float)}
    for c in ds.ACOUSTIC:
        data[c] = rng.normal(size=n) + y * 1.5
    for c in ds.CONTEXT:
        data[c] = rng.normal(size=n)
    df = pd.DataFrame(data)
    nan_rows = [3, 17, 40, 101]
    df.loc[nan_rows, "glcm_entropy"] = np.nan          # in ACOUSTIC, hence in FULL too
    idx = np.arange(n)
    split = Split([(idx[(idx % 3) != b], idx[(idx % 3) == b]) for b in range(3)],
                  "s_along-blocks", "within-survey-spatial")

    tbl = ev.ablation_table(df, split, kinds=("linear_probe",))

    assert len(tbl) == 3
    by_set = {r["feature_set"]: r for _, r in tbl.iterrows()}
    assert by_set["full"]["n_dropped_nonfinite"] == len(nan_rows)
    assert by_set["acoustic"]["n_dropped_nonfinite"] == len(nan_rows)
    assert by_set["context"]["n_dropped_nonfinite"] == 0
    assert by_set["context"]["n"] == n                 # context untouched: all n scored
    assert by_set["full"]["n"] == n - len(nan_rows)     # every surviving subset row scored


def test_ablation_table_accepts_the_models_own_vgg19_set_as_a_fourth_row():
    """2026-09-29 brief: train-detector appends the model's OWN feature_set to the
    three hand sets when it isn't already one of them (vgg19 -> 4 rows). ablation_table
    itself is generic over feature_sets -- dataset.FEATURE_SETS already has a 'vgg19'
    entry -- so passing it through must just work, with its own 512-wide v000..v511
    design matrix fit and scored like any other set."""
    from zanjerobot.ml import dataset as ds
    from zanjerobot.ml.cv import Split
    rng = np.random.default_rng(0)
    n = 300
    y = (rng.random(n) < 0.2).astype(int)
    data = {"class": np.where(y == 1, "object", "background"),
            "group": ["r"] * n, "s_along": np.arange(n, dtype=float)}
    for c in ds.ACOUSTIC:
        data[c] = rng.normal(size=n) + y * 1.5
    for c in ds.CONTEXT:
        data[c] = rng.normal(size=n)
    for c in ds.FEATURE_SETS["vgg19"]:
        data[c] = rng.normal(size=n) + y * 1.5
    df = pd.DataFrame(data)
    idx = np.arange(n)
    split = Split([(idx[(idx % 3) != b], idx[(idx % 3) == b]) for b in range(3)],
                  "s_along-blocks", "within-survey-spatial")

    tbl = ev.ablation_table(df, split, kinds=("linear_probe",),
                            feature_sets=("full", "acoustic", "context", "vgg19"))

    assert len(tbl) == 4
    assert list(tbl["feature_set"]) == ["full", "acoustic", "context", "vgg19"]
    by_set = {r["feature_set"]: r for _, r in tbl.iterrows()}
    assert by_set["vgg19"]["n_features"] == len(ds.FEATURE_SETS["vgg19"]) == 512


# ---------------------------------------------------------------------------
# Nested operating points: no threshold ever decides the rows it was fit on
# ---------------------------------------------------------------------------

def _folds_with_thresholds(n=40):
    from zanjerobot.ml.model import FoldFit
    return [FoldFit(pipeline=None, calibrator=None, held_out_group="a",
                    test_idx=np.arange(0, n // 2), threshold=0.2),
            FoldFit(pipeline=None, calibrator=None, held_out_group="b",
                    test_idx=np.arange(n // 2, n), threshold=0.8)]


def test_nested_predictions_apply_each_folds_own_threshold():
    n = 40
    p = np.full(n, 0.5)
    yhat = ev.nested_predictions(np.zeros(n, int), p, _folds_with_thresholds(n))
    # p = 0.5 clears fold a's 0.2 but not fold b's 0.8
    assert yhat[: n // 2].tolist() == [1] * (n // 2)
    assert yhat[n // 2:].tolist() == [0] * (n // 2)


def test_nested_predictions_mark_unscored_rows_minus_one():
    """A row no fold scored is excluded, not counted as a miss — the same rule
    window_metrics uses for non-finite p."""
    n = 40
    p = np.full(n, 0.5)
    p[3] = np.nan
    yhat = ev.nested_predictions(np.zeros(n, int), p, _folds_with_thresholds(n))
    assert yhat[3] == -1


def test_nested_window_metrics_exclude_unscored_rows_and_report_the_mode():
    n = 40
    rng = np.random.default_rng(0)
    y = (np.arange(n) % 4 == 0).astype(int)
    p = np.clip(y * 0.6 + rng.normal(0, 0.1, n) + 0.2, 0.01, 0.99)
    p[5] = np.nan
    m = ev.nested_window_metrics(y, p, _folds_with_thresholds(n))
    assert m["n"] == n - 1
    assert m["threshold_mode"] == "nested-per-fold"
    assert m["n_folds"] == 2
    assert m["thresholds"] == [0.2, 0.8]
    assert 0.0 <= m["precision"] <= 1.0 and 0.0 <= m["recall"] <= 1.0
    assert m["tp"] + m["fn"] == int(y[np.isfinite(p)].sum())


def test_nested_window_metrics_keep_the_keys_downstream_consumers_read():
    """_fmt_window and report_panel.detections_panel_html both index metrics.window
    for these keys; a missing one is a KeyError in the CLI or a blank in the report."""
    n = 40
    y = (np.arange(n) % 4 == 0).astype(int)
    p = np.clip(y * 0.6 + 0.2, 0.01, 0.99)
    m = ev.nested_window_metrics(y, p, _folds_with_thresholds(n))
    for k in ("pr_auc", "roc_auc", "precision", "recall", "f1", "threshold", "n",
              "prevalence"):
        assert k in m, k
    assert m["threshold"] == pytest.approx(0.5)   # median of [0.2, 0.8]
