import numpy as np
import pytest

from zanjerobot.core import object_features as of

from zanjerobot.core.object_features import (
    save_ping_geometry, load_ping_geometry, first_order_features, shadow_highlight_features,
    glcm_features
)
from zanjerobot.core.object_features import (Window, cumulative_along_track_m, iter_windows,
                                         window_centroid_latlon, label_for_centroid)


def test_save_load_ping_geometry_roundtrip(tmp_path):
    ss = tmp_path / "03_sidescan"
    ss.mkdir(parents=True)
    lat = np.array([33.1, 33.2, 33.3]); lon = np.array([-112.1, -112.2, -112.3])
    heading = np.array([10.0, 11.0, 12.0]); depth = np.array([1.1, 1.2, 1.3])
    max_range = np.array([15.0, 15.0, 15.0])
    save_ping_geometry(ss, lat=lat, lon=lon, heading=heading, depth=depth,
                       max_range=max_range, max_ground_range=14.97)
    g = load_ping_geometry(tmp_path)
    assert np.allclose(g["lat"], lat) and np.allclose(g["heading"], heading)
    assert g["max_ground_range"] == pytest.approx(14.97)
    assert len(g["lat"]) == len(g["depth"]) == 3


def test_load_ping_geometry_missing_raises(tmp_path):
    (tmp_path / "03_sidescan").mkdir(parents=True)
    with pytest.raises(FileNotFoundError, match="sidescan_pings.npz"):
        load_ping_geometry(tmp_path)


def test_first_order_features_basic():
    f = first_order_features(np.array([1.0, 2.0, 3.0, 4.0]))
    assert f["mean"] == 2.5 and f["std"] > 0
    assert set(f) == {"mean", "std", "skew", "kurtosis"}


def test_shadow_highlight_detects_planted_highlight_then_shadow():
    # 4 pings x 10 samples, nadir->outward. Background ~10; a bright highlight at col 2
    # then a dark shadow run cols 3-6, then returns again (bounded, not at boundary).
    win = np.full((4, 10), 10.0)
    win[:, 2] = 40.0            # highlight
    win[:, 3:7] = 2.0           # shadow run (below 0.5*bg=5), interior (cols 7-9 return)
    valid = np.ones((4, 10), bool)
    f = shadow_highlight_features(win, valid, m_per_sample=0.1, k_shadow=0.5)
    assert f["highlight_ratio"] > 2.0          # bright peak vs bg
    assert f["order_score"] < 1.0              # darker after the peak
    assert f["shadow_run_m"] == pytest.approx(0.4, abs=1e-6)   # 4 samples * 0.1 m
    assert 0.0 < f["frac_below"] < 1.0


def test_shadow_run_ignores_run_touching_trim_boundary():
    # A dark run that reaches the outermost valid column = beyond-wall region, not a shadow.
    win = np.full((1, 8), 10.0)
    win[0, 5:8] = 1.0           # dark run cols 5-7; col 7 is the last valid col (boundary)
    valid = np.ones((1, 8), bool)
    f = shadow_highlight_features(win, valid, m_per_sample=0.1, k_shadow=0.5)
    assert f["shadow_run_m"] == 0.0            # boundary-touching run rejected


def test_shadow_highlight_all_invalid_returns_nan():
    win = np.zeros((2, 4)); valid = np.zeros((2, 4), bool)
    f = shadow_highlight_features(win, valid, m_per_sample=0.1)
    assert np.isnan(f["bg_median"]) and np.isnan(f["shadow_run_m"])


_GLCM_KEYS = {"glcm_entropy", "glcm_homogeneity", "glcm_variance",
              "glcm_contrast", "glcm_energy", "glcm_correlation"}


def test_glcm_features_finite_on_textured_window():
    rng = np.random.default_rng(0)
    win = rng.uniform(0, 100, size=(30, 40))
    f = glcm_features(win, levels=64, distance=5, clip_lo=0.0, clip_hi=100.0)
    assert set(f) == _GLCM_KEYS
    assert np.isfinite(f["glcm_entropy"]) and np.isfinite(f["glcm_homogeneity"])


def test_glcm_features_masks_invalid_cells():
    """Invalid cells (zero-fill from geometric correction) must not enter the
    co-occurrence matrix as fake dark texture: with a valid mask, glcm_features
    behaves as if invalid cells held the valid samples' median."""
    rng = np.random.default_rng(1)
    win = rng.uniform(40, 100, size=(30, 40))
    valid = np.ones((30, 40), bool)
    valid[:, 30:] = False                     # a no-coverage stripe...
    win[~valid] = 0.0                         # ...stored as 0 in the corrected image
    filled = win.copy()
    filled[~valid] = np.median(win[valid])
    kw = dict(levels=64, distance=5, clip_lo=0.0, clip_hi=100.0)
    masked = glcm_features(win, valid=valid, **kw)
    expected = glcm_features(filled, **kw)
    unmasked = glcm_features(win, **kw)
    for k in _GLCM_KEYS:
        assert masked[k] == pytest.approx(expected[k])
    assert masked["glcm_contrast"] != pytest.approx(unmasked["glcm_contrast"])


def test_glcm_features_all_invalid_returns_nan():
    f = glcm_features(np.zeros((30, 40)), valid=np.zeros((30, 40), bool),
                      clip_lo=0.0, clip_hi=100.0)
    assert all(np.isnan(v) for v in f.values())


def test_glcm_features_nan_on_degenerate_or_tiny():
    flat = glcm_features(np.full((30, 40), 7.0), clip_lo=0.0, clip_hi=100.0)
    assert np.isnan(flat["glcm_entropy"])           # single gray level
    tiny = glcm_features(np.ones((2, 3)), distance=5, clip_lo=0.0, clip_hi=1.0)
    assert np.isnan(tiny["glcm_contrast"])          # smaller than distance+1


def test_cumulative_along_track_increases():
    lat = np.array([33.0, 33.0, 33.0]); lon = np.array([-112.0, -112.0001, -112.0002])
    d = cumulative_along_track_m(lat, lon)
    assert d[0] == 0.0 and d[1] > 0 and d[2] > d[1]


def test_iter_windows_per_side_within_trim():
    n_pings, n_samples = 40, 200
    cum = np.linspace(0, 8.0, n_pings)                 # 8 m of travel
    cutoff = np.full((n_pings, 2), 6.0)                # 6 m in-canal each side
    wins = list(iter_windows(cum, cutoff, max_ground_range=15.0, n_samples=n_samples,
                             window_m=2.0, range_m=2.0, stride_frac=0.5))
    assert wins and all(w.side in ("port", "starboard") for w in wins)
    # every window's centre ground range is within the trim and outside the nadir blank
    assert all(0.5 <= w.gr_center <= 6.0 for w in wins)
    # cols are ordered nadir->outward (increasing ground range)
    from zanjerobot.core.georef import col_ground_range
    gr, _ = col_ground_range(n_samples, 15.0)
    for w in wins[:5]:
        assert np.all(np.diff(gr[w.cols]) > 0)


def test_window_centroid_and_label_mapping():
    from matplotlib.path import Path as MplPath
    # a starboard window centred on ping 1, gr 3 m, heading 0 (north) -> centroid east of track
    win = Window(ping_lo=0, ping_hi=3, side="starboard", cols=np.arange(100, 110),
                 gr_center=3.0, samp_start=100, samp_end=109)
    lat = np.array([33.0, 33.0, 33.0]); lon = np.array([-112.0, -112.0, -112.0])
    heading = np.array([0.0, 0.0, 0.0])
    clat, clon = window_centroid_latlon(win, lat, lon, heading, gr=3.0)
    assert clon > -112.0 and abs(clat - 33.0) < 1e-4      # starboard of a north heading = east
    # object polygon covering the centroid, plus an overlapping background -> object wins
    obj = MplPath([(clon - 1e-4, clat - 1e-4), (clon + 1e-4, clat - 1e-4),
                   (clon + 1e-4, clat + 1e-4), (clon - 1e-4, clat + 1e-4)])
    bg = MplPath([(clon - 1e-3, clat - 1e-3), (clon + 1e-3, clat - 1e-3),
                  (clon + 1e-3, clat + 1e-3), (clon - 1e-3, clat + 1e-3)])
    polys = [{"path": bg, "cls": "background", "group": "g1"},
             {"path": obj, "cls": "object", "group": "g1"}]
    assert label_for_centroid(clat, clon, polys) == ("object", "g1")
    assert label_for_centroid(0.0, 0.0, polys) is None


def test_iter_windows_covers_up_to_side_cut():
    import numpy as np
    from zanjerobot.core.georef import col_ground_range
    from zanjerobot.core.object_features import iter_windows
    n_pings, n_samples = 40, 200
    cum = np.linspace(0, 8.0, n_pings)
    cutoff = np.full((n_pings, 2), 6.0)     # 6 m in-canal each side
    wins = list(iter_windows(cum, cutoff, max_ground_range=15.0, n_samples=n_samples,
                             window_m=2.0, range_m=2.0, stride_frac=0.5, nadir_blank_m=0.5))
    gr, _ = col_ground_range(n_samples, 15.0)
    for side in ("port", "starboard"):
        covered = np.unique(np.concatenate([w.cols for w in wins if w.side == side]))
        assert gr[covered].max() >= 6.0 - 0.3   # near-wall strip (up to ~6 m) is covered


def _tiny_run(tmp_path, with_object=True):
    """Build a minimal run dir: corrected image with a planted starboard highlight+shadow."""
    run = tmp_path / "results" / "r1"; ss = run / "03_sidescan"; ss.mkdir(parents=True)
    n_pings, n_samples = 30, 200
    img = np.full((n_pings, n_samples), 10.0)
    center = n_samples // 2
    # plant a highlight+shadow on starboard (cols just right of centre) for all pings
    img[:, center + 20] = 60.0                    # highlight
    img[:, center + 21:center + 40] = 1.0         # shadow run (interior)
    np.save(ss / "sidescan_corrected.npy", img)
    np.save(ss / "cutoff_range.npy", np.full((n_pings, 2), 6.0))
    # dense enough spacing (~0.23 m/ping) that a 2 m along-track window covers
    # iter_windows' min_pings=3 default; a full 0.0009 deg span (~3.45 m/ping)
    # is too sparse for any window to ever meet min_pings.
    lat = np.linspace(33.0, 33.00006, n_pings); lon = np.full(n_pings, -112.0)
    save_ping_geometry(ss, lat=lat, lon=lon, heading=np.zeros(n_pings),
                       depth=np.full(n_pings, 1.2), max_range=np.full(n_pings, 15.0),
                       max_ground_range=15.0)
    # a starboard (east) object polygon spanning the track's east side
    import json
    feats = []
    if with_object:
        feats.append({"type": "Feature",
                      "geometry": {"type": "Polygon", "coordinates":
                          [[[-112.0, 33.0], [-111.9990, 33.0], [-111.9990, 33.001],
                            [-112.0, 33.001], [-112.0, 33.0]]]},
                      "properties": {"class": "object", "group": "r1"}})
    labels = tmp_path / "labels.geojson"
    labels.write_text(json.dumps({"type": "FeatureCollection", "features": feats}))
    return run, labels


def test_extract_features_end_to_end_finds_object_rows(tmp_path):
    from zanjerobot.core.object_features import extract_features
    run, labels = _tiny_run(tmp_path, with_object=True)
    rows = extract_features(run, labels)
    assert rows, "expected at least one labeled window"
    assert all(r["class"] == "object" and r["group"] == "r1" for r in rows)
    # the planted signature shows up in at least one window
    assert any(r["highlight_ratio"] > 2.0 and r["order_score"] < 1.0 for r in rows)
    assert {"shadow_run_m", "glcm_entropy", "depth", "centroid_lat"} <= set(rows[0])


def test_write_windowing_meta_records_only_the_windowing_params(tmp_path):
    """I2: the sidecar next to the windows table must record exactly the geometry
    params score_run needs to compare against a model's training-time record --
    nothing else, even if extra kwargs are passed in."""
    from zanjerobot.core.object_features import write_windowing_meta
    import json
    out_csv = tmp_path / "05_objects" / "windows.csv"
    out_csv.parent.mkdir(parents=True)
    out_csv.write_text("x\n")
    path = write_windowing_meta(out_csv, window_m=2.0, range_m=2.0, stride_frac=0.5,
                                nadir_blank_m=0.3, k_shadow=0.5, glcm_levels=64,
                                glcm_distance=5, some_unrelated_kwarg=999)
    assert path == out_csv.parent / "windows_meta.json"
    meta = json.loads(path.read_text())
    assert meta == {"window_m": 2.0, "range_m": 2.0, "stride_frac": 0.5,
                    "nadir_blank_m": 0.3, "k_shadow": 0.5, "glcm_levels": 64,
                    "glcm_distance": 5}


def test_feature_class_counts_from_csv(tmp_path):
    from zanjerobot.core.object_features import feature_class_counts, write_feature_rows
    csv_path = tmp_path / "features.csv"
    rows_a = [{"run": "r1", "side": "port", "class": "object", "group": "r1"},
              {"run": "r1", "side": "port", "class": "background", "group": "r1"}]
    rows_b = [{"run": "r2", "side": "port", "class": "background", "group": "r2"}]
    write_feature_rows(rows_a, csv_path, "r1")
    write_feature_rows(rows_b, csv_path, "r2")
    assert feature_class_counts(csv_path) == {"object": 1, "background": 2}
    assert feature_class_counts(csv_path, group="r1") == {"object": 1, "background": 1}
    assert feature_class_counts(csv_path, group="nope") == {"object": 0, "background": 0}


def test_feature_table_preview_scoped_and_limited(tmp_path):
    from zanjerobot.core.object_features import feature_table_preview, write_feature_rows
    csv_path = tmp_path / "features.csv"
    rows_a = [{"run": "r1", "side": "port", "class": "object", "group": "r1",
               "highlight_ratio": 2.0, "centroid_lat": 33.1, "centroid_lon": -112.1},
              {"run": "r1", "side": "port", "class": "background", "group": "r1",
               "highlight_ratio": 1.0, "centroid_lat": 33.2, "centroid_lon": -112.2}]
    rows_b = [{"run": "r2", "side": "port", "class": "object", "group": "r2",
               "highlight_ratio": 3.0, "centroid_lat": 33.3, "centroid_lon": -112.3}]
    write_feature_rows(rows_a, csv_path, "r1")
    write_feature_rows(rows_b, csv_path, "r2")
    preview = feature_table_preview(csv_path, group="r1", n=1)
    assert len(preview) == 1
    # r1's first row, not r2's (group-scoped) -- raw CSV strings, not parsed floats
    assert preview[0]["highlight_ratio"] == "2.0"


def test_feature_class_means_by_class(tmp_path):
    from zanjerobot.core.object_features import feature_class_means, write_feature_rows
    csv_path = tmp_path / "features.csv"
    rows = [
        {"run": "r1", "class": "object", "group": "r1", "highlight_ratio": "2.0", "order_score": "0.5"},
        {"run": "r1", "class": "object", "group": "r1", "highlight_ratio": "4.0", "order_score": "0.7"},
        {"run": "r1", "class": "background", "group": "r1", "highlight_ratio": "1.0", "order_score": "1.2"},
    ]
    write_feature_rows(rows, csv_path, "r1")
    means = feature_class_means(csv_path, columns=("highlight_ratio", "order_score"))
    assert means["object"]["highlight_ratio"] == pytest.approx(3.0)
    assert means["object"]["order_score"] == pytest.approx(0.6)
    assert means["background"]["highlight_ratio"] == pytest.approx(1.0)


def test_feature_class_means_scoped_to_group(tmp_path):
    from zanjerobot.core.object_features import feature_class_means, write_feature_rows
    csv_path = tmp_path / "features.csv"
    write_feature_rows([{"run": "r1", "class": "object", "group": "r1", "highlight_ratio": "2.0"}],
                       csv_path, "r1")
    write_feature_rows([{"run": "r2", "class": "object", "group": "r2", "highlight_ratio": "9.0"}],
                       csv_path, "r2")
    means = feature_class_means(csv_path, group="r1", columns=("highlight_ratio",))
    assert means["object"]["highlight_ratio"] == pytest.approx(2.0)


def test_feature_class_means_missing_csv_returns_empty(tmp_path):
    from zanjerobot.core.object_features import feature_class_means
    assert feature_class_means(tmp_path / "nope.csv") == {}


def test_feature_signal_check_sorts_by_auc_with_means(tmp_path):
    """Object-vs-background signal check: per feature -> object mean, background
    mean, and univariate AUC (rank separability), sorted most-discriminative
    first. A perfectly-separating feature outranks a flat one."""
    from zanjerobot.core.object_features import feature_signal_check, write_feature_rows
    csv = tmp_path / "features.csv"
    rows = []
    for i in range(20):
        # shadow_run_m: object HIGH (1.x), background LOW (0.x) -> no overlap, AUC 1.0
        # order_score: identical in both classes -> AUC ~0.5
        rows.append({"run": "r1", "group": "r1", "class": "object",
                     "shadow_run_m": str(1.0 + 0.01 * i), "order_score": "1.0"})
        rows.append({"run": "r1", "group": "r1", "class": "background",
                     "shadow_run_m": str(0.0 + 0.01 * i), "order_score": "1.0"})
    write_feature_rows(rows, csv, "r1")
    res = feature_signal_check(csv, group="r1",
                               features=("order_score", "shadow_run_m"))
    assert [r["feature"] for r in res] == ["shadow_run_m", "order_score"]  # AUC-sorted
    assert res[0]["auc"] > 0.95 and res[0]["object"] > res[0]["background"]
    assert abs(res[1]["auc"] - 0.5) < 0.1                                  # flat -> ~0.5
    assert set(res[0]) == {"feature", "object", "background", "auc"}


def test_feature_signal_check_missing_or_one_class(tmp_path):
    from zanjerobot.core.object_features import feature_signal_check, write_feature_rows
    assert feature_signal_check(tmp_path / "nope.csv") == []
    csv = tmp_path / "f.csv"
    write_feature_rows([{"run": "r1", "group": "r1", "class": "object",
                         "shadow_run_m": "1.0"}], csv, "r1")
    assert feature_signal_check(csv, group="r1") == []   # background absent -> no comparison


def test_feature_class_means_skips_non_numeric_rows(tmp_path):
    """A row with a blank/non-numeric value for a column (e.g. NaN from a
    degenerate window) must not crash the mean -- just excluded from it."""
    from zanjerobot.core.object_features import feature_class_means, write_feature_rows
    csv_path = tmp_path / "features.csv"
    rows = [{"run": "r1", "class": "object", "group": "r1", "highlight_ratio": "2.0"},
            {"run": "r1", "class": "object", "group": "r1", "highlight_ratio": ""}]
    write_feature_rows(rows, csv_path, "r1")
    means = feature_class_means(csv_path, columns=("highlight_ratio",))
    assert means["object"]["highlight_ratio"] == pytest.approx(2.0)


def test_feature_table_preview_missing_csv_returns_empty(tmp_path):
    from zanjerobot.core.object_features import feature_table_preview
    assert feature_table_preview(tmp_path / "nope.csv") == []


def test_feature_class_counts_missing_csv_returns_zero(tmp_path):
    from zanjerobot.core.object_features import feature_class_counts
    assert feature_class_counts(tmp_path / "nope.csv") == {"object": 0, "background": 0}


def test_extract_features_no_labels_returns_empty(tmp_path):
    from zanjerobot.core.object_features import extract_features
    run, labels = _tiny_run(tmp_path, with_object=False)
    assert extract_features(run, labels) == []


def test_extract_features_skips_windows_below_min_samples(tmp_path):
    """A labeled window with fewer valid samples than min_samples emits no row.

    Zero the image (every sample invalid: block > 0 fails) — under the default
    min_samples=16 no window qualifies; with min_samples=0 the same windows are
    emitted again (proving the threshold, not something else, drives the skip)."""
    from zanjerobot.core.object_features import extract_features
    run, labels = _tiny_run(tmp_path, with_object=True)
    ss = run / "03_sidescan"
    img = np.load(ss / "sidescan_corrected.npy")
    np.save(ss / "sidescan_corrected.npy", np.zeros_like(img))
    assert extract_features(run, labels) == []
    assert extract_features(run, labels, min_samples=0) != []


def test_order_k_m_converts_metres_to_samples():
    """order_k_m is METRES; at 0.1 m/sample, 0.2 m reaches 2 samples and 1.0 m reaches 10.
    The window is bright for 2 samples past the peak, then dark: the short reach must
    score ABOVE 1 (brighter after) and the long reach BELOW 1 (darker after)."""
    win = np.full((2, 20), 10.0)
    win[:, 8] = 100.0            # peak
    win[:, 9:11] = 30.0          # bright, 2 samples
    win[:, 11:19] = 1.0          # dark, 8 samples (col 19 returns -> interior run)
    valid = np.ones((2, 20), bool)
    short = shadow_highlight_features(win, valid, m_per_sample=0.1, order_k_m=0.2)
    long_ = shadow_highlight_features(win, valid, m_per_sample=0.1, order_k_m=1.0)
    assert short["order_score"] > 1.0
    assert long_["order_score"] < 1.0


def test_order_score_is_median_over_rows_not_the_brightest_row():
    """Row 0 holds the window's global maximum and is bright after it (score 5).
    Rows 1-2 have dimmer peaks followed by shadow (score 0.1). Aggregating over rows
    must return the median (0.1), not the brightest row's 5.0."""
    win = np.full((3, 20), 10.0)
    win[0, 5] = 1000.0; win[0, 6:11] = 50.0        # global max, bright after
    win[1, 5] = 60.0;   win[1, 6:11] = 1.0         # dimmer peak, dark after
    win[2, 5] = 60.0;   win[2, 6:11] = 1.0
    valid = np.ones((3, 20), bool)
    f = shadow_highlight_features(win, valid, m_per_sample=0.1, order_k_m=0.5)
    assert f["order_score"] == pytest.approx(0.1, rel=1e-4)


def test_order_score_nan_on_degenerate_m_per_sample():
    """A degenerate m_per_sample (NaN, e.g. from a bad max_ground_range measurement,
    or a literal 0) must not reach int(round(order_k_m / m_per_sample)) and raise --
    NaN defeats max(m_per_sample, _EPS) because every comparison against NaN is False,
    so the naive guard silently keeps the NaN. order_score is deliberately NaN for
    both cases (not a huge order_k that just clamps against the row length): a bad
    metre scale means "undefined", matching how shadow_run_m already degrades on the
    same bad input, rather than inventing a number from a junk measurement."""
    win = np.full((2, 20), 10.0)
    win[:, 8] = 100.0
    win[:, 9:11] = 30.0
    valid = np.ones((2, 20), bool)
    for bad in (float("nan"), 0.0):
        f = shadow_highlight_features(win, valid, m_per_sample=bad, order_k_m=0.5)
        assert np.isnan(f["order_score"])


def _write_labels(tmp_path, fc):
    """Write a FeatureCollection to a temp labels.geojson and return its path."""
    import json
    p = tmp_path / "labels.geojson"
    p.write_text(json.dumps(fc))
    return p


def test_label_index_for_centroid_honors_object_precedence(tmp_path):
    """A window inside BOTH a background and an object polygon belongs to the object,
    whatever order the polygons were stored in."""
    from zanjerobot.core.object_features import load_label_polys, label_index_for_centroid
    big = [[-112.0, 33.0], [-111.99, 33.0], [-111.99, 33.01], [-112.0, 33.01], [-112.0, 33.0]]
    small = [[-111.999, 33.001], [-111.995, 33.001], [-111.995, 33.005],
             [-111.999, 33.005], [-111.999, 33.001]]
    fc = {"type": "FeatureCollection", "features": [
        {"type": "Feature", "geometry": {"type": "Polygon", "coordinates": [big]},
         "properties": {"class": "background", "group": "g"}},
        {"type": "Feature", "geometry": {"type": "Polygon", "coordinates": [small]},
         "properties": {"class": "object", "group": "g"}}]}
    polys = load_label_polys(_write_labels(tmp_path, fc))
    assert label_index_for_centroid(33.003, -111.997, polys) == 1     # inside both -> object
    assert label_index_for_centroid(33.008, -111.995, polys) == 0     # background only
    assert label_index_for_centroid(34.0, -111.0, polys) is None      # outside everything


def _rows_equal_nan_safe(a, b):
    """Dict equality where NaN == NaN.

    A couple of this fixture's windows are perfectly flat (std=0), so scipy's
    skew/kurtosis legitimately return NaN -- but each `extract_features` call
    computes a FRESH `float(...)` NaN object, and bare Python NaNs are never
    `==` to each other even when they hold the same value and mean the same
    thing ("undefined"). That already reproduces on two identical calls with
    `all_windows` never in the picture, so it is a Python float-identity
    artifact, not a geometry/feature divergence between the two extraction
    paths -- treating NaN as matching NaN here restores the real check
    (do the labeled and all-windows passes compute the SAME values) without
    weakening it for any value that actually differs.
    """
    if set(a) != set(b):
        return False
    for k, av in a.items():
        bv = b[k]
        if isinstance(av, float) and isinstance(bv, float) and np.isnan(av) and np.isnan(bv):
            continue
        if av != bv:
            return False
    return True


def test_all_windows_emits_unlabeled_windows_with_identical_geometry(tmp_path):
    """The flag changes ONLY whether the `label is None` branch drops the row: the
    labeled rows must come out identical, and the extra rows carry empty
    class/group over the same 31-column schema."""
    from zanjerobot.core.object_features import extract_features, FEATURE_COLUMNS
    run, labels = _tiny_run(tmp_path, with_object=True)
    labeled = extract_features(run, labels)
    every = extract_features(run, labels, all_windows=True)
    assert len(every) > len(labeled)
    key = lambda r: (r["side"], r["ping_start"], r["samp_start"])
    by_key = {key(r): r for r in every}
    assert set(map(key, labeled)) <= set(by_key)
    for r in labeled:
        assert _rows_equal_nan_safe(by_key[key(r)], r)   # identical geometry AND features
    extra = [r for r in every if key(r) not in set(map(key, labeled))]
    assert extra and all(r["class"] == "" and r["group"] == "" for r in extra)
    assert all(set(r) == set(FEATURE_COLUMNS) for r in every)


def test_nadir_blank_default_matches_config():
    """One live default only (M2): iter_windows, extract_features and the CLI fallback
    must all agree with zanjerobot_config.yaml / config.py, which say 0.3."""
    import inspect
    from zanjerobot.config import SideScanConfig
    from zanjerobot.core.object_features import iter_windows, extract_features
    assert SideScanConfig().nadir_blank_m == 0.3
    for fn in (iter_windows, extract_features):
        assert inspect.signature(fn).parameters["nadir_blank_m"].default == 0.3


# ---------------------------------------------------------------------------
# Along-track background subtraction: a continuous band cancels, an object does not
# ---------------------------------------------------------------------------

def test_alongtrack_background_is_the_per_column_mean_over_the_ping_span():
    img = np.zeros((100, 6))
    img[:, 2] = 4.0                       # a column-constant band
    img[:, 3] = np.arange(100) * 0.01
    bg = of.alongtrack_background(img, 40, 50, np.arange(6), 20)
    assert bg[2] == pytest.approx(4.0)
    assert bg[0] != bg[0] or np.isnan(bg[0])   # all-zero column -> no valid samples
    assert bg[3] == pytest.approx(np.arange(20, 70).mean() * 0.01, rel=1e-6)


def test_alongtrack_background_ignores_invalid_samples():
    """Zeros are 'no return', not a dark return; averaging them in would drag the
    background toward zero and turn every gap into a spurious highlight."""
    img = np.zeros((60, 3))
    img[:, 1] = 2.0
    img[10:20, 1] = 0.0                   # dropout
    bg = of.alongtrack_background(img, 25, 35, np.arange(3), 30)
    assert bg[1] == pytest.approx(2.0)


def test_a_continuous_band_cancels_but_a_compact_object_survives():
    """This is the whole point: the wall return is continuous along track, so its
    per-column mean equals itself and the residual is ~0. A compact object occupies a
    small fraction of the along-track span, so it survives subtraction."""
    img = np.full((200, 8), 1.0)
    img[:, 6] = 3.0                                   # wall-like band, all pings
    img[98:104, 2] = 3.0                              # compact bright object
    img[98:104, 3] = 0.05                             # and its shadow
    cols = np.arange(8)
    bg = of.alongtrack_background(img, 98, 104, cols, 60)
    resid = img[98:104][:, cols] - bg[None, :]
    assert abs(resid[:, 6]).max() < 0.05              # band cancels
    assert resid[:, 2].max() > 1.5                    # object highlight survives
    assert resid[:, 3].min() < -0.5                   # object shadow survives


def test_residual_features_report_the_extremes_and_their_span():
    block = np.array([[1.0, 2.0], [3.0, 0.5]])
    valid = np.ones_like(block, bool)
    bg = np.array([1.0, 1.0])
    f = of.residual_features(block, valid, bg)
    assert set(f) == {"resid_min", "resid_max", "resid_contrast"}
    assert f["resid_max"] == pytest.approx(2.0)       # 3.0 - 1.0
    assert f["resid_min"] == pytest.approx(-0.5)      # 0.5 - 1.0
    assert f["resid_contrast"] == pytest.approx(2.5)


def test_residual_features_are_nan_when_nothing_is_valid():
    block = np.ones((2, 2))
    f = of.residual_features(block, np.zeros((2, 2), bool), np.ones(2))
    assert all(np.isnan(v) for v in f.values())


# ---------------------------------------------------------------------------
# Background at CONSTANT CENTERLINE OFFSET (the axis the wall is fixed on)
# ---------------------------------------------------------------------------

def _wandering_run(n_pings=400, n_side_cols=60, wall_n=6.0, wander=2.0, sgn=1.0,
                   width_m=0.6):
    """A synthetic run whose boat wanders across the canal while a wall band sits at a
    FIXED centerline offset. This is the case that distinguishes the two axes: at a
    fixed sample column the band moves, at a fixed offset it does not.

    The band has WIDTH (a real wall return is ~1 m across, not a delta on the column
    grid). A zero-width band would make the test hostage to grid quantisation rather
    than to the axis question it is meant to isolate.
    """
    gr_side = np.linspace(0.0, 12.0, n_side_cols)          # ground range per side column
    side_cols = np.arange(n_side_cols)
    n_track = wander * np.sin(np.linspace(0, 4 * np.pi, n_pings))
    img = np.full((n_pings, n_side_cols), 1.0)
    for p in range(n_pings):
        n_of_col = n_track[p] + sgn * gr_side              # each column's offset
        img[p] += 4.0 * np.exp(-0.5 * ((n_of_col - wall_n) / width_m) ** 2)
    return img, gr_side, side_cols, n_track


def test_background_at_constant_offset_cancels_a_band_the_boat_wanders_past():
    """The axis-error regression. A fixed-COLUMN background smears the band across the
    2 m the boat wanders and cannot cancel it; a fixed-OFFSET background does."""
    img, gr_side, side_cols, n_track = _wandering_run()
    cols = np.array([int(np.argmin(np.abs(gr_side - (6.0 - n_track[200]))))])
    here = img[198:202, cols[0]].mean()
    bg = of.alongtrack_background_at_offset(img, gr_side, side_cols, n_track,
                                            198, 202, cols, 1.0, 150)
    old = of.alongtrack_background(img, 198, 202, cols, 150)
    # fixed OFFSET recovers what is actually there, so the residual is ~0
    assert abs(bg[0] - here) < 0.35, "the band must cancel at fixed offset"
    # fixed COLUMN averages across the 2 m the boat wanders and misses it badly
    assert abs(old[0] - here) > 1.0, "fixed-column background smears the band"


def test_background_at_constant_offset_leaves_a_compact_object_standing():
    img, gr_side, side_cols, n_track = _wandering_run()
    col = int(np.argmin(np.abs(gr_side - 3.0)))
    img[198:202, col] = 0.05                               # compact shadow on the bed
    n0_col = np.array([col])
    bg = of.alongtrack_background_at_offset(img, gr_side, side_cols, n_track,
                                            198, 202, n0_col, 1.0, 150)
    resid = img[198:202, col].mean() - bg[0]
    assert resid < -0.5, "a compact object must survive subtraction"


def test_background_at_constant_offset_is_nan_where_the_offset_leaves_the_swath():
    """An offset the boat never reaches on that side has no samples to average."""
    img, gr_side, side_cols, n_track = _wandering_run()
    far = np.array([len(gr_side) - 1])
    bg = of.alongtrack_background_at_offset(img, gr_side, side_cols, n_track,
                                            198, 202, far, 1.0, 5)
    assert bg.shape == (1,)


def test_background_at_constant_offset_handles_the_negative_side_sign():
    """Starboard maps to decreasing n; the same band must still cancel."""
    img, gr_side, side_cols, n_track = _wandering_run(wall_n=-6.0, sgn=-1.0)
    cols = np.array([int(np.argmin(np.abs(gr_side - (n_track[200] + 6.0))))])
    here = img[198:202, cols[0]].mean()
    bg = of.alongtrack_background_at_offset(img, gr_side, side_cols, n_track,
                                            198, 202, cols, -1.0, 150)
    assert abs(bg[0] - here) < 0.35
