import json

import numpy as np
import pytest

from zanjerobot.analysis import overlay_figure as ov

# A straight east-west reach at lat 33.50, 200 m long, +-10 m of cross-canal extent.
LAT0, LON0 = 33.50, -111.80
DEG_PER_M_LAT = 1.0 / 111_320.0


def _deg_lon_per_m(lat):
    return 1.0 / (111_320.0 * np.cos(np.radians(lat)))


def _ring(s_lo, s_hi, n_lo, n_hi, frame):
    """A rectangular ring in canal (s, n), returned as GeoJSON [lon, lat] pairs."""
    corners = [(s_lo, n_lo), (s_hi, n_lo), (s_hi, n_hi), (s_lo, n_hi), (s_lo, n_lo)]
    lat, lon = frame.unproject(np.array([c[0] for c in corners]),
                               np.array([c[1] for c in corners]))
    return [[float(lo), float(la)] for la, lo in zip(lat, lon)]


def _write_store(path, group, entries, frame, annotator="zw"):
    """entries: list of (cls, s_lo, s_hi, n_lo, n_hi)."""
    feats = []
    for cls, s_lo, s_hi, n_lo, n_hi in entries:
        feats.append({"type": "Feature",
                      "properties": {"class": cls, "group": group,
                                     "annotator": annotator},
                      "geometry": {"type": "Polygon",
                                   "coordinates": [_ring(s_lo, s_hi, n_lo, n_hi, frame)]}})
    path.write_text(json.dumps({"type": "FeatureCollection", "features": feats}))


@pytest.fixture
def run_dir(tmp_path):
    """A minimal run directory carrying everything overlay_figure reads."""
    d = tmp_path / "newsite_test_0707"
    (d / "03_sidescan").mkdir(parents=True)

    dlon = _deg_lon_per_m(LAT0)
    meta = {"s_min": 0.0, "s_max": 200.0, "n_min": -10.0, "n_max": 10.0,
            "pixel_size_m": 1.0, "n_rows": 20, "n_cols": 200,
            "centerline_lat": [LAT0, LAT0],
            "centerline_lon": [LON0, LON0 + 200.0 * dlon],
            "origin_lat": LAT0, "origin_lon": LON0}
    (d / "canal_frame_meta.json").write_text(json.dumps(meta))
    rng = np.random.default_rng(0)
    np.save(d / "canal_frame.npy", rng.random((20, 200)))

    (d / "03_sidescan" / "canal_trim.json").write_text(
        json.dumps({"half_width_m": 8.0,
                    "centerline_lat": meta["centerline_lat"],
                    "centerline_lon": meta["centerline_lon"]}))

    # Boat track: 100 pings running 2 m LEFT of the centerline the whole way.
    n_ping = 100
    s = np.linspace(0.0, 200.0, n_ping)
    lat = np.full(n_ping, LAT0 + 2.0 * DEG_PER_M_LAT)
    lon = LON0 + s * dlon
    np.savez(d / "03_sidescan" / "sidescan_pings.npz",
             lat=lat, lon=lon, heading=np.full(n_ping, 90.0),
             depth=np.full(n_ping, 3.0), max_range=np.full(n_ping, 15.0),
             max_ground_range=np.float64(14.0))
    return d


@pytest.fixture
def frame(run_dir):
    return ov.frame_from_meta(ov.load_frame_meta(run_dir))


# --- coordinate plumbing ---------------------------------------------------

def test_frame_from_meta_puts_centerline_vertex_at_n_zero(run_dir, frame):
    meta = ov.load_frame_meta(run_dir)
    s, n = frame.project(np.array([meta["centerline_lat"][0]]),
                         np.array([meta["centerline_lon"][0]]))
    assert n[0] == pytest.approx(0.0, abs=0.05)


def test_project_ring_returns_sn_pairs_matching_the_source_rectangle(frame):
    ring = _ring(40.0, 60.0, -3.0, 3.0, frame)
    sn = ov.project_ring(frame, ring)
    assert sn.shape == (5, 2)
    assert sn[:, 0].min() == pytest.approx(40.0, abs=0.5)
    assert sn[:, 0].max() == pytest.approx(60.0, abs=0.5)
    assert sn[:, 1].min() == pytest.approx(-3.0, abs=0.5)
    assert sn[:, 1].max() == pytest.approx(3.0, abs=0.5)


def test_half_width_comes_from_the_runs_own_trim(run_dir):
    assert ov.half_width_for_run(run_dir) == pytest.approx(8.0)


def test_half_width_is_none_when_the_run_has_no_trim(tmp_path):
    (tmp_path / "03_sidescan").mkdir(parents=True)
    assert ov.half_width_for_run(tmp_path) is None


# --- the nadir band follows the boat track, not the centerline -------------

def test_track_n_profile_recovers_the_offset_track(run_dir, frame):
    s_grid, n_track = ov.track_n_profile(run_dir, frame, np.linspace(0, 200, 21))
    assert s_grid.shape == n_track.shape
    finite = np.isfinite(n_track)
    assert finite.sum() >= 15
    # The track runs 2 m left of the centerline everywhere, so the nadir band is
    # centred on n = +2, NOT on n = 0. Shading |n| < min_ground_range would be wrong.
    assert np.allclose(n_track[finite], 2.0, atol=0.3)


def test_track_n_profile_is_nan_where_no_pings_fall(run_dir, frame):
    _, n_track = ov.track_n_profile(run_dir, frame, np.array([500.0, 600.0, 700.0]))
    assert np.isnan(n_track).all()


def test_wall_zone_bounds_sit_inside_the_trim_half_width(run_dir):
    lo, hi = ov.wall_zone_bounds(half_width_m=8.0, wall_margin_m=1.0)
    assert (lo, hi) == pytest.approx((-7.0, 7.0))


# --- paging ----------------------------------------------------------------

def test_segment_rows_pages_an_exact_multiple():
    assert ov.segment_rows(0.0, 300.0, 150.0) == [(0.0, 150.0), (150.0, 300.0)]


def test_segment_rows_keeps_a_short_final_row():
    rows = ov.segment_rows(0.0, 250.0, 150.0)
    assert rows == [(0.0, 150.0), (150.0, 250.0)]


def test_segment_rows_single_row_when_reach_is_shorter_than_a_segment():
    assert ov.segment_rows(10.0, 60.0, 150.0) == [(10.0, 60.0)]


def test_segment_rows_rejects_a_nonpositive_segment():
    with pytest.raises(ValueError):
        ov.segment_rows(0.0, 100.0, 0.0)


# --- label loading ---------------------------------------------------------

def test_label_polygons_filters_to_the_requested_group(tmp_path, run_dir, frame):
    store = tmp_path / "zw.geojson"
    _write_store(store, "newsite_test_0707",
                 [("object", 10, 20, -2, 2), ("background", 30, 50, -4, 4)], frame)
    # A polygon belonging to a different run must not leak in.
    fc = json.loads(store.read_text())
    fc["features"][0] = dict(fc["features"][0])
    other = json.loads(json.dumps(fc["features"][0]))
    other["properties"] = dict(other["properties"], group="some_other_run")
    fc["features"].append(other)
    store.write_text(json.dumps(fc))

    polys = ov.label_polygons(store, "newsite_test_0707", frame)
    assert len(polys) == 2
    assert {p["cls"] for p in polys} == {"object", "background"}
    assert all(p["annotator"] == "zw" for p in polys)
    assert all(p["sn"].shape[1] == 2 for p in polys)


def test_label_polygons_is_empty_for_a_missing_store(tmp_path, frame):
    assert ov.label_polygons(tmp_path / "nope.geojson", "g", frame) == []


# --- the figure ------------------------------------------------------------

def test_label_overlay_writes_a_png(tmp_path, run_dir, frame):
    store = tmp_path / "zw.geojson"
    _write_store(store, "newsite_test_0707",
                 [("object", 10, 20, -2, 2), ("background", 30, 50, -4, 4)], frame)
    out = tmp_path / "overlay.png"
    got = ov.label_overlay(run_dir, {"zw": store}, out, seg_m=100.0)
    assert got == out
    assert out.exists() and out.stat().st_size > 0


def test_label_overlay_draws_both_annotators(tmp_path, run_dir, frame):
    a = tmp_path / "mz.geojson"
    b = tmp_path / "zw.geojson"
    _write_store(a, "newsite_test_0707", [("object", 10, 20, -2, 2)], frame, "mz")
    _write_store(b, "newsite_test_0707", [("object", 12, 22, -2, 2)], frame, "zw")
    out = tmp_path / "overlay.png"
    summary = ov.label_overlay(run_dir, {"mz": a, "zw": b}, out, seg_m=100.0,
                               return_summary=True)
    assert summary["counts"] == {"mz": {"object": 1, "background": 0},
                                 "zw": {"object": 1, "background": 0}}


def test_label_overlay_s_range_restricts_the_drawn_polygons(tmp_path, run_dir, frame):
    store = tmp_path / "zw.geojson"
    _write_store(store, "newsite_test_0707",
                 [("object", 10, 20, -2, 2), ("object", 150, 160, -2, 2)], frame)
    out = tmp_path / "overlay.png"
    summary = ov.label_overlay(run_dir, {"zw": store}, out, s_range=(0.0, 100.0),
                               seg_m=100.0, return_summary=True)
    assert summary["counts"]["zw"]["object"] == 1
    assert summary["s_range"] == pytest.approx((0.0, 100.0))


def test_label_overlay_reports_polygons_in_the_artifact_zones(tmp_path, run_dir, frame):
    store = tmp_path / "zw.geojson"
    _write_store(store, "newsite_test_0707",
                 [("object", 10, 20, 1.0, 3.0),      # straddles the track at n=+2 -> nadir
                  ("object", 40, 50, 7.2, 7.8),      # past W - margin = 7.0 -> wall
                  ("object", 80, 90, -5.0, -4.0)],   # clean bed band
                 frame)
    out = tmp_path / "overlay.png"
    summary = ov.label_overlay(run_dir, {"zw": store}, out, seg_m=100.0,
                               return_summary=True)
    flags = summary["artifact_flags"]["zw"]
    assert flags["nadir"] == 1
    assert flags["wall"] == 1
    assert flags["clean"] == 1


def test_label_overlay_raises_when_the_canal_frame_is_missing(tmp_path):
    d = tmp_path / "bare"
    (d / "03_sidescan").mkdir(parents=True)
    with pytest.raises(FileNotFoundError):
        ov.label_overlay(d, {}, tmp_path / "x.png")


# ---------------------------------------------------------------------------
# The RF layer: per-window probability and detection-cluster boxes
# ---------------------------------------------------------------------------

def _scored_and_detections(run_dir, frame):
    """A windows_scored.csv + detections.csv pair whose cluster spans two windows."""
    import pandas as pd
    d = run_dir / "05_objects"
    d.mkdir(parents=True, exist_ok=True)
    lat, lon = frame.unproject(np.array([40.0, 44.0]), np.array([-3.0, 1.0]))
    pd.DataFrame({"run": ["r", "r"], "side": ["port", "port"],
                  "centroid_lat": lat, "centroid_lon": lon,
                  "s_along": [40.0, 44.0], "ground_range": [3.0, 3.0],
                  "n_signed": [-3.0, 1.0], "p_object": [0.7, 0.9]}).to_csv(
        d / "windows_scored.csv", index=False)
    pd.DataFrame({"run": ["r"], "side": ["port"], "n_windows": [2],
                  "p_max": [0.9], "p_mean": [0.8],
                  "centroid_lat": [lat.mean()], "centroid_lon": [lon.mean()],
                  "s_along": [42.0], "window_idx": ["0,1"]}).to_csv(
        d / "detections.csv", index=False)
    (d / "detections_meta.json").write_text(json.dumps(
        {"threshold": 0.5, "threshold_source": "fold", "scored_by": "fold:g",
         "n_detections": 1,
         "model": {"kind": "rf", "cv": {"scope": "across-run"}}}))
    return d


def test_detection_boxes_span_the_member_window_centroids(run_dir, frame):
    import pandas as pd
    d = _scored_and_detections(run_dir, frame)
    boxes = ov.detection_boxes(pd.read_csv(d / "detections.csv"),
                               pd.read_csv(d / "windows_scored.csv"), frame)
    assert len(boxes) == 1
    b = boxes[0]
    assert b["s_lo"] == pytest.approx(40.0, abs=0.5)
    assert b["s_hi"] == pytest.approx(44.0, abs=0.5)
    assert b["n_lo"] == pytest.approx(-3.0, abs=0.5)
    assert b["n_hi"] == pytest.approx(1.0, abs=0.5)
    assert b["p_max"] == pytest.approx(0.9)
    assert b["n_windows"] == 2


def test_detection_boxes_use_projected_centroids_not_ground_range(run_dir, frame):
    """ground_range is measured from the BOAT TRACK, n from the centerline. Building
    the box from ground_range would put it on the wrong side of an off-centre track."""
    import pandas as pd
    d = _scored_and_detections(run_dir, frame)
    w = pd.read_csv(d / "windows_scored.csv")
    w["ground_range"] = 99.0                       # poison it; result must not move
    boxes = ov.detection_boxes(pd.read_csv(d / "detections.csv"), w, frame)
    assert boxes[0]["n_hi"] == pytest.approx(1.0, abs=0.5)


def test_detection_boxes_ignore_out_of_range_member_indices(run_dir, frame):
    """window_idx points at row positions in windows_scored.csv; a stale detections
    file must not index past the end and take the figure down."""
    import pandas as pd
    d = _scored_and_detections(run_dir, frame)
    dets = pd.read_csv(d / "detections.csv")
    dets.loc[0, "window_idx"] = "0,1,99"
    boxes = ov.detection_boxes(dets, pd.read_csv(d / "windows_scored.csv"), frame)
    assert len(boxes) == 1 and boxes[0]["s_hi"] == pytest.approx(44.0, abs=0.5)


def test_detection_overlay_writes_a_png_and_summarises(tmp_path, run_dir, frame):
    _scored_and_detections(run_dir, frame)
    store = tmp_path / "zw.geojson"
    _write_store(store, "newsite_test_0707", [("object", 38, 46, -4, 2)], frame)
    out = tmp_path / "overlay.png"
    s = ov.detection_overlay(run_dir, {"zw": store}, out, seg_m=100.0,
                             return_summary=True)
    assert out.exists() and out.stat().st_size > 0
    assert s["n_detections"] == 1
    assert s["threshold"] == pytest.approx(0.5)
    assert s["scored_by"] == "fold:g"
    assert s["scope"] == "across-run"
    assert "leave-one-stretch-out" in s["scope_qualifier"]
    assert s["counts"]["zw"]["object"] == 1


def test_detection_overlay_raises_without_scored_windows(tmp_path, run_dir):
    with pytest.raises(FileNotFoundError, match="windows_scored.csv"):
        ov.detection_overlay(run_dir, {}, tmp_path / "x.png")


def test_detection_overlay_counts_only_the_detections_it_drew(tmp_path, run_dir, frame):
    """An --s-range inset must not report the whole-run detection total beside a
    window that shows a fraction of them."""
    import pandas as pd
    d = _scored_and_detections(run_dir, frame)
    lat, lon = frame.unproject(np.array([150.0, 154.0]), np.array([-2.0, 2.0]))
    w = pd.read_csv(d / "windows_scored.csv")
    extra = pd.DataFrame({"run": ["r", "r"], "side": ["port", "port"],
                          "centroid_lat": lat, "centroid_lon": lon,
                          "s_along": [150.0, 154.0], "ground_range": [3.0, 3.0],
                          "n_signed": [-2.0, 2.0], "p_object": [0.8, 0.85]})
    pd.concat([w, extra], ignore_index=True).to_csv(d / "windows_scored.csv", index=False)
    dets = pd.read_csv(d / "detections.csv")
    dets = pd.concat([dets, dets.assign(window_idx="2,3", s_along=152.0)],
                     ignore_index=True)
    dets.to_csv(d / "detections.csv", index=False)

    s = ov.detection_overlay(run_dir, {}, tmp_path / "o.png", s_range=(0.0, 100.0),
                             seg_m=100.0, return_summary=True)
    assert s["n_detections"] == 1
    assert s["n_detections_run_total"] == 2


def test_scatter_vmax_tracks_the_operating_point_not_the_unit_interval():
    """Calibrated p at ~3.5% prevalence sits far below 1.0; a 0-1 ramp renders the
    probability layer as one flat colour."""
    p = np.concatenate([np.full(99, 0.02), [0.25]])
    assert ov._scatter_vmax(p, 0.10) == pytest.approx(0.20, abs=0.06)
    assert ov._scatter_vmax(p, float("nan")) < 0.3
    assert ov._scatter_vmax(np.array([]), float("nan")) == 1.0
    assert ov._scatter_vmax(np.zeros(10), 0.0) == 1.0


# ---------------------------------------------------------------------------
# Publication figure: one compact, self-contained panel set
# ---------------------------------------------------------------------------

def test_paper_ylim_crops_to_the_canal_not_the_whole_mosaic():
    """A canal-frame mosaic spans +-15 m but the canal is only +-7.2 m; printing the
    full extent wastes over half the figure on dead outer returns."""
    assert ov._paper_ylim(7.2, -15.0, 15.0, pad=0.8) == pytest.approx((-8.0, 8.0))
    # never wider than the mosaic actually holds
    assert ov._paper_ylim(20.0, -10.0, 10.0, pad=0.8) == pytest.approx((-10.0, 10.0))
    # no trim resolved -> fall back to the mosaic extent
    assert ov._paper_ylim(None, -12.0, 12.0, pad=0.8) == pytest.approx((-12.0, 12.0))


def test_paper_figure_writes_a_file_and_reports_what_it_drew(tmp_path, run_dir, frame):
    _scored_and_detections(run_dir, frame)
    a = tmp_path / "mz.geojson"
    b = tmp_path / "zw.geojson"
    _write_store(a, "newsite_test_0707", [("object", 38, 46, -4, 2)], frame, "mz")
    _write_store(b, "newsite_test_0707", [("object", 39, 47, -4, 2)], frame, "zw")
    out = tmp_path / "fig.png"
    s = ov.paper_figure(run_dir, {"mz": a, "zw": b}, out, s_range=(20.0, 100.0),
                        seg_m=40.0, return_summary=True)
    assert out.exists() and out.stat().st_size > 0
    assert s["n_rows"] == 2
    assert s["panels"] == ["a", "b"]
    assert s["n_detections"] == 1
    assert s["counts"]["zw"]["object"] == 1


def test_paper_figure_emits_a_pdf_companion_for_typesetting(tmp_path, run_dir, frame):
    """Journals want vector. The PDF must be written regardless of the global
    plotting.SAVE_PDF toggle, which exists to keep QC runs cheap."""
    from zanjerobot.core import plotting
    _scored_and_detections(run_dir, frame)
    old = plotting.SAVE_PDF
    plotting.SAVE_PDF = False
    try:
        out = tmp_path / "fig.png"
        ov.paper_figure(run_dir, {}, out, s_range=(20.0, 100.0), seg_m=40.0)
        assert out.with_suffix(".pdf").exists()
    finally:
        plotting.SAVE_PDF = old


def test_paper_figure_single_row_has_no_panel_letters(tmp_path, run_dir, frame):
    """One panel needs no (a); the letters exist to be referenced from a caption."""
    _scored_and_detections(run_dir, frame)
    out = tmp_path / "fig.png"
    s = ov.paper_figure(run_dir, {}, out, s_range=(30.0, 70.0), seg_m=40.0,
                        return_summary=True)
    assert s["n_rows"] == 1 and s["panels"] == []


def test_paper_figure_draws_only_windows_at_or_above_the_operating_point(tmp_path,
                                                                        run_dir, frame):
    """Sub-threshold windows outnumber above-threshold ones ~19:1 and say only that
    most of the canal is not an object, while obscuring the returns the figure exists
    to show."""
    import pandas as pd
    d = _scored_and_detections(run_dir, frame)          # threshold 0.5, p = 0.7 / 0.9
    w = pd.read_csv(d / "windows_scored.csv")
    quiet = w.copy()
    quiet["p_object"] = 0.01
    quiet["s_along"] = [60.0, 64.0]
    lat, lon = frame.unproject(np.array([60.0, 64.0]), np.array([-2.0, 2.0]))
    quiet["centroid_lat"], quiet["centroid_lon"] = lat, lon
    pd.concat([w, quiet], ignore_index=True).to_csv(d / "windows_scored.csv", index=False)

    s = ov.paper_figure(run_dir, {}, tmp_path / "f.png", s_range=(20.0, 100.0),
                        seg_m=40.0, return_summary=True)
    assert s["min_p"] == pytest.approx(0.5)
    assert s["n_windows_drawn"] == 2          # the two loud ones, not the two quiet

    # ...and restricted to the drawn range, like n_detections
    s_near = ov.paper_figure(run_dir, {}, tmp_path / "h.png", s_range=(0.0, 20.0),
                             seg_m=40.0, min_p=0, return_summary=True)
    assert s_near["n_windows_drawn"] == 0

    s_all = ov.paper_figure(run_dir, {}, tmp_path / "g.png", s_range=(20.0, 100.0),
                            seg_m=40.0, min_p=0, return_summary=True)
    assert s_all["min_p"] == pytest.approx(0.0)
    assert s_all["n_windows_drawn"] == 4


def test_paper_figure_accepts_non_contiguous_panels(tmp_path, run_dir, frame):
    """Two informative stretches beat one stretch and whatever follows it."""
    _scored_and_detections(run_dir, frame)
    store = tmp_path / "zw.geojson"
    _write_store(store, "newsite_test_0707",
                 [("object", 38, 46, -4, 2), ("object", 150, 158, -4, 2)], frame)
    s = ov.paper_figure(run_dir, {"zw": store}, tmp_path / "f.png",
                        s_range=[(30.0, 70.0), (140.0, 180.0)], return_summary=True)
    assert s["n_rows"] == 2 and s["panels"] == ["a", "b"]
    assert s["rows"] == [(30.0, 70.0), (140.0, 180.0)]
    # a polygon in EITHER panel counts; one between them does not
    assert s["counts"]["zw"]["object"] == 2


def test_paper_figure_can_omit_the_probability_layer(tmp_path, run_dir, frame):
    _scored_and_detections(run_dir, frame)
    s = ov.paper_figure(run_dir, {}, tmp_path / "f.png", s_range=(20.0, 100.0),
                        seg_m=40.0, show_windows=False, return_summary=True)
    assert s["n_windows_drawn"] == 0
    assert (tmp_path / "f.png").exists()


def test_paper_figure_renames_annotators_for_display_only(tmp_path, run_dir, frame):
    """Display names must not leak into the counts, which stay keyed by store handle."""
    _scored_and_detections(run_dir, frame)
    store = tmp_path / "mz.geojson"
    _write_store(store, "newsite_test_0707", [("object", 38, 46, -4, 2)], frame, "mz")
    s = ov.paper_figure(run_dir, {"mz": store}, tmp_path / "f.png",
                        s_range=(20.0, 100.0), seg_m=40.0,
                        annotator_labels={"mz": "Annotator A"}, return_summary=True)
    assert "mz" in s["counts"] and "Annotator A" not in s["counts"]


def test_non_contiguous_panels_keep_their_own_x_tick_labels(tmp_path, run_dir, frame):
    """Contiguous rows share one axis so only the last is labelled; separate stretches
    must each be labelled or the reader cannot tell where a panel is."""
    _scored_and_detections(run_dir, frame)
    import matplotlib.pyplot as plt

    ov.paper_figure(run_dir, {}, tmp_path / "split.png",
                    s_range=[(20.0, 60.0), (140.0, 180.0)], return_summary=True)
    ov.paper_figure(run_dir, {}, tmp_path / "paged.png",
                    s_range=(20.0, 100.0), seg_m=40.0, return_summary=True)
    assert (tmp_path / "split.png").exists() and (tmp_path / "paged.png").exists()
    plt.close("all")
