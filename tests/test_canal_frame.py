import json as _json
import numpy as np
import pytest
from zanjerobot.core.canal_frame import CenterlineFrame, load_centerline_geojson, bin_canal_mosaic


def _straight_ew_frame():
    # Centerline is a straight east-west line at the origin latitude.
    lat0, lon0 = 33.50, -111.80
    poly_lat = np.array([33.50, 33.50])
    poly_lon = np.array([-111.81, -111.79])   # west → east (increasing s toward east)
    return CenterlineFrame(poly_lat, poly_lon, lat0, lon0), lat0, lon0


def test_point_north_of_eastbound_line_is_left_positive():
    frame, lat0, lon0 = _straight_ew_frame()
    # A point due north of the centerline: north of an eastbound line = LEFT → n>0.
    s, n = frame.project(np.array([33.5005]), np.array([-111.80]))
    assert n[0] > 0, "north of eastbound centerline must be left (n>0)"


def test_point_south_of_eastbound_line_is_right_negative():
    frame, lat0, lon0 = _straight_ew_frame()
    s, n = frame.project(np.array([33.4995]), np.array([-111.80]))
    assert n[0] < 0


def test_s_increases_eastward():
    frame, lat0, lon0 = _straight_ew_frame()
    s_west, _ = frame.project(np.array([33.50]), np.array([-111.805]))
    s_east, _ = frame.project(np.array([33.50]), np.array([-111.795]))
    assert s_east[0] > s_west[0]


def test_offset_magnitude_recovered():
    frame, lat0, lon0 = _straight_ew_frame()
    # ~11.1 m north of the line (0.0001 deg lat ≈ 11.12 m).
    s, n = frame.project(np.array([33.5001]), np.array([-111.80]))
    assert n[0] == pytest.approx(11.12, abs=0.2)


def test_yaw_invariance_of_offset():
    # Same physical point relative to a line keeps |n| regardless of line bearing.
    lat0, lon0 = 33.50, -111.80
    # A line bearing NE instead of E.
    frame = CenterlineFrame(np.array([33.499, 33.501]),
                            np.array([-111.801, -111.799]), lat0, lon0)
    # Point offset perpendicular-left by a known amount is hard to hand-place;
    # instead assert projecting the line's own midpoint gives n≈0.
    s, n = frame.project(np.array([33.500]), np.array([-111.800]))
    assert abs(n[0]) < 0.5


def test_requires_two_vertices():
    with pytest.raises(ValueError):
        CenterlineFrame(np.array([33.5]), np.array([-111.8]), 33.5, -111.8)


def test_gentle_curve_nearest_segment_monotone_s():
    # A 3-vertex gentle right bend; projecting points sampled along it gives
    # monotonically increasing s.
    lat0, lon0 = 33.50, -111.80
    poly_lat = np.array([33.500, 33.501, 33.503])
    poly_lon = np.array([-111.810, -111.805, -111.802])
    frame = CenterlineFrame(poly_lat, poly_lon, lat0, lon0)
    s, n = frame.project(poly_lat, poly_lon)
    assert np.all(np.diff(s) > 0)
    assert np.allclose(n, 0.0, atol=1e-6)   # vertices lie on the polyline


def test_load_centerline_geojson_linestring(tmp_path):
    gj = {"type": "FeatureCollection", "features": [
        {"type": "Feature", "properties": {},
         "geometry": {"type": "LineString",
                      "coordinates": [[-111.81, 33.50], [-111.79, 33.51]]}}]}
    p = tmp_path / "cl.geojson"
    p.write_text(_json.dumps(gj))
    plat, plon = load_centerline_geojson(str(p))
    assert np.allclose(plat, [33.50, 33.51])
    assert np.allclose(plon, [-111.81, -111.79])


def test_load_centerline_geojson_none_cases(tmp_path):
    assert load_centerline_geojson(None) is None
    assert load_centerline_geojson(str(tmp_path / "missing.geojson")) is None
    empty = tmp_path / "empty.geojson"
    empty.write_text(_json.dumps({"type": "FeatureCollection", "features": []}))
    assert load_centerline_geojson(str(empty)) is None


def test_bin_canal_mosaic_places_and_clips():
    frame, lat0, lon0 = _straight_ew_frame()
    # Three returns: one near centerline, one +north (left, top), one beyond n_max.
    lats = np.array([33.50, 33.5002, 33.60])     # 3rd is ~11 km north → clipped
    lons = np.array([-111.80, -111.80, -111.80])
    vals = np.array([1.0, 2.0, 9.0], dtype=np.float32)
    mosaic, s_edges, n_edges = bin_canal_mosaic(
        lats, lons, vals, frame, n_max=30.0, pixel_size_m=1.0)
    assert n_edges == (-30.0, 30.0)
    # The far-north return is dropped, so max value present is 2.0, not 9.0.
    assert mosaic.max() == 2.0
    # row = (n + n_max)/px, so +n (left) maps to a HIGH row index; with
    # origin="lower" (Task 9) high row index renders at the top.
    rows, cols = np.where(mosaic == 2.0)
    center_row = mosaic.shape[0] // 2
    assert rows[0] > center_row, "n>0 (left) → high row index (origin='lower' → top)"


def test_bin_canal_mosaic_averages_duplicates():
    frame, lat0, lon0 = _straight_ew_frame()
    lats = np.array([33.50, 33.50])
    lons = np.array([-111.80, -111.80])          # same (s, n) cell
    vals = np.array([2.0, 4.0], dtype=np.float32)
    mosaic, _, _ = bin_canal_mosaic(lats, lons, vals, frame, 30.0, 1.0)
    assert mosaic.max() == 3.0                    # mean of 2 and 4


def test_bin_canal_mosaic_empty():
    frame, lat0, lon0 = _straight_ew_frame()
    mosaic, s_edges, n_edges = bin_canal_mosaic(
        np.array([]), np.array([]), np.array([], dtype=np.float32),
        frame, 30.0, 1.0)
    assert mosaic.shape == (1, 1)


import matplotlib
matplotlib.use("Agg")
from zanjerobot.core.canal_frame import render_canal_mosaic


def test_render_canal_mosaic_writes_png(tmp_path):
    mosaic = np.random.default_rng(0).random((40, 120)).astype(np.float32)
    out = tmp_path / "canal_frame.png"
    render_canal_mosaic(mosaic, (0.0, 120.0), (-20.0, 20.0), str(out),
                        dpi=80, title="test", caption="near-nadir-only")
    assert out.exists() and out.stat().st_size > 0


from zanjerobot.core.canal_frame import build_canal_figure


def _synthetic_run(n_pings=300, n_samples=200, mgr=10.0):
    rng = np.random.default_rng(1)
    ss = rng.random((n_pings, n_samples)).astype(np.float32)
    lat = np.full(n_pings, 33.50)
    lon = np.linspace(-111.82, -111.80, n_pings)   # straight eastbound
    heading = np.full(n_pings, 90.0)               # east
    speed = np.full(n_pings, 1.0)                  # all moving
    return ss, lat, lon, heading, speed, mgr


# A user centerline matching _synthetic_run's straight eastbound track.
_USER_CL = (np.array([33.50, 33.50]), np.array([-111.82, -111.80]))


def test_build_canal_figure_skips_when_no_user_centerline(tmp_path):
    # No explicit centerline and no traced geojson → skip (no automatic PCA line).
    ss, lat, lon, heading, speed, mgr = _synthetic_run()
    out = tmp_path / "canal_frame.png"
    cl = build_canal_figure(
        ss, lat, lon, heading, speed, mgr, str(out),
        pixel_size_m=0.5, min_speed_mps=0.25, dpi=80)   # centerline=None, geojson=None
    assert cl is None and not out.exists()


def test_build_canal_figure_stationary_pings_excluded(tmp_path):
    ss, lat, lon, heading, speed, mgr = _synthetic_run()
    speed[:] = 0.0                       # nothing moving
    out = tmp_path / "canal_frame.png"
    cl = build_canal_figure(
        ss, lat, lon, heading, speed, mgr, str(out),
        pixel_size_m=0.5, min_speed_mps=0.25, dpi=80, centerline=_USER_CL)
    assert cl is None            # no moving pings → skip (even with a centerline)


def test_render_from_arrays_needs_a_user_centerline(tmp_path):
    from zanjerobot.analysis.canal_frame_run import render_from_arrays
    from zanjerobot.config import PipelineConfig
    ss, lat, lon, heading, speed, mgr = _synthetic_run()
    cfg = PipelineConfig()
    cfg.sidescan.canal_pixel_size_m = 0.5
    out = tmp_path / "canal_frame.png"
    # no centerline drawn / configured -> skipped
    assert render_from_arrays(ss, lat, lon, heading, speed, mgr, str(out), cfg) is None
    # with a drawn centerline -> renders
    cl = render_from_arrays(ss, lat, lon, heading, speed, mgr, str(out), cfg,
                            centerline=_USER_CL)
    assert cl is not None and out.exists()


def test_unproject_roundtrips_straight():
    frame, lat0, lon0 = _straight_ew_frame()
    lat = np.array([33.50, 33.5001, 33.4999])
    lon = np.array([-111.802, -111.800, -111.798])
    s, n = frame.project(lat, lon)
    rlat, rlon = frame.unproject(s, n)
    assert np.allclose(rlat, lat, atol=1e-6)
    assert np.allclose(rlon, lon, atol=1e-6)


def test_unproject_offset_direction():
    frame, lat0, lon0 = _straight_ew_frame()
    # s in the middle of the span, +n (left of eastbound travel) -> north of the line.
    s_mid = frame.cum_len[-1] / 2.0
    lat_left, lon_left = frame.unproject(np.array([s_mid]), np.array([11.12]))
    lat_ctr, lon_ctr = frame.unproject(np.array([s_mid]), np.array([0.0]))
    assert float(lat_left[0]) > float(lat_ctr[0])   # +n is north for an eastbound line


def test_unproject_roundtrips_curved():
    lat0, lon0 = 33.50, -111.80
    poly_lat = np.array([33.500, 33.501, 33.503])
    poly_lon = np.array([-111.810, -111.805, -111.802])
    frame = CenterlineFrame(poly_lat, poly_lon, lat0, lon0)
    lat = np.array([33.5005, 33.5018])
    lon = np.array([-111.807, -111.8035])
    s, n = frame.project(lat, lon)
    rlat, rlon = frame.unproject(s, n)
    assert np.allclose(rlat, lat, atol=1e-6)
    assert np.allclose(rlon, lon, atol=1e-6)


def test_build_canal_figure_uses_explicit_centerline(tmp_path):
    ss, lat, lon, heading, speed, mgr = _synthetic_run()
    # A CURVED 3-point centerline the straightness gate would reject; passed explicitly it must be used.
    cl = (np.array([33.4999, 33.5000, 33.5002]),
          np.array([-111.820, -111.810, -111.800]))
    out = tmp_path / "canal_frame.png"
    res = build_canal_figure(
        ss, lat, lon, heading, speed, mgr, str(out),
        pixel_size_m=0.5, min_speed_mps=0.25, dpi=80, centerline=cl)
    assert res is not None
    rlat, rlon = res
    assert np.allclose(rlat, cl[0]) and np.allclose(rlon, cl[1])   # returned = the explicit line
    assert out.exists()


def test_build_canal_figure_uses_traced_geojson(tmp_path):
    # No explicit centerline, but a configured traced LineString → used (no PCA).
    ss, lat, lon, heading, speed, mgr = _synthetic_run()
    gj = tmp_path / "cl.geojson"
    gj.write_text(_json.dumps({"type": "FeatureCollection", "features": [
        {"type": "Feature", "properties": {}, "geometry": {"type": "LineString",
         "coordinates": [[-111.82, 33.50], [-111.80, 33.50]]}}]}))
    out = tmp_path / "canal_frame.png"
    res = build_canal_figure(
        ss, lat, lon, heading, speed, mgr, str(out),
        pixel_size_m=0.5, min_speed_mps=0.25, dpi=80,
        centerline_geojson=str(gj))
    assert res is not None and out.exists()


def test_build_canal_figure_persists_substrate(tmp_path):
    ss, lat, lon, heading, speed, mgr = _synthetic_run()
    out = tmp_path / "canal_frame.png"
    build_canal_figure(
        ss, lat, lon, heading, speed, mgr, str(out),
        pixel_size_m=0.5, min_speed_mps=0.25, dpi=80, centerline=_USER_CL)
    npy = tmp_path / "canal_frame.npy"
    meta = tmp_path / "canal_frame_meta.json"
    assert npy.exists() and meta.exists()
    arr = np.load(npy)
    assert arr.dtype.kind == "f"                      # float substrate, not 8-bit PNG
    m = _json.loads(meta.read_text())
    assert arr.shape == (m["n_rows"], m["n_cols"])
    assert m["s_max"] > m["s_min"] and m["pixel_size_m"] == 0.5
    assert m["n_min"] == -mgr and m["n_max"] == mgr
    assert len(m["centerline_lat"]) >= 2 and len(m["centerline_lat"]) == len(m["centerline_lon"])


def test_render_from_arrays_accepts_centerline(tmp_path):
    from zanjerobot.analysis.canal_frame_run import render_from_arrays
    from zanjerobot.config import PipelineConfig
    ss, lat, lon, heading, speed, mgr = _synthetic_run()
    cfg = PipelineConfig(); cfg.sidescan.canal_pixel_size_m = 0.5
    cl = (np.array([33.4999, 33.5000, 33.5002]),
          np.array([-111.820, -111.810, -111.800]))   # curved; only usable if honored
    out = tmp_path / "canal_frame.png"
    res = render_from_arrays(ss, lat, lon, heading, speed, mgr, str(out), cfg, centerline=cl)
    assert res is not None and out.exists()
    assert np.allclose(res[0], cl[0])


def test_unproject_broadcasts_scalar_s_array_n():
    frame, lat0, lon0 = _straight_ew_frame()
    s_scalar = frame.cum_len[-1] / 2.0          # one s, many n
    lat, lon = frame.unproject(s_scalar, np.array([-5.0, 0.0, 5.0]))
    assert lat.shape == (3,) and lon.shape == (3,)
    assert lat[0] < lat[1] < lat[2]             # +n = north (left) for an eastbound line


def test_smooth_mosaic():
    from zanjerobot.core.canal_frame import smooth_mosaic
    m = np.zeros((20, 20), dtype=np.float32)
    m[8:12, 8:12] = 4.0                          # a 4x4 patch of returns
    out = smooth_mosaic(m, 0.4, 0.2)             # sigma = 2 px
    assert 3.0 < out[9, 9] <= 4.0                # inside stays ~patch value
    assert out[7, 9] > 0.0                       # just outside blends (continuous, not blocky)
    assert out[0, 0] == 0.0                      # far from any return -> no-data
    assert m[7, 9] == 0.0                        # raw input unchanged (returns a copy)
    assert smooth_mosaic(m, 0.0, 0.2) is m       # <=0 is a no-op passthrough


def test_build_canal_figure_npy_stays_raw_when_filled(tmp_path):
    # display is gap-filled, but the persisted .npy substrate must remain raw (no-data present)
    ss, lat, lon, heading, speed, mgr = _synthetic_run()
    out = tmp_path / "canal_frame.png"
    build_canal_figure(ss, lat, lon, heading, speed, mgr, str(out),
                       pixel_size_m=0.5, min_speed_mps=0.25, dpi=80,
                       centerline=_USER_CL,
                       smooth_m=5.0)              # aggressive smoothing for the DISPLAY only
    raw = np.load(tmp_path / "canal_frame.npy")
    assert (raw == 0).any(), "the .npy substrate must keep no-data (0) cells, not the filled display"


# ---------------------------------------------------------------------------
# project() chunking: bounded memory on a full-resolution point cloud
# ---------------------------------------------------------------------------
# newsite_reach2_tile3_0707 is 50,403 pings x 2,812 samples = 141.7M returns. The old
# implementation allocated full-length (P, 2) float64 temporaries INSIDE the
# per-segment loop -- `diff`, `foot`, `dvec` at 2.27 GB each, ~13 GB of churn per
# segment -- which drove a 24 GB machine into swap and never finished.

def _bendy_frame():
    """A multi-segment centerline, so the per-segment loop runs several times."""
    from zanjerobot.core.canal_frame import CenterlineFrame
    poly_lat = np.array([33.500, 33.5008, 33.5014, 33.5019, 33.5021])
    poly_lon = np.array([-111.805, -111.803, -111.801, -111.799, -111.797])
    return CenterlineFrame(poly_lat, poly_lon, 33.501, -111.801)


def _cloud(n=20_000, seed=0):
    rng = np.random.default_rng(seed)
    return (33.500 + rng.normal(0, 0.0004, n), -111.801 + rng.normal(0, 0.003, n))


def test_chunking_gives_bit_identical_results():
    """Chunk size is a memory knob, never a numerical one."""
    frame = _bendy_frame()
    lat, lon = _cloud()
    s_ref, n_ref = frame.project(lat, lon, chunk_size=len(lat) * 10)   # one pass
    s_chunk, n_chunk = frame.project(lat, lon, chunk_size=1024)        # many passes
    assert np.array_equal(s_ref, s_chunk)
    assert np.array_equal(n_ref, n_chunk)


def test_chunking_is_bit_identical_with_return_dist():
    frame = _bendy_frame()
    lat, lon = _cloud()
    a = frame.project(lat, lon, return_dist=True, chunk_size=len(lat) * 10)
    b = frame.project(lat, lon, return_dist=True, chunk_size=997)   # non-divisor
    for ref, chunked in zip(a, b):
        assert np.array_equal(ref, chunked)


def test_peak_memory_per_point_stays_small():
    """The regression guard: per-segment temporaries must not scale with the cloud.

    Unavoidable cost is the three full-length output arrays (24 B/point). The old
    unchunked loop also held P, diff, foot, dvec and dvec**2 at full length —
    ~130 B/point live during every segment iteration, which is what put a 141.7M
    return cloud (2.27 GB per temporary) into swap. Chunked, the temporaries are a
    fixed ~67 MB regardless of cloud size, so bytes-per-point collapses toward the
    output floor. 64 B/point sits clearly between the two regimes.
    """
    import tracemalloc
    frame = _bendy_frame()
    n = 200_000
    lat, lon = _cloud(n)
    tracemalloc.start()
    tracemalloc.reset_peak()
    frame.project(lat, lon, chunk_size=4096)
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    per_point = peak / n
    assert per_point < 64, f"{per_point:.0f} B/point — temporaries are scaling with the cloud"


def test_default_chunking_still_projects_correctly():
    """No chunk_size given: same answers as the explicit single-pass call."""
    frame = _bendy_frame()
    lat, lon = _cloud(5000)
    s_a, n_a = frame.project(lat, lon)
    s_b, n_b = frame.project(lat, lon, chunk_size=len(lat) * 10)
    assert np.array_equal(s_a, s_b) and np.array_equal(n_a, n_b)


# ---------------------------------------------------------------------------
# Streaming binner: never holds the whole return cloud
# ---------------------------------------------------------------------------
# Chunking project() capped the per-segment temporaries, but bin_canal_mosaic
# still took the ENTIRE cloud as three full-length arrays. Measured on the real
# newsite_reach2_tile3_0707 at quarter scale, the full-resolution peak extrapolated to
# ~13.3 GB — still swap territory on a 24 GB machine. The streaming binner walks
# the image in ping blocks instead, so peak scales with the block, not the run.
# bin_canal_mosaic is the ORACLE here: the streaming result must match it exactly.

def _synthetic_swath(n_pings=400, n_samples=64, seed=3):
    rng = np.random.default_rng(seed)
    img = rng.integers(1, 200, (n_pings, n_samples)).astype(np.float32)
    lat = np.linspace(33.500, 33.5035, n_pings)
    lon = np.linspace(-111.805, -111.799, n_pings)
    hdg = np.full(n_pings, 60.0)
    return img, lat, lon, hdg


def _bendy_frame_for(lat, lon):
    from zanjerobot.core.canal_frame import CenterlineFrame
    k = max(1, len(lat) // 6)
    return CenterlineFrame(lat[::k], lon[::k], float(lat.mean()), float(lon.mean()))


def test_streaming_binner_matches_the_whole_cloud_binner_exactly():
    from zanjerobot.core.canal_frame import bin_canal_mosaic_streaming
    from zanjerobot.core.georef import iter_sidescan_returns
    img, lat, lon, hdg = _synthetic_swath()
    frame = _bendy_frame_for(lat, lon)
    mgr = 20.0

    lats, lons, vals = iter_sidescan_returns(img, lat, lon, hdg, mgr)
    ref, ref_s, ref_n = bin_canal_mosaic(lats, lons, vals, frame,
                                         n_max=mgr, pixel_size_m=0.5)
    got, got_s, got_n = bin_canal_mosaic_streaming(
        img, lat, lon, hdg, mgr, frame, n_max=mgr, pixel_size_m=0.5,
        ping_chunk=37)                      # deliberately not a divisor of 400
    assert got.shape == ref.shape
    assert np.array_equal(got, ref)         # bit-identical, not merely close
    assert got_s == ref_s and got_n == ref_n


def test_streaming_binner_is_invariant_to_block_size():
    from zanjerobot.core.canal_frame import bin_canal_mosaic_streaming
    img, lat, lon, hdg = _synthetic_swath()
    frame = _bendy_frame_for(lat, lon)
    a, _, _ = bin_canal_mosaic_streaming(img, lat, lon, hdg, 20.0, frame,
                                         n_max=20.0, pixel_size_m=0.5, ping_chunk=10_000)
    b, _, _ = bin_canal_mosaic_streaming(img, lat, lon, hdg, 20.0, frame,
                                         n_max=20.0, pixel_size_m=0.5, ping_chunk=13)
    assert np.array_equal(a, b)


def test_streaming_binner_peak_does_not_scale_with_ping_count():
    """The regression guard: double the pings, peak stays flat."""
    import tracemalloc
    from zanjerobot.core.canal_frame import bin_canal_mosaic_streaming

    def peak_for(n_pings):
        img, lat, lon, hdg = _synthetic_swath(n_pings=n_pings)
        frame = _bendy_frame_for(lat, lon)
        tracemalloc.start(); tracemalloc.reset_peak()
        bin_canal_mosaic_streaming(img, lat, lon, hdg, 20.0, frame,
                                   n_max=20.0, pixel_size_m=0.5, ping_chunk=64)
        peak = tracemalloc.get_traced_memory()[1]
        tracemalloc.stop()
        return peak

    small, large = peak_for(400), peak_for(1600)     # 4x the pings
    assert large < small * 1.6, f"peak grew {large / small:.1f}x for 4x the pings"


def test_streaming_binner_handles_an_all_zero_image():
    from zanjerobot.core.canal_frame import bin_canal_mosaic_streaming
    img, lat, lon, hdg = _synthetic_swath(n_pings=50)
    frame = _bendy_frame_for(lat, lon)
    mosaic, s_edges, n_edges = bin_canal_mosaic_streaming(
        np.zeros_like(img), lat, lon, hdg, 20.0, frame, n_max=20.0,
        pixel_size_m=0.5, ping_chunk=16)
    assert mosaic.shape == (1, 1) and n_edges == (-20.0, 20.0)
