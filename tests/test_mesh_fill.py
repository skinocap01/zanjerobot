import numpy as np
from zanjerobot.core.mesh_fill import smooth_track
from zanjerobot.core.georef import col_ground_range
from zanjerobot.core.mesh_fill import supersample_and_bin
from zanjerobot.core.tiles import lonlat_to_global_pixel, TILE_PX
from zanjerobot.core.mesh_fill import build_sidescan_tiles
from zanjerobot.config import PipelineConfig


def _quantized_east_track(n=200, step_pings=4):
    # boat moving due east, but GPS position updates only every `step_pings`
    # pings (staircase): east advances in blocks, north ~ 0.
    lat0, lon0 = 33.5, -111.8
    east_m = np.repeat(np.arange(n // step_pings) * 0.2, step_pings)[:n]
    from zanjerobot.core.geometry import from_local_enu
    lat, lon = from_local_enu(east_m, np.zeros_like(east_m), lat0, lon0)
    return np.asarray(lat), np.asarray(lon)


def test_smooth_track_removes_staircase():
    lat, lon = _quantized_east_track()
    hdg = np.full(lat.shape, 90.0)          # nominal east
    speed = np.full(lat.shape, 0.7)
    slat, slon, shead = smooth_track(lat, lon, hdg, speed,
                                     window=21, order=2, min_speed=0.15)
    from zanjerobot.core.geometry import to_local_enu
    e, n = to_local_enu(slat, slon, lat[0], lon[0])
    de = np.diff(e)
    # staircase (many zero-length steps) is gone: the smoothed track advances
    assert np.median(de) > 0
    assert (de[5:-5] > 0).mean() > 0.9      # strictly advancing in the interior
    # tangent heading points east (~90 deg compass) for an east-going track
    assert np.median(np.abs(shead[5:-5] - 90.0)) < 5.0


def test_smooth_track_low_speed_falls_back_to_gps_heading():
    lat, lon = _quantized_east_track()
    hdg = np.full(lat.shape, 42.0)
    speed = np.zeros_like(lat)              # stationary -> tangent undefined
    slat, slon, shead = smooth_track(lat, lon, hdg, speed,
                                     window=21, order=2, min_speed=0.15)
    assert np.allclose(shead, 42.0, atol=1.0)


def test_col_ground_range_symmetry():
    gr, side = col_ground_range(11, 10.0)   # center index = 5
    assert gr[5] == 0.0                      # nadir
    assert side[0] == -90.0 and side[-1] == 90.0
    assert gr[0] > 0 and gr[-1] > 0


def test_supersample_fills_alongtrack_gap():
    # two pings a big along-track gap apart (east-going), constant backscatter.
    lat0, lon0 = 33.5, -111.8
    from zanjerobot.core.geometry import from_local_enu
    east = np.array([0.0, 2.0])              # 2 m apart -> gap >> pixel at z=22
    lat, lon = from_local_enu(east, np.zeros(2), lat0, lon0)
    head = np.full(2, 90.0)
    ss_rows = np.ones((2, 21), dtype=np.float32)   # 21 samples, constant
    zoom = 22
    # pixel size (m) at this latitude, then target half-pixel along-track
    res = 156543.03392 * np.cos(np.radians(lat0)) / (2 ** zoom)
    tiles_sumcnt, bounds = supersample_and_bin(
        np.asarray(lat), np.asarray(lon), head, ss_rows,
        max_ground_range=5.0, max_zoom=zoom, along_target_m=0.5 * res,
        gap_max_m=5.0,
    )
    assert tiles_sumcnt, "expected non-empty tile accumulators"
    # reconstruct the set of filled global-pixel x at the nadir band and assert
    # the along-track x-range is contiguous (no barcode gaps).
    xs = []
    for (tx, ty), (s, c) in tiles_sumcnt.items():
        ys, xcols = np.nonzero(c)
        xs.extend((tx * TILE_PX + xcols).tolist())
    xs = np.unique(xs)
    assert xs.size > 5
    assert xs.max() - xs.min() + 1 == xs.size    # contiguous, no gaps


def test_supersample_constant_input_constant_output():
    lat0, lon0 = 33.5, -111.8
    from zanjerobot.core.geometry import from_local_enu
    east = np.linspace(0, 1, 20)
    lat, lon = from_local_enu(east, np.zeros(20), lat0, lon0)
    head = np.full(20, 90.0)
    ss_rows = np.full((20, 21), 0.7, dtype=np.float32)
    zoom = 22
    res = 156543.03392 * np.cos(np.radians(lat0)) / (2 ** zoom)
    tiles_sumcnt, _ = supersample_and_bin(
        np.asarray(lat), np.asarray(lon), head, ss_rows, 5.0, zoom, 0.5 * res, 5.0)
    for (_, _), (s, c) in tiles_sumcnt.items():
        m = c > 0
        if m.any():
            vals = s[m] / c[m]
            assert np.allclose(vals, 0.7, atol=1e-4)


def test_build_sidescan_tiles_end_to_end(tmp_path):
    from zanjerobot.core.geometry import from_local_enu
    lat0, lon0 = 33.5, -111.8
    east = np.linspace(0, 5, 60)
    lat, lon = from_local_enu(east, np.zeros(60), lat0, lon0)
    head = np.full(60, 90.0)
    speed = np.full(60, 0.7)
    ss_rows = np.random.default_rng(0).uniform(0.2, 1.0, (60, 41)).astype(np.float32)
    cfg = PipelineConfig()
    cfg.sidescan.overlay_tile_max_zoom = 21   # keep the test light
    info = build_sidescan_tiles(np.asarray(lat), np.asarray(lon), head, speed,
                                ss_rows, max_ground_range=8.0,
                                out_dir=tmp_path / "tiles", config=cfg)
    assert info is not None
    assert info["max_zoom"] == 21
    assert info["min_zoom"] <= info["max_zoom"]
    assert len(info["bounds"]) == 2
    # at least one PNG written at max zoom
    from pathlib import Path
    assert any(Path(info["dir"]).glob(f"{info['max_zoom']}/*/*.png"))


# ---------------------------------------------------------------------------
# Contrast stretch must not depend on the canal trim.
# The 5/95 window was derived from surviving pixels only, so trimming away the
# dark out-of-canal returns lifted vmin into the bed's own range and clipped
# object SHADOWS to solid black -- destroying the very feature that identifies
# an object. Measured on newsite_reach2_tile1_0707: 8.37% of object-region pixels
# clipped when trimmed vs 0.00% untrimmed.
# ---------------------------------------------------------------------------

def _dark_edged_run(n_pings=60, n_samples=41, mgr=8.0, W=4.0):
    """East-going track whose OUTER samples are dark and inner samples bright,
    plus a centerline frame that trims exactly those dark outer samples."""
    from zanjerobot.core.geometry import from_local_enu
    from zanjerobot.core.canal_frame import CenterlineFrame
    from zanjerobot.core.georef import col_ground_range
    lat0, lon0 = 33.5, -111.8
    east = np.linspace(0, 5, n_pings)
    lat, lon = from_local_enu(east, np.zeros(n_pings), lat0, lon0)
    head = np.full(n_pings, 90.0)
    speed = np.full(n_pings, 0.7)
    gr, _side = col_ground_range(n_samples, mgr)
    rng = np.random.default_rng(0)
    rows = np.where(np.abs(gr)[None, :] <= W,
                    rng.uniform(0.8, 1.2, (n_pings, n_samples)),
                    rng.uniform(0.05, 0.15, (n_pings, n_samples))).astype(np.float32)
    frame = CenterlineFrame(np.asarray(lat), np.asarray(lon), lat0, lon0)
    return np.asarray(lat), np.asarray(lon), head, speed, rows, frame, mgr, W


def _tiles(tmp_path, name, *, frame=None, W=None, stretch=None):
    lat, lon, head, speed, rows, fr, mgr, half = _dark_edged_run()
    cfg = PipelineConfig()
    cfg.sidescan.overlay_tile_max_zoom = 21
    kw = {} if stretch is None else {"stretch": stretch}
    return build_sidescan_tiles(lat, lon, head, speed, rows, max_ground_range=mgr,
                                out_dir=tmp_path / name, config=cfg,
                                frame=(fr if frame else None),
                                half_width_m=(half if frame else None), **kw)


def test_tiles_report_the_stretch_they_used(tmp_path):
    info = _tiles(tmp_path, "a")
    assert "vmin" in info and "vmax" in info
    assert info["vmin"] < info["vmax"]


def test_trim_shifts_the_derived_stretch(tmp_path):
    """Characterises the bug: derived-from-survivors makes vmin trim-dependent."""
    plain = _tiles(tmp_path, "plain")
    trimmed = _tiles(tmp_path, "trimmed", frame=True)
    assert trimmed["vmin"] > plain["vmin"] + 0.3, (
        f"expected the trim to lift vmin: {plain['vmin']:.3f} -> {trimmed['vmin']:.3f}")


def test_supplied_stretch_makes_the_render_trim_independent(tmp_path):
    """The fix: pass the pre-trim window and the trimmed render keeps it."""
    plain = _tiles(tmp_path, "p2", stretch=(0.10, 1.90))
    trimmed = _tiles(tmp_path, "t2", frame=True, stretch=(0.10, 1.90))
    assert (plain["vmin"], plain["vmax"]) == (0.10, 1.90)
    assert (trimmed["vmin"], trimmed["vmax"]) == (0.10, 1.90)
