import numpy as np
from zanjerobot.core.canal_frame import CenterlineFrame
from zanjerobot.core.georef import col_ground_range
from zanjerobot.core.canal_trim import compute_canal_cutoff, apply_canal_cutoff

def _straight_frame(lon_c=-111.9, lat_a=33.400, lat_b=33.410, npts=50):
    lat = np.linspace(lat_a, lat_b, npts); lon = np.full(npts, lon_c)
    return CenterlineFrame(lat, lon, float(lat.mean()), lon_c)

def test_centered_boat_symmetric_cutoff():
    frame = _straight_frame(); W = 6.0
    cut = compute_canal_cutoff(np.array([33.405]), np.array([-111.9]), np.array([0.0]),
                               np.array([1.0]), 15.0, 200, frame, W, 0.25, step_m=0.1)
    assert np.allclose(cut[0], [W, W], atol=0.3)   # both walls ~W from a centered boat

def test_offset_boat_asymmetric_cutoff():
    frame = _straight_frame(); W = 6.0; d = 2.0
    m_per_deg_lon = 111_320.0 * np.cos(np.radians(33.405))
    plon = np.array([-111.9 + d / m_per_deg_lon])    # boat 2 m east of centerline
    cut = compute_canal_cutoff(np.array([33.405]), plon, np.array([0.0]),
                               np.array([1.0]), 15.0, 200, frame, W, 0.25, step_m=0.1)
    port, stbd = cut[0]
    assert abs((port + stbd) - 2 * W) < 0.5          # walls are 2W apart
    assert abs(abs(port - stbd) - 2 * d) < 0.5       # boat offset shows as the L/R difference

def test_stationary_ping_still_trimmed():
    # stationary pings (low speed) are now trimmed too — the cutoff uses the smoothed
    # heading the mosaic is drawn with, so it removes what appears outside the walls.
    frame = _straight_frame()
    cut = compute_canal_cutoff(np.array([33.405]), np.array([-111.9]), np.array([0.0]),
                               np.array([0.1]), 15.0, 200, frame, 6.0, 0.25, step_m=0.1)
    assert np.isfinite(cut[0]).all()          # trimmed despite low speed
    assert np.allclose(cut[0], [6.0, 6.0], atol=0.3)

def test_nonfinite_position_is_nan():
    # only a ping with non-finite geometry yields a NaN (keep-all) cutoff
    frame = _straight_frame()
    cut = compute_canal_cutoff(np.array([np.nan]), np.array([-111.9]), np.array([0.0]),
                               np.array([1.0]), 15.0, 200, frame, 6.0, 0.25, step_m=0.1)
    assert np.isnan(cut[0]).all()

def test_parallel_heading_keeps_to_max():
    # heading 90 (east) makes the cross-track N-S, i.e. ALONG the N-S canal -> |n| never reaches W
    frame = _straight_frame()
    cut = compute_canal_cutoff(np.array([33.405]), np.array([-111.9]), np.array([90.0]),
                               np.array([1.0]), 15.0, 200, frame, 6.0, 0.25, step_m=0.1)
    assert np.allclose(cut[0], [15.0, 15.0], atol=0.6)

def test_apply_zeros_beyond_cutoff():
    ss = np.ones((1, 200), dtype=float); mgr = 15.0
    out = apply_canal_cutoff(ss, np.array([[6.0, 9.0]]), mgr)
    gr, side = col_ground_range(200, mgr)
    assert np.all(out[0][(side < 0) & (gr > 6.0)] == 0)     # port beyond 6 m zeroed
    assert np.all(out[0][(side > 0) & (gr > 9.0)] == 0)     # stbd beyond 9 m zeroed
    assert np.all(out[0][(side < 0) & (gr <= 6.0)] == 1)    # inner port kept
    assert np.all(out[0][(side > 0) & (gr <= 9.0)] == 1)    # inner stbd kept

def test_apply_nan_cutoff_keeps_all():
    out = apply_canal_cutoff(np.ones((1, 200)), np.array([[np.nan, np.nan]]), 15.0)
    assert np.all(out == 1)

import json
from pathlib import Path
from zanjerobot.config import PipelineConfig
from zanjerobot.stages.sidescan import _trim_to_canal

def _write_centerline(path, lon_c=-111.9, lat_a=33.400, lat_b=33.410, npts=20):
    lat = np.linspace(lat_a, lat_b, npts)
    gj = {"type": "FeatureCollection", "features": [{
        "type": "Feature", "properties": {},
        "geometry": {"type": "LineString",
                     "coordinates": [[lon_c, float(la)] for la in lat]}}]}
    Path(path).write_text(json.dumps(gj))

def test_trim_disabled_is_passthrough(tmp_path):
    cfg = PipelineConfig()   # canal_trim_enabled defaults False
    ss = np.ones((3, 200))
    out, cut = _trim_to_canal(ss, np.array([33.405]*3), np.array([-111.9]*3),
                              np.zeros(3), np.ones(3), 15.0, tmp_path, cfg)
    assert cut is None and np.all(out == 1)

def test_trim_enabled_zeros_outside_and_persists(tmp_path):
    from zanjerobot.stages.sidescan import persist_aligned_cutoff
    gj = tmp_path / "cl.geojson"; _write_centerline(gj)
    cfg = PipelineConfig()
    cfg.sidescan.canal_trim_enabled = True
    cfg.sidescan.canal_trim_half_width_m = 6.0
    cfg.sidescan.canal_centerline_geojson = str(gj)
    n = 5
    ss = np.ones((n, 200))
    out, cut = _trim_to_canal(ss, np.array([33.405]*n), np.array([-111.9]*n),
                              np.zeros(n), np.ones(n), 15.0, tmp_path, cfg)
    assert cut.shape == (n, 2)
    assert np.isfinite(cut).mean() > 0.8
    assert out.sum() < ss.sum()                       # something was trimmed
    # Simulate run_sidescan's call to persist_aligned_cutoff
    persist_aligned_cutoff(tmp_path, cut, n)
    assert (tmp_path / "cutoff_range.npy").exists()

import folium
from folium.vector_layers import PolyLine
from zanjerobot.stages.integration import _canal_band_layers, _canal_band_layer_for_run

def test_canal_band_layers_builds_two_wall_lines():
    lat = np.linspace(33.400, 33.410, 20); lon = np.full(20, -111.9)
    layer = _canal_band_layers(lat, lon, 6.0)
    assert isinstance(layer, folium.FeatureGroup)
    lines = [c for c in layer._children.values() if isinstance(c, PolyLine)]
    assert len(lines) == 2                     # port wall + starboard wall (centerline is its own layer)
    m = folium.Map(); layer.add_to(m); folium.LayerControl().add_to(m)
    assert "Canal trim" in m._repr_html_()

def test_canal_band_layers_none_for_degenerate_polyline():
    assert _canal_band_layers([33.4], [-111.9], 6.0) is None   # <2 vertices

def test_canal_band_layer_for_run_falls_back_to_config_geojson(tmp_path):
    from zanjerobot.config import PipelineConfig
    gj = tmp_path / "cl.geojson"; _write_centerline(gj)
    (tmp_path / "03_sidescan").mkdir(parents=True)   # no canal_trim.json -> config fallback
    cfg = PipelineConfig()
    cfg.sidescan.canal_centerline_geojson = str(gj)
    cfg.sidescan.canal_trim_half_width_m = 6.0
    layer = _canal_band_layer_for_run(tmp_path / "04_integration", cfg)
    assert isinstance(layer, folium.FeatureGroup)


# --- mesh-fill display trim (geographic |n|>W mask at render positions) ---
from zanjerobot.core.mesh_fill import supersample_and_bin

def _tile_count(tiles):
    return sum(int((c > 0).sum()) for _k, (s, c) in tiles.items())

def test_meshfill_masks_returns_outside_band():
    # straight N-S centerline; two nearby pings heading north with a wide E-W swath
    frame = _straight_frame()
    slat = np.array([33.40500, 33.40503]); slon = np.array([-111.9, -111.9])
    shead = np.array([0.0, 0.0])
    ss = np.ones((2, 200))
    kw = dict(max_zoom=20, along_target_m=1.0, gap_max_m=5.0)
    unmasked, _ = supersample_and_bin(slat, slon, shead, ss, 15.0, **kw)
    masked, _ = supersample_and_bin(slat, slon, shead, ss, 15.0,
                                    frame=frame, half_width_m=6.0, **kw)
    assert _tile_count(masked) < _tile_count(unmasked)          # out-of-band pixels dropped
    # W larger than the swath removes nothing (identical to unmasked)
    huge, _ = supersample_and_bin(slat, slon, shead, ss, 15.0,
                                  frame=frame, half_width_m=1000.0, **kw)
    assert _tile_count(huge) == _tile_count(unmasked)
    # a tiny band keeps far fewer than a 6 m band
    tiny, _ = supersample_and_bin(slat, slon, shead, ss, 15.0,
                                  frame=frame, half_width_m=0.5, **kw)
    assert _tile_count(tiny) < _tile_count(masked)

def test_meshfill_no_frame_is_unchanged():
    # frame=None -> backward-compatible, no masking
    frame = _straight_frame()
    slat = np.array([33.40500, 33.40503]); slon = np.array([-111.9, -111.9])
    shead = np.array([0.0, 0.0]); ss = np.ones((2, 200))
    kw = dict(max_zoom=20, along_target_m=1.0, gap_max_m=5.0)
    a, _ = supersample_and_bin(slat, slon, shead, ss, 15.0, **kw)
    b, _ = supersample_and_bin(slat, slon, shead, ss, 15.0, frame=None, half_width_m=None, **kw)
    assert _tile_count(a) == _tile_count(b)


def test_project_return_dist_capsule_endcap():
    # dist > |n| past the polyline ends (where the signed perpendicular collapses),
    # but dist == |n| for an interior point — the reason the trim masks on dist.
    frame = _straight_frame()   # N-S line, lat 33.400..33.410 at lon -111.9
    # point ~111 m SOUTH of the start, on the centerline longitude: n collapses to ~0
    s, n, d = frame.project(np.array([33.399]), np.array([-111.9]), return_dist=True)
    assert abs(n[0]) < 0.5        # perpendicular offset collapses at the end
    assert d[0] > 100             # true distance is large -> would be masked out
    # interior point 5 m east of the centerline: dist == |n|
    m_per_deg_lon = 111_320.0 * np.cos(np.radians(33.405))
    s2, n2, d2 = frame.project(np.array([33.405]),
                               np.array([-111.9 + 5.0 / m_per_deg_lon]), return_dist=True)
    assert abs(abs(n2[0]) - d2[0]) < 0.1


def test_write_xyz_tiles_clears_stale_tiles(tmp_path):
    # a stale tile from a prior run must not survive a fresh write (the artifact-
    # -persists-across-reruns bug: tiles were never cleared before writing).
    from zanjerobot.core.tiles import write_xyz_tiles, TILE_PX
    from zanjerobot.core.plotting import SONAR_CMAP
    out = tmp_path / "tiles"
    stale = out / "20" / "999" / "999.png"
    stale.parent.mkdir(parents=True)
    stale.write_bytes(b"stale")
    s = np.ones((TILE_PX, TILE_PX), np.float32)
    c = np.ones((TILE_PX, TILE_PX), np.float32)
    write_xyz_tiles({(100, 100): [s, c]}, max_zoom=20, min_zoom=20,
                    out_dir=out, cmap=SONAR_CMAP, vmin=0.0, vmax=1.0)
    assert not stale.exists()                                  # stale tile gone
    assert (out / "20" / "100" / "100.png").exists()           # fresh tile written


def test_trim_with_inmemory_centerline(tmp_path):
    from zanjerobot.stages.sidescan import persist_aligned_cutoff
    # an in-memory centerline (e.g. from the notebook picker) drives the trim,
    # no geojson file needed — as long as canal_trim_enabled is set.
    cfg = PipelineConfig()
    cfg.sidescan.canal_trim_enabled = True
    cfg.sidescan.canal_trim_half_width_m = 6.0
    poly_lat = np.linspace(33.400, 33.410, 20); poly_lon = np.full(20, -111.9)
    n = 5
    ss = np.ones((n, 200))
    out, cut = _trim_to_canal(ss, np.array([33.405] * n), np.array([-111.9] * n),
                              np.zeros(n), np.ones(n), 15.0, tmp_path, cfg,
                              centerline=(poly_lat, poly_lon))
    assert cut is not None and cut.shape == (n, 2)
    assert out.sum() < ss.sum()
    # Simulate run_sidescan's call to persist_aligned_cutoff
    persist_aligned_cutoff(tmp_path, cut, n)
    assert (tmp_path / "cutoff_range.npy").exists()

def test_canal_frame_explicit_half_width_overrides_config():
    # The notebook's CANAL_HALF_WIDTH_M is passed explicitly and must win over the
    # yaml value, mirroring how an in-memory `centerline` overrides the geojson path.
    from zanjerobot.stages.sidescan import _canal_frame
    cfg = PipelineConfig()
    cfg.sidescan.canal_trim_enabled = True
    cfg.sidescan.canal_trim_half_width_m = 6.0
    poly_lat = np.linspace(33.400, 33.410, 20); poly_lon = np.full(20, -111.9)
    _frame, W, _poly = _canal_frame(cfg, np.array([33.405]), np.array([-111.9]),
                                    centerline=(poly_lat, poly_lon), half_width_m=9.0)
    assert W == 9.0


def test_canal_frame_falls_back_to_config_half_width():
    # No notebook override (CLI path) -> the yaml value drives the trim.
    from zanjerobot.stages.sidescan import _canal_frame
    cfg = PipelineConfig()
    cfg.sidescan.canal_trim_enabled = True
    cfg.sidescan.canal_trim_half_width_m = 6.0
    poly_lat = np.linspace(33.400, 33.410, 20); poly_lon = np.full(20, -111.9)
    _frame, W, _poly = _canal_frame(cfg, np.array([33.405]), np.array([-111.9]),
                                    centerline=(poly_lat, poly_lon))
    assert W == 6.0


def test_trim_to_canal_honors_explicit_half_width(tmp_path):
    # The override must reach the ACTUAL cutoff computation, not just be reported:
    # a wider W keeps strictly more signal than the narrow config value.
    cfg = PipelineConfig()
    cfg.sidescan.canal_trim_enabled = True
    cfg.sidescan.canal_trim_half_width_m = 4.0
    poly_lat = np.linspace(33.400, 33.410, 20); poly_lon = np.full(20, -111.9)
    n = 5
    ss = np.ones((n, 200))
    args = (np.array([33.405] * n), np.array([-111.9] * n),
            np.zeros(n), np.ones(n), 15.0, tmp_path, cfg)
    narrow, cut_narrow = _trim_to_canal(ss, *args, centerline=(poly_lat, poly_lon))
    wide, cut_wide = _trim_to_canal(ss, *args, centerline=(poly_lat, poly_lon),
                                    half_width_m=10.0)
    assert wide.sum() > narrow.sum()
    assert np.nanmax(cut_wide) > np.nanmax(cut_narrow)


def test_trim_inmemory_centerline_still_needs_enabled(tmp_path):
    cfg = PipelineConfig()   # canal_trim_enabled defaults False
    poly_lat = np.linspace(33.400, 33.410, 20); poly_lon = np.full(20, -111.9)
    out, cut = _trim_to_canal(np.ones((3, 200)), np.array([33.405] * 3),
                              np.array([-111.9] * 3), np.zeros(3), np.ones(3),
                              15.0, tmp_path, cfg, centerline=(poly_lat, poly_lon))
    assert cut is None and np.all(out == 1)   # disabled -> no trim even with a centerline


def test_persist_aligned_cutoff_writes_all_nan_when_none(tmp_path):
    from zanjerobot.stages.sidescan import persist_aligned_cutoff
    out = persist_aligned_cutoff(tmp_path, None, n_pings=5)
    assert out.shape == (5, 2) and np.isnan(out).all()
    loaded = np.load(tmp_path / "cutoff_range.npy")
    assert loaded.shape == (5, 2) and np.isnan(loaded).all()


def test_persist_aligned_cutoff_writes_real_cutoff(tmp_path):
    from zanjerobot.stages.sidescan import persist_aligned_cutoff
    cutoff = np.array([[3.0, 4.0], [np.nan, np.nan], [5.0, 6.0]])
    out = persist_aligned_cutoff(tmp_path, cutoff, n_pings=3)
    loaded = np.load(tmp_path / "cutoff_range.npy")
    assert np.allclose(loaded, cutoff, equal_nan=True) and np.allclose(out, cutoff, equal_nan=True)


# ---------------------------------------------------------------------------
# canal-trim metadata persistence — so the ±W map band is drawn from the EXACT
# centerline + W the trim used (matches by construction), not re-guessed from
# config (which can drift: config W vs a notebook CONTROL override, or the
# configured geojson vs the picker's in-memory centerline).
# ---------------------------------------------------------------------------

def test_save_and_load_canal_trim_meta_roundtrip(tmp_path):
    from zanjerobot.core.canal_trim import save_canal_trim_meta, load_canal_trim_meta
    ss = tmp_path / "03_sidescan"; ss.mkdir(parents=True)
    plat = np.array([33.40, 33.41]); plon = np.array([-111.90, -111.905])
    save_canal_trim_meta(ss, plat, plon, 8.5)
    meta = load_canal_trim_meta(tmp_path)   # takes the RUN dir, finds 03_sidescan/
    assert meta["half_width_m"] == 8.5
    assert np.allclose(meta["centerline_lat"], plat)
    assert np.allclose(meta["centerline_lon"], plon)


def test_load_canal_trim_meta_missing_returns_none(tmp_path):
    from zanjerobot.core.canal_trim import load_canal_trim_meta
    (tmp_path / "03_sidescan").mkdir(parents=True)
    assert load_canal_trim_meta(tmp_path) is None


# ---------------------------------------------------------------------------
# Shareable trim spec — one traced centerline + W, reused by every annotator so
# the trim (and therefore the labelable band) is identical across machines.
# ---------------------------------------------------------------------------

def test_trim_spec_round_trips_line_and_half_width(tmp_path):
    from zanjerobot.core.canal_trim import save_trim_spec, load_trim_spec
    lat = [33.400, 33.402, 33.404]
    lon = [-111.900, -111.901, -111.902]
    p = save_trim_spec(tmp_path / "sub" / "newsite_dirty_0707.json", lat, lon, 8.5,
                       run="newsite_dirty_0707")
    assert p.exists()
    spec = load_trim_spec(p)
    assert spec["centerline_lat"] == lat
    assert spec["centerline_lon"] == lon
    assert spec["half_width_m"] == 8.5
    assert spec["run"] == "newsite_dirty_0707"


def test_load_trim_spec_missing_or_corrupt_returns_none(tmp_path):
    from zanjerobot.core.canal_trim import load_trim_spec
    assert load_trim_spec(tmp_path / "nope.json") is None
    bad = tmp_path / "bad.json"
    bad.write_text("{not json")
    assert load_trim_spec(bad) is None


def test_run_trim_meta_is_readable_as_a_trim_spec(tmp_path):
    """One schema: what a run writes is exactly what a shared spec file holds, so
    a run's canal_trim.json can be handed to another annotator directly."""
    from zanjerobot.core.canal_trim import (save_canal_trim_meta, load_canal_trim_meta,
                                        load_trim_spec)
    ss = tmp_path / "03_sidescan"
    p = save_canal_trim_meta(ss, [33.40, 33.41], [-111.90, -111.90], 8.5)
    assert load_trim_spec(p)["half_width_m"] == 8.5
    assert load_canal_trim_meta(tmp_path)["centerline_lat"] == [33.40, 33.41]


def test_shared_spec_overrides_the_local_trace_and_width(tmp_path):
    """The whole point: a spec on disk WINS over whatever this notebook traced and
    whatever W its control cell holds, so two annotators cannot trim differently."""
    from zanjerobot.core.canal_trim import save_trim_spec, resolve_trim_spec
    p = save_trim_spec(tmp_path / "spec.json", [33.40, 33.41], [-111.90, -111.90], 8.5)
    lat, lon, W, source = resolve_trim_spec(
        p, centerline=([33.0, 33.1], [-112.0, -112.0]), half_width_m=99.0)
    assert list(lat) == [33.40, 33.41]
    assert list(lon) == [-111.90, -111.90]
    assert W == 8.5          # NOT the caller's 99.0
    assert source == "spec"


def test_resolve_falls_back_to_the_local_trace_when_no_spec(tmp_path):
    from zanjerobot.core.canal_trim import resolve_trim_spec
    lat, lon, W, source = resolve_trim_spec(
        tmp_path / "absent.json", centerline=([33.0, 33.1], [-112.0, -112.0]),
        half_width_m=7.0)
    assert list(lat) == [33.0, 33.1] and W == 7.0
    assert source == "traced"


def test_resolve_with_neither_spec_nor_trace_is_empty(tmp_path):
    from zanjerobot.core.canal_trim import resolve_trim_spec
    lat, lon, W, source = resolve_trim_spec(tmp_path / "absent.json", centerline=None,
                                            half_width_m=7.0)
    assert lat is None and lon is None and source is None


def _pkg_layout(tmp_path, run="r1"):
    """<pkg>/results/<run>/03_sidescan  +  <pkg>/centerlines — the real layout."""
    run_dir = tmp_path / "results" / run
    (run_dir / "03_sidescan").mkdir(parents=True)
    (tmp_path / "centerlines").mkdir()
    return run_dir


def test_find_trim_spec_uses_the_runs_own_meta(tmp_path):
    from zanjerobot.core.canal_trim import save_canal_trim_meta, find_trim_spec
    run_dir = _pkg_layout(tmp_path)
    save_canal_trim_meta(run_dir / "03_sidescan", [33.40, 33.41], [-111.90, -111.90], 8.5)
    spec, source = find_trim_spec(run_dir)
    assert source == "run"
    assert spec["half_width_m"] == 8.5


def test_find_trim_spec_falls_back_to_the_shared_centerline(tmp_path):
    """A fresh run has no meta yet, but the reach's shared line is already published."""
    from zanjerobot.core.canal_trim import save_trim_spec, find_trim_spec
    run_dir = _pkg_layout(tmp_path)
    save_trim_spec(tmp_path / "centerlines" / "r1.json", [33.0, 33.1], [-112.0, -112.0], 7.0)
    spec, source = find_trim_spec(run_dir)
    assert source == "shared"
    assert spec["half_width_m"] == 7.0


def test_find_trim_spec_prefers_the_run_over_the_shared_file(tmp_path):
    from zanjerobot.core.canal_trim import save_canal_trim_meta, save_trim_spec, find_trim_spec
    run_dir = _pkg_layout(tmp_path)
    save_trim_spec(tmp_path / "centerlines" / "r1.json", [33.0, 33.1], [-112.0, -112.0], 7.0)
    save_canal_trim_meta(run_dir / "03_sidescan", [33.40, 33.41], [-111.90, -111.90], 8.5)
    spec, source = find_trim_spec(run_dir)
    assert source == "run" and spec["half_width_m"] == 8.5


def test_find_trim_spec_none_when_neither_exists(tmp_path):
    from zanjerobot.core.canal_trim import find_trim_spec
    assert find_trim_spec(_pkg_layout(tmp_path)) == (None, None)


# --- CLI parity: the trim must find a centerline without the global config key ---

def test_trim_uses_the_shared_centerline_when_config_has_none(tmp_path):
    """canal_centerline_geojson ships as null, so a CLI run has to pick up the
    reach's shared centerlines/<run>.json or the trim silently no-ops."""
    from zanjerobot.config import PipelineConfig
    from zanjerobot.stages.sidescan import _trim_to_canal
    from zanjerobot.core.canal_trim import save_trim_spec
    ss_dir = tmp_path / "results" / "r1" / "03_sidescan"; ss_dir.mkdir(parents=True)
    lat = np.linspace(33.400, 33.410, 20)
    save_trim_spec(tmp_path / "centerlines" / "r1.json", lat, np.full(20, -111.9), 6.0)
    cfg = PipelineConfig()
    cfg.sidescan.canal_trim_enabled = True
    cfg.sidescan.canal_centerline_geojson = None
    n = 5
    ss = np.ones((n, 200))
    trimmed, cut = _trim_to_canal(ss, np.array([33.405] * n), np.array([-111.9] * n),
                                  np.zeros(n), np.ones(n), 15.0, ss_dir, cfg)
    assert cut is not None, "shared centerline must drive the trim"
    assert trimmed.sum() < ss.sum()


def test_shared_spec_half_width_beats_the_config_half_width(tmp_path):
    """W travels with the shared line; a stale config W must not widen the band."""
    from zanjerobot.config import PipelineConfig
    from zanjerobot.stages.sidescan import _trim_to_canal
    from zanjerobot.core.canal_trim import save_trim_spec
    ss_dir = tmp_path / "results" / "r1" / "03_sidescan"; ss_dir.mkdir(parents=True)
    lat = np.linspace(33.400, 33.410, 20)
    save_trim_spec(tmp_path / "centerlines" / "r1.json", lat, np.full(20, -111.9), 6.0)
    cfg = PipelineConfig()
    cfg.sidescan.canal_trim_enabled = True
    cfg.sidescan.canal_centerline_geojson = None
    cfg.sidescan.canal_trim_half_width_m = 100.0      # stale/global W
    n = 5
    _, cut = _trim_to_canal(np.ones((n, 200)), np.array([33.405] * n),
                            np.array([-111.9] * n), np.zeros(n), np.ones(n),
                            15.0, ss_dir, cfg)
    assert cut is not None
    assert np.nanmax(cut) < 10.0, (
        f"cutoff up to {np.nanmax(cut):.1f} m -- used the config's W=100, not the spec's 6")


def test_run_own_trim_meta_drives_the_trim_without_any_config_centerline(tmp_path):
    from zanjerobot.config import PipelineConfig
    from zanjerobot.stages.sidescan import _trim_to_canal
    from zanjerobot.core.canal_trim import save_canal_trim_meta
    ss_dir = tmp_path / "results" / "r1" / "03_sidescan"; ss_dir.mkdir(parents=True)
    lat = np.linspace(33.400, 33.410, 20)
    save_canal_trim_meta(ss_dir, lat, np.full(20, -111.9), 6.0)
    cfg = PipelineConfig()
    cfg.sidescan.canal_trim_enabled = True
    cfg.sidescan.canal_centerline_geojson = None
    n = 5
    _, cut = _trim_to_canal(np.ones((n, 200)), np.array([33.405] * n),
                            np.array([-111.9] * n), np.zeros(n), np.ones(n),
                            15.0, ss_dir, cfg)
    assert cut is not None and np.nanmax(cut) < 10.0


def test_explicit_centerline_still_beats_a_stored_spec(tmp_path):
    """Regression guard: the notebook passes its traced line explicitly and that must
    outrank any spec on disk, or a stale canal_trim.json would silently win."""
    from zanjerobot.config import PipelineConfig
    from zanjerobot.stages.sidescan import _trim_to_canal
    from zanjerobot.core.canal_trim import save_canal_trim_meta
    ss_dir = tmp_path / "results" / "r1" / "03_sidescan"; ss_dir.mkdir(parents=True)
    # a spec pointing a whole degree away -- if it won, the boat would be ~93 km off-axis
    save_canal_trim_meta(ss_dir, np.linspace(33.400, 33.410, 20), np.full(20, -110.9), 6.0)
    cfg = PipelineConfig()
    cfg.sidescan.canal_trim_enabled = True
    cfg.sidescan.canal_centerline_geojson = None
    n = 5
    lat = np.linspace(33.400, 33.410, 20)
    _, cut = _trim_to_canal(np.ones((n, 200)), np.array([33.405] * n),
                            np.array([-111.9] * n), np.zeros(n), np.ones(n), 15.0,
                            ss_dir, cfg,
                            centerline=(lat, np.full(20, -111.9)), half_width_m=6.0)
    assert cut is not None and np.nanmax(cut) < 10.0, "explicit centerline must win"
