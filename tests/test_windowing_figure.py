"""The windowing demo figure — does it draw the windows the pipeline actually cut?

The figure's whole claim is "these are the windows". Its geometry is therefore
tested against `windows.csv` row values directly: an idealised grid that merely
looks plausible would be a lie about the method, which is worse than no figure.
"""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest


# A synthetic run's geometry: 2812 samples (the real corpus width), nadir in the
# middle, 14.94 m per side — so one sample is ~1.06 cm, matching the real runs.
N_SAMPLES = 2812
MAX_GR = 14.94


def _gr():
    from zanjerobot.core.georef import col_ground_range
    return col_ground_range(N_SAMPLES, MAX_GR)[0]


def _windows_df():
    """Two range-adjacent port windows one 1 m stride apart, at the same pings —
    the 50%-overlap pair the figure exists to show."""
    return pd.DataFrame([
        {"side": "port", "ping_start": 100, "ping_end": 151,
         "samp_start": 1190, "samp_end": 1377, "s_along": 10.0, "ground_range": 1.3},
        {"side": "port", "ping_start": 100, "ping_end": 151,
         "samp_start": 1096, "samp_end": 1283, "s_along": 10.0, "ground_range": 2.3},
        {"side": "starboard", "ping_start": 100, "ping_end": 151,
         "samp_start": 1500, "samp_end": 1687, "s_along": 10.0, "ground_range": 1.3},
    ])


def _cum(n_pings=400, step=0.04):
    return np.arange(n_pings) * step


def test_window_rects_convert_ping_and_sample_bounds_to_metres():
    from zanjerobot.analysis.windowing_figure import window_rects
    cum, gr = _cum(), _gr()
    rects = window_rects(_windows_df(), cum, gr, side="port",
                         s_lo=0.0, s_hi=100.0, gr_lo=0.0, gr_hi=10.0)
    assert len(rects) == 2                      # starboard row excluded
    r = rects[0]
    # along-track bounds come from the ping index into the cumulative distance
    assert r["s_lo"] == pytest.approx(cum[100])
    assert r["s_hi"] == pytest.approx(cum[150])
    # a 2 m window really is ~2 m of ground range
    assert (r["gr_hi"] - r["gr_lo"]) == pytest.approx(2.0, abs=0.05)


def test_port_range_bounds_come_out_ordered_despite_inverted_sample_index():
    """On port, ground range INCREASES as the sample index DECREASES. Taking
    gr[samp_start]..gr[samp_end] in index order yields hi..lo, so a rectangle
    built without ordering them has negative height and never renders."""
    from zanjerobot.analysis.windowing_figure import window_rects
    rects = window_rects(_windows_df(), _cum(), _gr(), side="port",
                         s_lo=0.0, s_hi=100.0, gr_lo=0.0, gr_hi=10.0)
    for r in rects:
        assert r["gr_hi"] > r["gr_lo"]


def test_rects_match_windows_csv_rather_than_a_regenerated_grid():
    """Each rectangle's centre must land on the row's own recorded ground_range —
    the figure reports the table, it does not re-derive the tiling."""
    from zanjerobot.analysis.windowing_figure import window_rects
    df = _windows_df()
    rects = window_rects(df, _cum(), _gr(), side="port",
                         s_lo=0.0, s_hi=100.0, gr_lo=0.0, gr_hi=10.0)
    for r, (_, row) in zip(rects, df[df["side"] == "port"].iterrows()):
        centre = 0.5 * (r["gr_lo"] + r["gr_hi"])
        assert centre == pytest.approx(row["ground_range"], abs=0.15)


def test_windows_outside_the_patch_are_dropped():
    from zanjerobot.analysis.windowing_figure import window_rects
    rects = window_rects(_windows_df(), _cum(), _gr(), side="port",
                         s_lo=50.0, s_hi=60.0, gr_lo=0.0, gr_hi=10.0)
    assert rects == []


def test_windows_covering_a_point_finds_the_overlap():
    """The figure's actual claim: a single point on the bed is measured by more
    than one window. If this returns 1 everywhere the stride is not overlapping."""
    from zanjerobot.analysis.windowing_figure import window_rects, windows_covering
    rects = window_rects(_windows_df(), _cum(), _gr(), side="port",
                         s_lo=0.0, s_hi=100.0, gr_lo=0.0, gr_hi=10.0)
    # 1.8 m sits inside window 1 (0.3-2.3) and window 2 (1.3-3.3)
    assert len(windows_covering(rects, s=cum_mid(), gr=1.8)) == 2
    # 0.5 m sits in the first only
    assert len(windows_covering(rects, s=cum_mid(), gr=0.5)) == 1


def cum_mid():
    return _cum()[125]


def _fake_run(tmp_path):
    """A run directory with just the artifacts the figure reads."""
    run = tmp_path / "fake_run"
    ss = run / "03_sidescan"; ss.mkdir(parents=True)
    objs = run / "05_objects"; objs.mkdir(parents=True)
    n_pings = 400
    rng = np.random.default_rng(0)
    img = rng.random((n_pings, N_SAMPLES), dtype=np.float32)
    np.save(ss / "sidescan_corrected.npy", img)
    lat = 33.6 + np.arange(n_pings) * 3.6e-7        # ~0.04 m per ping
    # The track WEAVES across the canal while the centerline runs straight, so raw
    # cumulative track distance and canal-frame s genuinely differ — which is the
    # condition that made the two coordinates silently swappable on real runs.
    lon = -112.19 + 2.0e-6 * np.sin(np.arange(n_pings) / 25.0)
    import json
    (ss / "canal_trim.json").write_text(json.dumps({
        "centerline_lat": [float(lat[0]), float(lat[-1])],
        "centerline_lon": [-112.19, -112.19],
        "half_width_m": 7.3}))
    np.savez(ss / "sidescan_pings.npz", lat=lat, lon=lon,
             heading=np.zeros(n_pings), depth=np.full(n_pings, 2.0),
             max_range=np.full(n_pings, MAX_GR),
             max_ground_range=np.array(MAX_GR))
    _windows_df().to_csv(objs / "windows.csv", index=False)
    return run


def test_figure_writes_a_png_and_reports_the_overlap(tmp_path):
    from zanjerobot.analysis.windowing_figure import windowing_figure
    run = _fake_run(tmp_path)
    out = tmp_path / "fig_windowing.png"
    info = windowing_figure(run, out, s_center=5.0, side="port",
                            half_span_m=6.0, gr_range=(0.0, 6.0))
    assert out.exists() and out.stat().st_size > 0
    assert info["n_windows_drawn"] == 2
    assert info["coverage_at_probe"] >= 1


def test_figure_refuses_a_patch_with_no_windows(tmp_path):
    """Silently drawing a bare patch with no boxes would look like a working
    figure that proves nothing — refuse instead."""
    from zanjerobot.analysis.windowing_figure import windowing_figure
    run = _fake_run(tmp_path)
    # s=12 m is inside the fake run (0-16 m) but past its only windows (~4-6 m),
    # so this exercises the no-windows guard rather than the empty-patch one.
    with pytest.raises(ValueError, match="no windows"):
        windowing_figure(run, tmp_path / "x.png", s_center=12.0, side="port",
                         half_span_m=2.0, gr_range=(0.0, 6.0))


def test_s_axis_is_canal_frame_s_not_raw_track_distance(tmp_path):
    """The x axis must be the canal-frame ``s`` that ``windows.csv``'s ``s_along``
    and the adjudication cells use — NOT cumulative track distance.

    They are not interchangeable: on a weaving track the frame projects the path
    onto the centerline, so the two drift apart (18-55 m on a real run). Asking for
    a patch at s=X in one coordinate while drawing it in the other silently renders
    a completely different stretch of canal, with no error anywhere.
    """
    from zanjerobot.analysis.windowing_figure import _ping_s_axis
    from zanjerobot.core.object_features import cumulative_along_track_m, load_ping_geometry
    run = _fake_run(tmp_path)
    geom = load_ping_geometry(run)
    s_frame, source = _ping_s_axis(run, geom["lat"], geom["lon"])
    assert source == "run"                       # resolved from canal_trim.json
    cum = cumulative_along_track_m(geom["lat"], geom["lon"])
    # the weave makes the travelled path strictly longer than its projection
    assert cum[-1] > s_frame[-1]
    assert abs(cum[-1] - s_frame[-1]) > 0.05


def test_s_axis_falls_back_and_says_so_without_a_trim_spec(tmp_path):
    from zanjerobot.analysis.windowing_figure import _ping_s_axis
    run = _fake_run(tmp_path)
    (run / "03_sidescan" / "canal_trim.json").unlink()
    s, source = _ping_s_axis(run, np.array([33.6, 33.601]), np.array([-112.19, -112.19]))
    assert s is None and source is None


def test_figure_reports_which_s_coordinate_it_drew(tmp_path):
    """The summary carries the axis provenance, so a caller can tell a frame-s
    figure from a fallback one without re-deriving it."""
    from zanjerobot.analysis.windowing_figure import windowing_figure
    run = _fake_run(tmp_path)
    info = windowing_figure(run, tmp_path / "f.png", s_center=5.0, side="port",
                            half_span_m=6.0, gr_range=(0.0, 6.0))
    assert info["s_source"] == "run"


def test_columns_are_resampled_uniformly_in_s():
    """imshow maps column index linearly onto the axis, so unevenly spaced pings
    must be resampled first — otherwise the imagery slides relative to the window
    rectangles, which are placed at true s. Measured 34 cm of slide on a real patch
    where ping spacing varied 6x."""
    from zanjerobot.analysis.windowing_figure import resample_columns_to_uniform_s
    # a patch where the boat slows down: dense pings first, sparse later
    seg = np.concatenate([np.linspace(0, 1, 80), np.linspace(1.05, 5.0, 20)])
    idx = resample_columns_to_uniform_s(seg)
    assert len(idx) == len(seg)
    assert idx[0] == 0 and idx[-1] == len(seg) - 1
    assert np.all(np.diff(idx) >= 0)                    # order preserved
    # The property that matters: column i must hold data from true s ~= grid[i],
    # because that is the s imshow will draw it at. Compare against the error you
    # get WITHOUT resampling, where column i holds ping i but is drawn at grid[i].
    grid = np.linspace(seg[0], seg[-1], len(seg))
    err_resampled = np.abs(seg[idx] - grid).max()
    err_raw = np.abs(seg - grid).max()
    assert err_resampled < 0.25 * err_raw


def test_resampling_is_a_noop_for_evenly_spaced_pings():
    from zanjerobot.analysis.windowing_figure import resample_columns_to_uniform_s
    seg = np.arange(50) * 0.04
    assert np.array_equal(resample_columns_to_uniform_s(seg), np.arange(50))


def test_resampling_survives_a_degenerate_patch():
    from zanjerobot.analysis.windowing_figure import resample_columns_to_uniform_s
    assert len(resample_columns_to_uniform_s(np.array([1.0]))) == 1
