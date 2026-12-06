"""Tests for zanjerobot.analysis.gps_compare (readers excluded; they need real
BIN/sl3 files). Covers geometry, time matching, offset estimation and stats."""

import numpy as np
import pandas as pd
import pytest

from zanjerobot.analysis import gps_compare as gc


def test_haversine_known_distance():
    # 0.001 deg latitude ~= 111.2 m
    d = gc.haversine_m(0.0, 0.0, 0.001, 0.0)
    assert d == pytest.approx(111.19, abs=0.5)
    # identical points -> 0
    assert gc.haversine_m(33.4, -111.9, 33.4, -111.9) == pytest.approx(0.0, abs=1e-6)


def test_to_local_meters_roundtrip():
    lat0, lon0 = 33.489, -111.961
    east, north = gc.to_local_meters(lat0 + 0.0009, lon0, lat0, lon0)
    assert north == pytest.approx(100.0, abs=1.0)
    assert abs(float(east)) < 1e-6


def test_fix_label():
    assert gc.fix_label(6) == "rtk_fixed"
    assert gc.fix_label(4) == "dgps"
    assert gc.fix_label(99) == "status_99"


def _synth_bin(t0=1000.0, n=200, status=6, lat0=33.489, lon0=-111.961, hacc=0.01):
    utc = t0 + np.arange(n) * 0.2  # 5 Hz
    lat = lat0 + np.arange(n) * 1e-6
    lon = lon0 + np.arange(n) * 1e-6
    return pd.DataFrame({
        "utc": utc, "lat": lat, "lon": lon, "status": status,
        "nsats": 20, "hdop": 0.6, "spd": 1.0, "hacc": hacc,
        "fix": gc.fix_label(status),
    })


def test_match_tracks_offsets_and_distance():
    binf = _synth_bin(status=6)
    # sl3 sampled at 2 Hz, shifted ~2 m north of the BIN track
    sub = binf.iloc[::2].copy()
    sl3 = pd.DataFrame({
        "utc": sub["utc"].values,
        "lat": sub["lat"].values + 1.8e-5,  # ~2 m north
        "lon": sub["lon"].values,
        "spd": 1.0,
    })
    m = gc.match_tracks(binf, sl3, tolerance_s=0.2)
    assert len(m) == len(sl3)
    assert m["distance_m"].median() == pytest.approx(2.0, abs=0.3)
    assert m["is_rtk"].all()


def test_match_tracks_respects_tolerance():
    binf = _synth_bin(t0=1000.0)
    sl3 = pd.DataFrame({"utc": [5000.0], "lat": [33.489], "lon": [-111.961],
                        "spd": [0.0]})  # far outside BIN time range
    m = gc.match_tracks(binf, sl3, tolerance_s=0.5)
    assert len(m) == 0


def test_estimate_time_offset_recovers_shift():
    binf = _synth_bin()
    shift = 1.5
    sub = binf.iloc[::2]
    sl3 = pd.DataFrame({
        "utc": sub["utc"].values - shift,  # sl3 clock is 1.5 s behind
        "lat": sub["lat"].values, "lon": sub["lon"].values, "spd": 1.0,
    })
    off, med = gc.estimate_time_offset(binf, sl3, search=3.0, step=0.05)
    assert off == pytest.approx(shift, abs=0.1)
    assert med == pytest.approx(0.0, abs=0.5)


def test_summarize_buckets_rtk_vs_dgps():
    # Two BIN segments: RTK with 1 m error, DGPS with 5 m error.
    rtk = _synth_bin(t0=1000.0, n=50, status=6)
    dgps = _synth_bin(t0=2000.0, n=50, status=4)
    binf = pd.concat([rtk, dgps], ignore_index=True)
    sl3 = pd.DataFrame({
        "utc": np.concatenate([rtk["utc"].values, dgps["utc"].values]),
        "lat": np.concatenate([rtk["lat"].values + 9e-6,      # ~1 m
                               dgps["lat"].values + 4.5e-5]),  # ~5 m
        "lon": np.concatenate([rtk["lon"].values, dgps["lon"].values]),
        "spd": 1.0,
    })
    m = gc.match_tracks(binf, sl3, tolerance_s=0.2)
    s = gc.summarize(m).set_index("group")
    assert s.loc["RTK(5+6)", "median_m"] == pytest.approx(1.0, abs=0.3)
    assert s.loc["DGPS(4)", "median_m"] == pytest.approx(5.0, abs=0.5)
    assert s.loc["RTK(5+6)", "median_m"] < s.loc["DGPS(4)", "median_m"]


def test_summarize_reports_here4_hacc():
    rtk = _synth_bin(t0=1000.0, n=50, status=6, hacc=0.01)
    dgps = _synth_bin(t0=2000.0, n=50, status=4, hacc=0.8)
    binf = pd.concat([rtk, dgps], ignore_index=True)
    sl3 = pd.DataFrame({
        "utc": np.concatenate([rtk["utc"].values, dgps["utc"].values]),
        "lat": np.concatenate([rtk["lat"].values, dgps["lat"].values]) + 9e-6,
        "lon": np.concatenate([rtk["lon"].values, dgps["lon"].values]),
        "spd": 1.0,
    })
    m = gc.match_tracks(binf, sl3, tolerance_s=0.2)
    s = gc.summarize(m).set_index("group")
    assert s.loc["rtk_fixed", "here4_hacc_m"] == pytest.approx(0.01, abs=1e-6)
    assert s.loc["dgps", "here4_hacc_m"] == pytest.approx(0.8, abs=1e-6)


def test_summarize_hacc_nan_when_absent():
    binf = _synth_bin(status=4).drop(columns="hacc")
    sub = binf.iloc[::2]
    sl3 = pd.DataFrame({"utc": sub["utc"].values, "lat": sub["lat"].values,
                        "lon": sub["lon"].values, "spd": 1.0})
    m = gc.match_tracks(binf, sl3, tolerance_s=0.2)
    s = gc.summarize(m).set_index("group")
    assert np.isnan(s.loc["ALL", "here4_hacc_m"])


def test_regeoreference_moves_pings_onto_here4():
    binf = _synth_bin(status=6, hacc=0.01)
    # sl3 pings at half rate, offset ~2 m north of the Here4 track
    sub = binf.iloc[::2]
    sl3 = pd.DataFrame({
        "utc": sub["utc"].values,
        "lat": sub["lat"].values + 1.8e-5,  # ~2 m north
        "lon": sub["lon"].values, "spd": 1.0,
    })
    r = gc.regeoreference(sl3, binf)
    assert len(r) == len(sl3)
    # corrected position should land on the Here4 track (shift ~2 m)
    assert r["shift_m"].median() == pytest.approx(2.0, abs=0.2)
    # here4 latitude should match the interpolated bin latitude, not the sl3 one
    assert (r["lat_here4"] < r["lat_lowrance"]).all()
    assert r["fix"].eq("rtk_fixed").all()


def test_regeoreference_drops_pings_outside_coverage():
    binf = _synth_bin(t0=1000.0, n=100, status=6)  # covers ~1000..1019.8
    sl3 = pd.DataFrame({
        "utc": [1005.0, 5000.0],  # second point is far outside Here4 coverage
        "lat": [33.489, 33.489], "lon": [-111.961, -111.961], "spd": [1.0, 1.0],
    })
    r = gc.regeoreference(sl3, binf)
    assert len(r) == 1
    assert r["utc"].iloc[0] == 1005.0


def test_apply_here4_positions_drops_uncovered():
    binf = _synth_bin(t0=1000.0, n=100, status=6)  # covers ~1000..1019.8
    # df with a datetime column (UTC epoch based, as sonarlight produces)
    df = pd.DataFrame({
        "datetime": pd.to_datetime([1005.0, 1010.0, 5000.0], unit="s"),
        "latitude": [33.489, 33.489, 33.489],   # ~2 m south of the Here4 track
        "longitude": [-111.961, -111.961, -111.961],
        "depth": [1.1, 1.2, 1.3],
    })
    out, info = gc.apply_here4_positions(df, binf)
    # First two pings are inside Here4 coverage -> moved; third is dropped (no
    # Lowrance fallback).
    assert info["n_here4"] == 2 and info["n_dropped_no_coverage"] == 1
    assert len(out) == 2
    # Covered rows got repositioned.
    assert out["latitude"].iloc[0] != df["latitude"].iloc[0]
    assert out["gps_fix"].iloc[0] == "rtk_fixed"
    assert "gps_source" not in out.columns
    # Non-position columns are preserved for the kept rows.
    assert list(out["depth"]) == [1.1, 1.2]


def test_apply_here4_positions_accepts_unix_seconds():
    binf = _synth_bin(t0=1000.0, n=50, status=4)
    df = pd.DataFrame({"datetime": [1005.0], "latitude": [33.489],
                       "longitude": [-111.961]})
    out, info = gc.apply_here4_positions(df, binf)
    assert info["n_here4"] == 1
    assert len(out) == 1


def test_apply_here4_positions_returns_coverage_mask():
    binf = _synth_bin(t0=1000.0, n=100, status=6)  # covers ~1000..1019.8
    df = pd.DataFrame({
        "datetime": pd.to_datetime([1005.0, 1010.0, 5000.0], unit="s"),
        "latitude": [33.489, 33.489, 33.489],
        "longitude": [-111.961, -111.961, -111.961],
        "depth": [1.1, 1.2, 1.3],
    })
    out, info, mask = gc.apply_here4_positions(df, binf, return_mask=True)
    # Mask is over the INPUT rows (length 3), first two covered, third not.
    assert mask.dtype == bool and mask.shape == (3,)
    assert list(mask) == [True, True, False]
    assert int(mask.sum()) == info["n_here4"] == 2
    # Default return is still a 2-tuple (no breakage).
    out2, info2 = gc.apply_here4_positions(df, binf)
    assert len(out2) == 2


def test_fix_fractions_counts_and_percentages():
    # 30 dgps + 10 3d + 60 rtk_fixed = 100 fixes.
    binf = pd.concat([
        _synth_bin(n=30, status=4),
        _synth_bin(n=10, status=3),
        _synth_bin(n=60, status=6),
    ], ignore_index=True)
    frac = gc.fix_fractions(binf)
    assert frac["dgps"] == (30, 30.0)
    assert frac["3d"] == (10, 10.0)
    assert frac["rtk_fixed"] == (60, 60.0)
    # Ordered best-fix-first for a stable legend.
    assert list(frac) == ["rtk_fixed", "dgps", "3d"]


def test_plot_bin_fix_map_writes_file(tmp_path):
    binf = pd.concat([
        _synth_bin(n=50, status=4),
        _synth_bin(n=50, status=3),
    ], ignore_index=True)
    out = gc.plot_bin_fix_map(binf, tmp_path / "fixmap.png", title="unit")
    assert out.exists()
    assert out.stat().st_size > 0


def _synth_bin_with_gap(t0=1000.0, gap_s=30.0, n_each=100, status=6):
    """Two contiguous 5 Hz blocks separated by a gap (like a split/paused log)."""
    a = _synth_bin(t0=t0, n=n_each, status=status)
    b = _synth_bin(t0=t0 + n_each * 0.2 + gap_s, n=n_each, status=status)
    return pd.concat([a, b], ignore_index=True)


def test_apply_here4_positions_drops_pings_in_large_gaps():
    """A ping falling inside a fix gap wider than max_gap_s must be DROPPED, not
    given a straight-line interpolated position. Real case: the 07-07 split log
    has a 26-min inter-part gap and a 44 s intra-part gap — linear interpolation
    across those fabricates up to ~1.5 km of positions."""
    binf = _synth_bin_with_gap(t0=1000.0, gap_s=30.0, n_each=100)
    # block A covers 1000..1019.8; gap 1019.8..1049.8; block B 1049.8..1069.6
    df = pd.DataFrame({
        "datetime": pd.to_datetime([1005.0, 1030.0, 1055.0], unit="s"),
        "latitude": [33.489] * 3, "longitude": [-111.961] * 3,
    })
    out, info, mask = gc.apply_here4_positions(df, binf, return_mask=True)
    assert list(mask) == [True, False, True]        # gap ping dropped
    assert info["n_here4"] == 2
    assert info["n_dropped_no_coverage"] == 1


def test_apply_here4_positions_gap_guard_configurable():
    binf = _synth_bin_with_gap(t0=1000.0, gap_s=30.0, n_each=100)
    df = pd.DataFrame({
        "datetime": pd.to_datetime([1030.0], unit="s"),
        "latitude": [33.489], "longitude": [-111.961],
    })
    # explicit None disables the guard -> legacy bridge-the-gap behavior
    out, info = gc.apply_here4_positions(df, binf, max_gap_s=None)
    assert info["n_here4"] == 1
    # a guard wider than the gap keeps the ping too
    out2, info2 = gc.apply_here4_positions(df, binf, max_gap_s=60.0)
    assert info2["n_here4"] == 1
