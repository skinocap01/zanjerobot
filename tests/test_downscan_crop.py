import matplotlib
matplotlib.use("Agg")
import numpy as np
import pandas as pd

from zanjerobot.stages.downscan import run_downscan
from zanjerobot.config import PipelineConfig


def _synthetic_csv(tmp_path, n=2500):
    lon = -111.98 + np.arange(n) * (0.1 / 92000.0)   # ~0.1 m/step east
    df = pd.DataFrame({
        "latitude":     np.full(n, 33.50),
        "longitude":    lon,
        "water_depth":  0.5 * np.ones(n),
        "gps_altitude": np.zeros(n),
        "gps_speed":    np.full(n, 1.0),
    })
    p = tmp_path / "ds.csv"
    df.to_csv(p, index=False)
    return p


def test_run_downscan_crop_distance(tmp_path):
    csv = _synthetic_csv(tmp_path)
    cfg = PipelineConfig()
    full = run_downscan(csv, tmp_path / "full", cfg, mode="single")
    crop = run_downscan(csv, tmp_path / "crop", cfg, mode="single", crop_distance=(50.0, 150.0))
    assert full["distance"][-1] > 200            # ~250 m survey
    assert 49 < crop["distance"][0] < 51         # kept ORIGINAL distances (not re-zeroed)
    assert 149 < crop["distance"][-1] < 151      # cropped to the [50, 150] m window


def test_run_downscan_exclude_distance(tmp_path):
    """Excluding a middle band drops those pings; a feature inside the band disappears."""
    n = 2500
    lon = -111.98 + np.arange(n) * (0.1 / 92000.0)
    depth = 0.5 * np.ones(n)
    depth[1000:1200] = 0.9                        # a bump at ~100-120 m
    df = pd.DataFrame({
        "latitude":     np.full(n, 33.50),
        "longitude":    lon,
        "water_depth":  depth,
        "gps_altitude": np.zeros(n),
        "gps_speed":    np.full(n, 1.0),
    })
    csv = tmp_path / "ds.csv"
    df.to_csv(csv, index=False)
    cfg = PipelineConfig()
    full = run_downscan(csv, tmp_path / "full2", cfg, mode="single")
    excl = run_downscan(csv, tmp_path / "excl", cfg, mode="single", exclude_distance=(95.0, 125.0))
    assert full["depth_clean"].max() > 0.85       # the bump is present when nothing is excluded
    assert excl["depth_clean"].max() < 0.7        # the bump (inside the excluded band) is gone


def _bumpy_csv(tmp_path, bumps, n=2500):
    """Flat 0.5 m bed with 0.9 m bumps at the given [start:stop] index ranges."""
    lon = -111.98 + np.arange(n) * (0.1 / 92000.0)   # ~0.1 m/step east
    depth = 0.5 * np.ones(n)
    for s, e in bumps:
        depth[s:e] = 0.9
    df = pd.DataFrame({
        "latitude":     np.full(n, 33.50),
        "longitude":    lon,
        "water_depth":  depth,
        "gps_altitude": np.zeros(n),
        "gps_speed":    np.full(n, 1.0),
    })
    p = tmp_path / "ds.csv"
    df.to_csv(p, index=False)
    return p


def test_exclude_multiple_bands(tmp_path):
    """A list of disjoint exclude bands drops every listed band."""
    csv = _bumpy_csv(tmp_path, bumps=[(1000, 1200), (1800, 2000)])  # ~100-120 m, ~180-200 m
    cfg = PipelineConfig()
    full = run_downscan(csv, tmp_path / "full", cfg, mode="single")
    excl = run_downscan(csv, tmp_path / "excl", cfg, mode="single",
                        exclude_distance=[(95.0, 125.0), (175.0, 205.0)])
    assert full["depth_clean"].max() > 0.85   # both bumps present with no exclusion
    assert excl["depth_clean"].max() < 0.7     # both bumps removed


def test_exclude_end_keyword(tmp_path):
    """'end' as the upper bound drops the tail of the survey."""
    csv = _bumpy_csv(tmp_path, bumps=[(2200, 2400)])   # bump at ~220-240 m
    cfg = PipelineConfig()
    full = run_downscan(csv, tmp_path / "full", cfg, mode="single")
    excl = run_downscan(csv, tmp_path / "excl", cfg, mode="single",
                        exclude_distance=[(210.0, "end")])
    assert full["depth_clean"].max() > 0.85
    assert excl["depth_clean"].max() < 0.7     # tail (with the bump) gone
    assert excl["distance"][-1] < 215          # axis ends near the trim point


def test_exclude_union_keeps_too_few_is_ignored(tmp_path):
    """If the union of exclude bands would keep <2 pings, the exclude is ignored."""
    csv = _bumpy_csv(tmp_path, bumps=[(1000, 1200)])
    cfg = PipelineConfig()
    full = run_downscan(csv, tmp_path / "full", cfg, mode="single")
    excl = run_downscan(csv, tmp_path / "excl", cfg, mode="single",
                        exclude_distance=[(0.0, "end")])   # would drop everything
    assert excl["distance"][-1] == full["distance"][-1]    # unchanged
    assert excl["depth_clean"].max() > 0.85                # bump still present


def test_crop_end_keyword(tmp_path):
    """'end' as the crop upper bound keeps from lo to the survey end."""
    csv = _synthetic_csv(tmp_path)
    cfg = PipelineConfig()
    crop = run_downscan(csv, tmp_path / "crop", cfg, mode="single",
                        crop_distance=(100.0, "end"))
    assert 99 < crop["distance"][0] < 101       # kept ORIGINAL distances from 100 m
    assert crop["distance"][-1] > 200           # ...through to the ~250 m end


# ---------------------------------------------------------------------------
# Excluded stretches reported as TIME ranges, for the sidescan-side flag
# ---------------------------------------------------------------------------

def _timed_csv(tmp_path, n=2500):
    """Synthetic downscan CSV with timestamps (1 Hz) and ~0.1 m/ping spacing."""
    lon = -111.98 + np.arange(n) * (0.1 / 92000.0)
    df = pd.DataFrame({
        "datetime":     pd.date_range("2026-07-07T20:00:00Z", periods=n, freq="s"),
        "latitude":     np.full(n, 33.50),
        "longitude":    lon,
        "water_depth":  0.5 * np.ones(n),
        "gps_altitude": np.zeros(n),
        "gps_speed":    np.full(n, 1.0),
    })
    p = tmp_path / "ds_timed.csv"
    df.to_csv(p, index=False)
    return p, df


def test_excluded_band_is_reported_as_the_time_interval_it_dropped(tmp_path):
    """Metre numbers do not survive the trip to the sidescan (its axis is 2D, the
    downscan axis is a 3D path length) — the timestamps do."""
    csv, src = _timed_csv(tmp_path)
    res = run_downscan(csv, tmp_path / "o", PipelineConfig(), mode="single",
                       exclude_distance=(100.0, 150.0))
    ranges = res["excluded_time_ranges"]
    assert len(ranges) == 1
    start, end = pd.Timestamp(ranges[0][0]), pd.Timestamp(ranges[0][1])
    # ~0.1 m/ping at 1 Hz -> 100-150 m is ~pings 1000-1500, i.e. ~1000-1500 s in
    assert pd.Timestamp(src["datetime"][900]) < start < pd.Timestamp(src["datetime"][1100])
    assert pd.Timestamp(src["datetime"][1400]) < end < pd.Timestamp(src["datetime"][1600])


def test_two_bands_report_two_intervals(tmp_path):
    csv, _ = _timed_csv(tmp_path)
    res = run_downscan(csv, tmp_path / "o", PipelineConfig(), mode="single",
                       exclude_distance=[(50.0, 80.0), (150.0, "end")])
    assert len(res["excluded_time_ranges"]) == 2


def test_no_exclusion_reports_no_intervals(tmp_path):
    csv, _ = _timed_csv(tmp_path)
    res = run_downscan(csv, tmp_path / "o", PipelineConfig(), mode="single")
    assert res["excluded_time_ranges"] == []


def test_a_crop_also_reports_what_it_removed(tmp_path):
    """KEEP_ONLY drops everything outside the window — same flag, same mechanism."""
    csv, _ = _timed_csv(tmp_path)
    res = run_downscan(csv, tmp_path / "o", PipelineConfig(), mode="single",
                       crop_distance=(50.0, 150.0))
    assert len(res["excluded_time_ranges"]) == 2      # head and tail


def test_a_csv_without_timestamps_reports_nothing_and_warns(tmp_path, caplog):
    import logging
    csv = _synthetic_csv(tmp_path)                    # no datetime column
    with caplog.at_level(logging.WARNING):
        res = run_downscan(csv, tmp_path / "o", PipelineConfig(), mode="single",
                           exclude_distance=(100.0, 150.0))
    assert res["excluded_time_ranges"] == []
    assert "no datetime" in caplog.text.lower()
