"""The first and last ``edge_trim_m`` of each recording are cut from BOTH channels.

Since 2026-11-04 the end trim is one shared preprocessing step: ingest computes one time
window per recording (``zanjerobot.core.end_trim.end_trim_window``) on the moving down-scan
DGPS track, and the down-scan and side-scan channels both keep only the data recorded
inside it. The down-scan stage adds back the metres cut from the start, so its distance
axis (and every operator crop written on it) is unchanged.
"""
import json

import matplotlib
matplotlib.use("Agg")
import numpy as np
import pandas as pd

from zanjerobot.config import PipelineConfig
from zanjerobot.core.end_trim import end_trim_window, in_window, shared_keep_mask
from zanjerobot.stages.downscan import run_downscan


def _df(depth=None, n=2500, speed=1.0):
    """~0.1 m per data point eastward track at 1 Hz, flat 0.5 m bed unless ``depth``."""
    lon = -111.98 + np.arange(n) * (0.1 / 92000.0)
    return pd.DataFrame({
        "datetime":     pd.date_range("2026-07-07T20:00:00Z", periods=n, freq="s"),
        "latitude":     np.full(n, 33.50),
        "longitude":    lon,
        "water_depth":  0.5 * np.ones(n) if depth is None else depth,
        "gps_altitude": np.zeros(n),
        "gps_speed":    np.full(n, speed) if np.isscalar(speed) else speed,
    })


def _ingested(tmp_path, df, trim_m=15.0, min_speed=0.25):
    """What ingest writes: the trimmed CSV plus metadata.json carrying the window."""
    d = tmp_path / "01_ingest"
    d.mkdir(parents=True, exist_ok=True)
    win = end_trim_window(df, trim_m, min_speed)
    spec = {"end_trim": win, "min_speed_mps": min_speed}
    df.loc[shared_keep_mask(df, spec)].to_csv(d / "downscan.csv", index=False)
    (d / "metadata.json").write_text(json.dumps({"end_trim": win, "shared_preprocessing": spec}))
    return d / "downscan.csv", win


def _config(edge_trim_m=15.0):
    cfg = PipelineConfig()
    cfg.shallowing_detector.edge_trim_m = edge_trim_m
    cfg.shallowing_detector.min_speed_mps = 0.25
    return cfg


def test_window_cuts_15_m_from_each_end():
    df = _df()
    win = end_trim_window(df, 15.0, 0.25)
    keep = in_window(df["datetime"], win)
    assert 149 <= int(np.argmax(keep)) <= 152                 # 15 m at 0.1 m per point
    assert 149 <= int(np.argmax(keep[::-1])) <= 152
    assert 14.9 < win["start_offset_m"] < 15.2


def test_window_is_measured_on_moving_data_only():
    speed = np.full(2600, 1.0)
    speed[:100] = 0.0                                         # parked at launch, GPS still
    lon = np.r_[np.full(100, -111.98), -111.98 + np.arange(2500) * (0.1 / 92000.0)]
    df = _df(n=2600, speed=speed)
    df["longitude"] = lon
    keep = in_window(df["datetime"], end_trim_window(df, 15.0, 0.25))
    assert 249 <= int(np.argmax(keep)) <= 252                 # 100 parked + 15 m moving


def test_the_same_window_cuts_any_channel_by_time():
    df = _df()
    win = end_trim_window(df, 15.0, 0.25)
    # a side-scan channel logged at a different rate over the same period
    ss_t = pd.date_range("2026-07-07T20:00:00Z", periods=10000, freq="250ms")
    keep = in_window(ss_t, win)
    assert keep.sum() > 0
    assert ss_t[keep][0] >= pd.Timestamp(win["t_lo"], tz="UTC")
    assert ss_t[keep][-1] <= pd.Timestamp(win["t_hi"], tz="UTC")


def test_downscan_axis_is_unchanged_by_the_cut(tmp_path):
    csv, win = _ingested(tmp_path, _df())
    res = run_downscan(csv, tmp_path, _config(), mode="single")
    d = res["distance"]
    assert 14.9 < d[0] < 15.2, d[0]                           # original distances, not re-zeroed
    cleaned = pd.read_csv(tmp_path / "02_downscan" / "depth_cleaned.csv")
    assert cleaned.distance_m.iloc[0] == d[0]


def test_a_wall_return_inside_the_end_never_reaches_detection(tmp_path):
    depth = 0.5 * np.ones(2500)
    depth[:80] = 0.30                                         # 8 m of wall return at launch
    csv, _ = _ingested(tmp_path, _df(depth))
    res = run_downscan(csv, tmp_path, _config(), mode="single")
    assert res["depth_clean"].min() > 0.45
    assert res["obstruction_zones"] == []


def test_the_trim_is_not_reported_as_an_excluded_band(tmp_path):
    csv, _ = _ingested(tmp_path, _df())
    res = run_downscan(csv, tmp_path, _config(), mode="single")
    assert res["excluded_time_ranges"] == []


def test_a_recording_too_short_to_trim_is_kept_whole():
    assert end_trim_window(_df(n=250), 15.0, 0.25) is None    # 25 m <= 2 x 15 m


def test_trim_off_gives_no_window():
    assert end_trim_window(_df(), 0.0, 0.25) is None
    assert in_window(_df()["datetime"], None).all()


def test_stationary_data_are_removed_from_any_channel():
    speed = np.full(2500, 1.0)
    speed[1000:1200] = 0.1                                    # a mid-run hold
    df = _df(speed=speed)
    spec = {"end_trim": end_trim_window(df, 15.0, 0.25), "min_speed_mps": 0.25}
    keep = shared_keep_mask(df, spec)
    assert not keep[1000:1200].any()                          # the hold is gone
    assert keep[500:1000].all() and keep[1200:2000].all()     # moving data inside the window kept
    assert not keep[:100].any() and not keep[-100:].any()     # the ends are gone


def test_speed_rule_is_skipped_when_it_would_empty_a_channel():
    df = _df(n=2500, speed=0.0)
    spec = {"end_trim": None, "min_speed_mps": 0.25}
    assert shared_keep_mask(df, spec).all()


def test_no_spec_keeps_everything():
    assert shared_keep_mask(_df(), None).all()
