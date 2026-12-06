"""The reference bed is the DEEPEST reading in a sliding window, not the residual's zero.

The zero line of the bandpass residual is the 50 m low-pass floor, a running mean, so a
deposit lifts it and is then under-called by the amount it lifted (TODO.md, "the 50 m
bandpass cutoff was never tuned": about 4.6 cm on mesa_reach1_1107, 409-425 m). A deposit
can only make the bed SHALLOWER, and the despiker has already removed false-deep
readings, so whatever deep reading survives near a point is the better estimate of the
clean bed there. ``shallowing_detector.bed_window_m`` sets the window; 0 restores the
zero line exactly.
"""
import matplotlib
matplotlib.use("Agg")
import numpy as np
import pandas as pd
import pytest

from zanjerobot.config import PipelineConfig
from zanjerobot.core.shallowing import detect_shallowing_zones
from zanjerobot.core.signal import bandpass_depth, bed_envelope
from zanjerobot.stages.downscan import run_downscan


def test_bed_is_the_deepest_value_within_the_centred_window():
    v = np.zeros(21)
    v[10] = 0.3
    bed = bed_envelope(v, dx=0.1, window_m=0.5)          # 5 samples: +/-2 around each point
    assert np.all(bed[8:13] == 0.3)
    assert np.all(bed[:8] == 0.0) and np.all(bed[13:] == 0.0)


def test_bed_moves_along_the_run():
    """Each point gets its own window, so the bed follows the local deepest reading."""
    v = np.concatenate([np.full(50, 0.1), np.full(50, -0.2)])
    bed = bed_envelope(v, dx=0.1, window_m=1.1)          # 11 samples
    assert bed[0] == pytest.approx(0.1) and bed[-1] == pytest.approx(-0.2)
    assert bed[44] == pytest.approx(0.1) and bed[56] == pytest.approx(-0.2)


def test_bed_ignores_samples_with_no_reading():
    """Fill and bridged filler are NaN in the detection residual and must never set the bed."""
    v = np.zeros(30)
    v[10:20] = np.nan
    bed = bed_envelope(v, dx=0.1, window_m=0.5)
    assert np.all(bed[:10] == 0.0) and np.all(bed[20:] == 0.0)
    assert np.all(bed[12:18] != bed[12:18]), "a window holding no reading has no bed (NaN)"
    assert np.all(np.isfinite(bed[10:12])) and np.all(np.isfinite(bed[18:20]))


def test_percentile_bed_is_not_set_by_one_narrow_blip():
    """A 1 m deep blip holds a strict-max bed for a whole window; the 95th percentile of
    a 20 m window (5% = 1 m) does not follow it."""
    v = np.zeros(401)
    v[195:205] = 0.05                                    # 1 m, 5 cm deeper
    strict = bed_envelope(v, dx=0.1, window_m=20.0)
    p95 = bed_envelope(v, dx=0.1, window_m=20.0, percentile=95.0)
    assert strict[200] == pytest.approx(0.05) and strict[110] == pytest.approx(0.05)
    assert p95[110] == pytest.approx(0.0, abs=1e-12)
    assert p95[200] < 0.05


def test_percentile_ignores_samples_with_no_reading_and_matches_max_at_100():
    rng = np.random.default_rng(0)
    v = rng.normal(0, 0.01, 300)
    v[100:150] = np.nan
    assert np.array_equal(bed_envelope(v, 0.1, 2.0, percentile=100.0),
                          bed_envelope(v, 0.1, 2.0), equal_nan=True)
    p = bed_envelope(v, 0.1, 2.0, percentile=90.0)
    assert np.all(np.isnan(p[111:139])) and np.all(np.isfinite(p[:100]))
    i = 50                                               # interior point, full window
    assert p[i] == pytest.approx(np.percentile(v[i - 10:i + 11], 90.0))


def test_window_zero_is_the_old_zero_line():
    v = np.array([0.1, -0.2, np.nan, 0.05])
    assert np.array_equal(bed_envelope(v, dx=0.1, window_m=0.0), np.zeros(4))


def test_a_deposit_that_lifts_the_floor_is_measured_at_full_height():
    """10 m of 10 cm deposit on a flat 1.0 m bed. Against the zero line the bandpass
    reports about 7.4 cm (the floor rises under it); against the deepest nearby reading
    it reports the full 10 cm."""
    dist = np.arange(0, 300, 0.1)
    depth = np.full(dist.size, 1.0)
    depth[(dist >= 145) & (dist < 155)] -= 0.10
    bp = bandpass_depth(dist, depth, cutoff_short=0.3, cutoff_long=50.0)
    on = (dist >= 147) & (dist < 153)

    old = -bp[on].min()
    new = -(bp - bed_envelope(bp, dx=0.1, window_m=20.0))[on].min()
    assert old < 0.085, old
    assert new == pytest.approx(0.10, abs=0.01), new


def _deposit_csv(tmp_path):
    """Flat 0.80 m bed (1 cm noise), with a 10 m, 10 cm deposit at 150-160 m."""
    rng = np.random.default_rng(3)
    n = 3000
    dist = np.linspace(0.0, 300.0, n)
    lon = -111.80 + dist / (111_320.0 * np.cos(np.radians(33.50)))
    depth = 0.80 + rng.normal(0, 0.003, n)
    depth[(dist >= 150) & (dist < 160)] -= 0.10
    df = pd.DataFrame({
        "latitude": np.full(n, 33.50), "longitude": lon, "water_depth": depth,
        "gps_altitude": np.zeros(n), "gps_speed": np.full(n, 1.0),
    })
    p = tmp_path / "ds.csv"
    df.to_csv(p, index=False)
    return p


def _config(bed_window_m):
    cfg = PipelineConfig()
    cfg.shallowing_detector.bed_window_m = bed_window_m
    return cfg


def test_run_downscan_measures_zones_from_the_bed(tmp_path):
    res = run_downscan(_deposit_csv(tmp_path), tmp_path / "out", _config(20.0), mode="single")
    z = max(res["obstruction_zones"], key=lambda z: z["length_m"])
    assert z["max_offset_m"] > 0.09, z
    bp = pd.read_csv(tmp_path / "out" / "02_downscan" / "depth_bandpass.csv")
    assert {"depth_residual_m", "bed_m", "depth_above_bed_m"} <= set(bp.columns)
    assert (bp["depth_above_bed_m"].dropna() <= 1e-12).all(), "nothing is deeper than the bed"


def test_bed_window_zero_reproduces_the_zero_line_detector(tmp_path):
    res = run_downscan(_deposit_csv(tmp_path), tmp_path / "out", _config(0.0), mode="single")
    sd = PipelineConfig().shallowing_detector
    expect = detect_shallowing_zones(
        res["distance"], res["depth_bandpass"], threshold_m=sd.threshold_m,
        min_length_m=sd.min_coherence_length_m, edge_trim_m=sd.edge_trim_m)
    got = [{k: z[k] for k in e} for z, e in zip(res["obstruction_zones"], expect)]
    assert len(res["obstruction_zones"]) == len(expect) and got == expect


def test_deepening_layer_is_retired(tmp_path):
    res = run_downscan(_deposit_csv(tmp_path), tmp_path / "out", _config(20.0), mode="single")
    assert "deepening_zones" not in res and "deepening" not in (res["section_summary"] or {})
    assert not (tmp_path / "out" / "02_downscan" / "deepening_zones.geojson").exists()
    assert not hasattr(PipelineConfig().shallowing_detector, "deepening_enabled")
