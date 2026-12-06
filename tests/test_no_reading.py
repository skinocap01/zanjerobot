"""A despiked dropout is FILL, not a reading, and must never be reported as sediment.

clean_depth replaces each run of bad samples (lost lock, a false-deep plateau) with a
straight line from the good sample before it to the good sample after it. Measured
2026-09-23 on mesa_reach1_1107: a 122-ping dropout at 396-409 m began on a shallow
reading, the line carried that reading forward as a plateau, and the detector flagged it.
Two zones (4.6 m) sat on filled spans, and 9.14% of length was reported where the
measured figure is 8.49%.

The fix treats filled spans like the bridged GPS seams: no zone may sit on them, and they
count toward neither the window tiling nor the measured length.
"""
import matplotlib
matplotlib.use("Agg")
import numpy as np
import pandas as pd

from zanjerobot.core.signal import clean_depth, filled_span_mask, mask_runs
from zanjerobot.config import PipelineConfig
from zanjerobot.stages.downscan import run_downscan
from zanjerobot.stages.integration import _build_summary


def test_filled_span_is_strictly_between_the_flanking_good_samples():
    distance = np.arange(10.0)                   # samples at 0..9 m
    bad = np.zeros(10, bool); bad[4:6] = True    # samples at 4 and 5 m replaced
    grid = np.arange(0.0, 9.0, 0.1)
    m = filled_span_mask(distance, bad, grid)
    assert m[(grid > 3.0 + 1e-9) & (grid < 6.0 - 1e-9)].all()
    assert not m[grid <= 3.0 + 1e-9].any() and not m[grid >= 6.0 - 1e-9].any()


def test_no_bad_samples_flags_nothing_and_a_leading_run_flags_the_start():
    distance = np.arange(10.0)
    grid = np.arange(0.0, 9.0, 0.1)
    assert not filled_span_mask(distance, np.zeros(10, bool), grid).any()
    bad = np.zeros(10, bool); bad[:3] = True     # survey starts in a dropout
    m = filled_span_mask(distance, bad, grid)
    assert m[grid < 3.0 - 1e-9].all() and not m[grid > 3.0 + 1e-9].any()


def test_clean_depth_mask_marks_exactly_what_was_replaced():
    rng = np.random.default_rng(0)
    d = 0.9 + rng.normal(0, 0.01, 1200)
    d[500:540] += 1.1                            # lost-lock plateau
    d[800] = 0.0                                 # dropout below min_depth
    out, bad = clean_depth(d, return_mask=True)
    assert np.array_equal(out, clean_depth(d)), "return_mask must not change the result"
    assert bad[500:540].all() and bad[800]
    assert np.array_equal(out != d, bad)


def test_mask_runs():
    m = np.array([0, 1, 1, 0, 0, 1, 0, 1, 1, 1], bool)
    assert mask_runs(m) == [(1, 2), (5, 5), (7, 9)]
    assert mask_runs(np.zeros(4, bool)) == []


def _dropout_csv(tmp_path):
    """0.80 m bed with a real 12 cm deposit at 100-104 m that runs straight into a 10 m
    lost-lock dropout (20 m readings) at 104-114 m. The fill starts on the deposit's
    shallow reading, so without the fix it is carried forward as a plateau."""
    n = 2500
    lon = -111.98 + np.arange(n) * (0.1 / 92000.0)   # ~0.1 m/step east
    dist = np.arange(n) * 0.1
    depth = 0.80 + 0.002 * np.sin(dist)             # quiet bed
    depth[(dist >= 100) & (dist < 104)] = 0.68      # the real deposit
    depth[(dist >= 104) & (dist < 114)] = 20.0      # the dropout
    df = pd.DataFrame({
        "latitude": np.full(n, 33.50), "longitude": lon, "water_depth": depth,
        "gps_altitude": np.zeros(n), "gps_speed": np.full(n, 1.0),
    })
    p = tmp_path / "ds.csv"
    df.to_csv(p, index=False)
    return p


def test_no_zone_sits_on_a_dropout_and_the_real_deposit_is_kept(tmp_path):
    res = run_downscan(_dropout_csv(tmp_path), tmp_path / "out", PipelineConfig(), mode="single")
    d, nr = res["distance"], res["no_reading_mask"]
    runs = mask_runs(nr)
    assert len(runs) == 1
    lo, hi = d[runs[0][0]], d[runs[0][1]]
    assert 9.5 < hi - lo < 10.8, (lo, hi)        # the 10 m dropout, give or take a sample
    for z in res["obstruction_zones"]:
        assert z["end_distance_m"] <= lo + 0.11 or z["start_distance_m"] >= hi - 0.11, \
            f"zone {z['start_distance_m']:.1f}-{z['end_distance_m']:.1f} m sits on fill"
    assert any(z["start_distance_m"] < lo - 3 and z["end_distance_m"] > lo - 1
               for z in res["obstruction_zones"]), "the real deposit (4 m before the dropout) must still be found"
    cleaned = pd.read_csv(tmp_path / "out" / "02_downscan" / "depth_cleaned.csv")
    assert "no_reading" in cleaned.columns and cleaned["no_reading"].sum() == nr.sum()


def test_the_fill_WOULD_have_been_flagged_without_the_mask(tmp_path):
    """Guards the test above against passing vacuously: the unmasked residual clears the
    threshold inside the filled span."""
    res = run_downscan(_dropout_csv(tmp_path), tmp_path / "out", PipelineConfig(), mode="single")
    nr = res["no_reading_mask"]
    assert (res["depth_bandpass"][nr] < -0.05).sum() * 0.1 >= 0.5


def test_share_affected_is_taken_over_the_measured_length():
    dist = np.arange(0.0, 100.0, 0.1)
    nr = np.zeros(dist.size, bool); nr[(dist >= 40) & (dist < 50)] = True     # 10 m unmeasured
    zones = [{"length_m": 9.0}]
    s = _build_summary({"distance": dist, "obstruction_zones": zones,
                        "section_summary": None, "no_reading_mask": nr}, None, PipelineConfig())
    assert abs(s["no_reading_length_m"] - 10.0) < 0.2
    assert abs(s["measured_length_m"] - (dist[-1] - 10.0)) < 0.2
    assert abs(s["obstructed_fraction"] - 9.0 / s["measured_length_m"]) < 1e-12

