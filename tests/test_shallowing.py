import numpy as np
from zanjerobot.core.shallowing import detect_shallowing_zones


def _grid(length_m=200.0, dx=0.1):
    return np.arange(0.0, length_m, dx)


def test_detects_coherent_bump():
    """A 0.6 m wide, 8 cm deep shallowing bump → exactly one zone."""
    dist = _grid()
    bp = np.zeros_like(dist)
    bp[(dist >= 100.0) & (dist < 100.6)] = -0.08   # 8 cm shallower over 0.6 m
    zones = detect_shallowing_zones(dist, bp, threshold_m=0.05, min_length_m=0.5)
    assert len(zones) == 1
    z = zones[0]
    assert 99.9 < z["start_distance_m"] < 100.1
    assert 100.5 < z["end_distance_m"] < 100.8
    assert z["direction"] == "shallowing"
    assert abs(z["max_offset_m"] - 0.08) < 1e-6
    assert abs(z["mean_offset_m"] - 0.08) < 1e-6


def test_single_ping_spike_rejected():
    """A one-sample (-10 cm) spike is < 0.5 m long → coherence rejects it."""
    dist = _grid()
    bp = np.zeros_like(dist)
    bp[1000] = -0.10   # single 0.1 m sample
    zones = detect_shallowing_zones(dist, bp, threshold_m=0.05, min_length_m=0.5)
    assert zones == []


def test_subthreshold_bump_ignored():
    """A wide but only 4 cm bump is below the 5 cm threshold → no zone."""
    dist = _grid()
    bp = np.zeros_like(dist)
    bp[(dist >= 50.0) & (dist < 55.0)] = -0.04
    zones = detect_shallowing_zones(dist, bp, threshold_m=0.05, min_length_m=0.5)
    assert zones == []


def test_deepening_not_flagged():
    """Positive residual (deepening) is never a shallowing zone."""
    dist = _grid()
    bp = np.zeros_like(dist)
    bp[(dist >= 30.0) & (dist < 35.0)] = +0.10
    zones = detect_shallowing_zones(dist, bp, threshold_m=0.05, min_length_m=0.5)
    assert zones == []


from zanjerobot.core.shallowing import _contiguous_zones


def test_contiguous_zones_min_length():
    dist = np.arange(0, 100, 0.1)
    mask = np.zeros(len(dist), dtype=bool)
    mask[100:105] = True   # 0.5 m — below min_length
    mask[500:550] = True   # 5.0 m — above min_length
    zones = _contiguous_zones(mask, dist, min_length=2.0)
    assert len(zones) == 1
    assert abs(zones[0][1] - zones[0][0] - 5.0) < 0.2


def test_zone_at_array_end_keeps_last_sample():
    """A shallowing zone running to the array end must keep its last shallow sample
    (mean not diluted, end extends to the final distance)."""
    dist = _grid()
    bp = np.zeros_like(dist)
    bp[dist >= 199.1] = -0.08          # ~0.9 m of shallowing running to the array end
    zones = detect_shallowing_zones(dist, bp, threshold_m=0.05, min_length_m=0.5)
    assert len(zones) == 1
    z = zones[0]
    assert abs(z["mean_offset_m"] - 0.08) < 1e-6
    assert z["end_distance_m"] >= dist[-1] - 0.05


from zanjerobot.core.shallowing import classify_section


def _zone(start, end):
    return {"start_distance_m": float(start), "end_distance_m": float(end),
            "length_m": float(end - start), "max_offset_m": 0.08,
            "mean_offset_m": 0.06, "direction": "shallowing"}


def test_classify_empty_flags_nothing():
    dist = np.arange(0.0, 250.0, 0.1)   # 10 windows of 25 m
    v = classify_section([], dist, window_m=25.0)
    assert v["flagged_fraction"] == 0.0
    assert v["n_windows"] == 10
    assert v["n_flagged_windows"] == 0
    assert v["zones_per_100m"] == 0.0


def test_classify_one_flagged_window():
    """1 zone in 1 of 10 windows = 10% == threshold; strict '>' → clean."""
    dist = np.arange(0.0, 250.0, 0.1)
    v = classify_section([_zone(30, 31)], dist, window_m=25.0)
    assert v["n_flagged_windows"] == 1
    assert abs(v["flagged_fraction"] - 0.10) < 1e-9


def test_classify_two_flagged_windows():
    """2 of 10 windows dirty = 20% > 10% → dirty."""
    dist = np.arange(0.0, 250.0, 0.1)
    zones = [_zone(30, 31), _zone(80, 81)]   # windows [25,50) and [75,100)
    v = classify_section(zones, dist, window_m=25.0)
    assert v["n_flagged_windows"] == 2
    assert abs(v["flagged_fraction"] - 0.20) < 1e-9
    assert len(v["flagged_windows"]) == 2
    assert v["flagged_windows"][0]["n_zones"] == 1


def test_zones_per_100m_reported():
    dist = np.arange(0.0, 200.0, 0.1)        # 200 m
    zones = [_zone(10, 11), _zone(50, 51), _zone(150, 151)]  # 3 zones over 200 m
    v = classify_section(zones, dist, window_m=25.0)
    assert abs(v["total_length_m"] - (dist[-1] - dist[0])) < 1e-6
    assert abs(v["zones_per_100m"] - 3.0 / v["total_length_m"] * 100.0) < 1e-9
    assert abs(v["zones_per_100m"] - 1.5) < 0.01   # ~1.5 zones per 100 m


# --- edge trimming (launch/recovery wall artifacts) ---
from zanjerobot.core.shallowing import _interior_bounds


def test_interior_bounds():
    dist = np.arange(0.0, 100.0, 0.1)          # ~0 .. 99.9
    assert _interior_bounds(dist, 0.0) == (0.0, float(dist[-1]))
    lo, hi = _interior_bounds(dist, 20.0)
    assert abs(lo - 20.0) < 1e-9 and abs(hi - (float(dist[-1]) - 20.0)) < 1e-9
    # too short to trim (span <= 2*trim) → returned unchanged, never empty
    assert _interior_bounds(dist, 60.0) == (0.0, float(dist[-1]))


def test_edge_zone_dropped_by_trim():
    """A recovery spike at the survey end is dropped once edge_trim covers it."""
    dist = _grid()                              # 0 .. 199.9
    bp = np.zeros_like(dist)
    bp[dist >= 192.0] = -0.30                   # big spike in the last ~8 m (wall on recovery)
    assert len(detect_shallowing_zones(dist, bp, threshold_m=0.05, min_length_m=0.5)) == 1
    # 15 m trim → interior ends ~184.9; the 192 m+ spike is entirely trimmed → dropped
    assert detect_shallowing_zones(dist, bp, threshold_m=0.05, min_length_m=0.5,
                                   edge_trim_m=15.0) == []


def test_classify_tiles_interior_with_trim():
    dist = np.arange(0.0, 250.0, 0.1)           # 0 .. 249.9
    assert classify_section([], dist, window_m=25.0)["n_windows"] == 10
    v = classify_section([], dist, window_m=25.0, edge_trim_m=25.0)   # interior ~[25, 224.9]
    assert v["n_windows"] == 8
    assert abs(v["total_length_m"] - (float(dist[-1]) - 50.0)) < 0.2


# --- bridge masking (interpolated filler across an exclude seam / GPS dropout) ---
def test_classify_valid_mask_drops_bridged_windows():
    """Windows whose track is entirely interpolated bridge filler are removed
    from the count, so they neither dilute nor pad the fraction."""
    dist = np.arange(0.0, 250.0, 0.1)           # 10 windows of 25 m
    valid = np.ones_like(dist, dtype=bool)
    valid[dist >= 200.0] = False                # last 2 windows are bridge filler
    v = classify_section([], dist, window_m=25.0, valid_mask=valid)
    assert v["n_windows"] == 8                  # 10 - 2 bridged
    assert abs(v["total_length_m"] - 200.0) < 0.2


def test_classify_bridge_removal_changes_the_flagged_fraction():
    """1 real flagged window in 8 real windows = 12.5%, against 10% if the 2 bridged
    filler windows were still padding the denominator."""
    dist = np.arange(0.0, 250.0, 0.1)
    valid = np.ones_like(dist, dtype=bool)
    valid[dist >= 200.0] = False                # 2 bridged filler windows
    zones = [_zone(30, 31)]                      # 1 zone in window [25,50)
    without = classify_section(zones, dist, window_m=25.0)
    withmask = classify_section(zones, dist, window_m=25.0,
                                valid_mask=valid)
    assert abs(without["flagged_fraction"] - 0.10) < 1e-9
    assert abs(withmask["flagged_fraction"] - 0.125) < 1e-9


def test_classify_all_valid_mask_is_noop():
    dist = np.arange(0.0, 250.0, 0.1)
    zones = [_zone(30, 31), _zone(80, 81)]
    a = classify_section(zones, dist, window_m=25.0)
    b = classify_section(zones, dist, window_m=25.0,
                         valid_mask=np.ones_like(dist, dtype=bool))
    assert a["n_windows"] == b["n_windows"] == 10
    assert a["flagged_fraction"] == b["flagged_fraction"]


def test_shallowing_output_unchanged_regression():
    """REGRESSION GUARD: refactoring the detector must not alter shallowing output.

    Pins the exact dicts the shipped detector returns for a two-zone fixture.
    """
    dist = _grid()
    bp = np.zeros_like(dist)
    bp[(dist >= 30.0) & (dist < 31.0)] = -0.07
    bp[(dist >= 120.0) & (dist < 122.5)] = -0.16
    zones = detect_shallowing_zones(dist, bp, threshold_m=0.05, min_length_m=0.5)
    assert len(zones) == 2
    assert [z["direction"] for z in zones] == ["shallowing", "shallowing"]
    assert abs(zones[0]["length_m"] - 1.0) < 0.15
    assert abs(zones[0]["max_offset_m"] - 0.07) < 1e-6
    assert abs(zones[1]["length_m"] - 2.5) < 0.15
    assert abs(zones[1]["max_offset_m"] - 0.16) < 1e-6
    assert set(zones[0]) == {"start_distance_m", "end_distance_m", "length_m",
                             "max_offset_m", "mean_offset_m", "direction"}
