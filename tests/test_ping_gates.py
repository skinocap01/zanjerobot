"""Ping-exclusion gates for the sidescan mosaic (2026-08-16).

Two failure modes measured on the dirty 07-07 survey, Here4 frame:
  - station-keeping dwell: boat holds position and paints a 360 deg disc from one
    spot. 29.4% of pings, but only 0.93% of in-band ground (32:1 re-looks).
  - pivot: boat rotates fast enough that consecutive swaths cross.

Both are dropped from the mosaic rather than corrected. The gates suppress
RENDERING only -- track smoothing still runs over the full contiguous ping series,
so removing pings never perturbs the smoothed heading of the pings that remain.
"""
import numpy as np
import pytest

from zanjerobot.core.georef import ping_keep_mask, georectify_sidescan
from zanjerobot.core.mesh_fill import supersample_and_bin


# --------------------------------------------------------------- mask itself
def test_both_gates_disabled_keeps_everything():
    n = 50
    keep = ping_keep_mask(np.zeros(n), np.zeros(n), np.arange(n, dtype=float),
                          min_speed_mps=0.0, max_turn_degs=0.0)
    assert keep.all(), "0/0 must disable both gates, not drop every ping"


def test_speed_gate_drops_slow_pings():
    spd = np.array([1.0, 0.5, 0.1, 0.0, 0.8])
    keep = ping_keep_mask(spd, np.zeros(5), np.arange(5, dtype=float),
                          min_speed_mps=0.25, max_turn_degs=0.0)
    assert keep.tolist() == [True, True, False, False, True]


def test_turn_gate_drops_fast_rotation():
    # 10 Hz pings; heading holds, then swings 20 deg per ping = 200 deg/s
    t = np.arange(20) * 0.1
    h = np.concatenate([np.zeros(10), np.arange(10) * 20.0])
    keep = ping_keep_mask(np.ones(20), h, t, min_speed_mps=0.0, max_turn_degs=45.0)
    assert keep[:8].all(), "steady heading must survive the turn gate"
    assert not keep[12:18].any(), "200 deg/s must be dropped"


def test_turn_gate_is_wraparound_safe():
    """359 -> 1 deg is a 2 deg step, not 358. Without unwrap this false-positives."""
    t = np.arange(30) * 0.1
    h = (np.arange(30) * 2.0 + 350.0) % 360.0        # steady 20 deg/s through north
    keep = ping_keep_mask(np.ones(30), h, t, min_speed_mps=0.0, max_turn_degs=45.0)
    assert keep.all(), "wrap through 0/360 must not read as a huge turn rate"


def test_gates_combine_as_intersection():
    spd = np.array([1.0, 0.1, 1.0, 1.0])
    t = np.arange(4) * 0.1
    h = np.array([0.0, 0.0, 0.0, 90.0])              # last ping spins hard
    keep = ping_keep_mask(spd, h, t, min_speed_mps=0.25, max_turn_degs=45.0)
    assert keep[0]
    assert not keep[1], "slow ping dropped by the speed gate"
    assert not keep[3], "fast-turning ping dropped by the turn gate"


def test_mask_handles_degenerate_lengths():
    for n in (0, 1):
        keep = ping_keep_mask(np.ones(n), np.zeros(n), np.arange(n, dtype=float),
                              min_speed_mps=0.25, max_turn_degs=45.0)
        assert len(keep) == n


# ------------------------------------------------------- applied to the mosaic
def _synthetic(n_pings=12, n_samples=8):
    # ~0.77 m between pings: must stay under supersample_and_bin's gap_max_m,
    # or every segment is skipped and the tile dict comes back empty.
    ss = np.ones((n_pings, n_samples), float) * 100.0
    lat = np.full(n_pings, 33.5)
    lon = np.linspace(-111.82, -111.81992, n_pings)
    hdg = np.full(n_pings, 90.0)
    mr = np.full(n_pings, 10.0)
    return ss, lat, lon, hdg, mr


def test_georectify_keep_excludes_pings():
    ss, lat, lon, hdg, mr = _synthetic()
    keep = np.ones(len(lat), bool)
    keep[4:8] = False
    full, _ = georectify_sidescan(ss, lat, lon, hdg, mr, pixel_size_m=0.5,
                                  max_ground_range=10.0)
    gated, _ = georectify_sidescan(ss, lat, lon, hdg, mr, pixel_size_m=0.5,
                                   max_ground_range=10.0, keep=keep)
    assert (gated > 0).sum() < (full > 0).sum(), "excluded pings must not render"


def test_georectify_keep_none_matches_all_true():
    ss, lat, lon, hdg, mr = _synthetic()
    a, _ = georectify_sidescan(ss, lat, lon, hdg, mr, pixel_size_m=0.5,
                               max_ground_range=10.0)
    b, _ = georectify_sidescan(ss, lat, lon, hdg, mr, pixel_size_m=0.5,
                               max_ground_range=10.0,
                               keep=np.ones(len(lat), bool))
    assert np.array_equal(a, b), "keep=None and keep=all-True must agree"


def test_supersample_skips_pairs_touching_an_excluded_ping():
    """A pair is rendered only if BOTH endpoints survive -- interpolating into a
    dropped ping would fade the swath toward zero instead of ending it."""
    ss, lat, lon, hdg, _mr = _synthetic()
    common = dict(max_ground_range=10.0, max_zoom=20, along_target_m=0.5,
                  gap_max_m=5.0)
    full, _ = supersample_and_bin(lat, lon, hdg, ss, **common)
    keep = np.ones(len(lat), bool); keep[5] = False
    gated, _ = supersample_and_bin(lat, lon, hdg, ss, keep=keep, **common)
    tot = lambda d: sum(int((c > 0).sum()) for _k, (_s, c) in d.items())
    assert tot(gated) < tot(full), "dropping ping 5 must remove its two segments"


def test_supersample_keep_all_true_matches_ungated():
    ss, lat, lon, hdg, _mr = _synthetic()
    common = dict(max_ground_range=10.0, max_zoom=20, along_target_m=0.5,
                  gap_max_m=5.0)
    a, _ = supersample_and_bin(lat, lon, hdg, ss, **common)
    b, _ = supersample_and_bin(lat, lon, hdg, ss, keep=np.ones(len(lat), bool),
                               **common)
    assert set(a) == set(b)
    for k in a:
        assert np.allclose(a[k][0], b[k][0])


def test_all_pings_excluded_is_degenerate_not_a_crash():
    ss, lat, lon, hdg, mr = _synthetic()
    keep = np.zeros(len(lat), bool)
    raster, _ = georectify_sidescan(ss, lat, lon, hdg, mr, pixel_size_m=0.5,
                                    max_ground_range=10.0, keep=keep)
    assert raster.size == 1, "empty mosaic must return the degenerate 1x1, not raise"
