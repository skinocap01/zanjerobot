import numpy as np
import pytest
from zanjerobot.stages.downscan import _detect_single_run
from zanjerobot.config import PipelineConfig


def _make_config(**overrides):
    cfg = PipelineConfig()
    for k, v in overrides.items():
        setattr(cfg.shallowing_detector, k, v)
    return cfg


def _synthetic_bp(dist, mound_center=None, mound_amplitude=0.15, mound_width=5.0,
                  noise_std=0.01, seed=0):
    """Build a synthetic bandpass residual (zero-mean noise + optional Gaussian mound).

    A negative mound (depth_bp < 0) corresponds to the bed being shallower than
    the running level — the physical signature of a obstruction deposit.
    """
    np.random.seed(seed)
    bp = np.random.normal(0, noise_std, len(dist))
    if mound_center is not None:
        bp -= mound_amplitude * np.exp(-((dist - mound_center) ** 2) / (2 * mound_width ** 2))
    return bp


def test_detect_narrow_object():
    """A 0.6 m wide, 8 cm shallowing (scooter-scale) → detected via the 0.5 m coherence.

    This is the forcing case that distinguishes the new detector from the old MAD path:
    the old code's min_zone_length=2.0 rejects a 0.6 m zone, the new 0.5 m coherence keeps it.
    """
    dist  = np.arange(0, 200, 0.1)
    depth = 0.5 * np.ones_like(dist)
    bp    = np.zeros_like(dist)
    bp[(dist >= 100.0) & (dist < 100.6)] = -0.08   # 8 cm shallower over 0.6 m

    cfg = _make_config(threshold_m=0.05, min_coherence_length_m=0.5)
    lat = np.full_like(dist, 33.5)
    lon = np.full_like(dist, -111.8)

    zones = _detect_single_run(dist, depth, bp, lat, lon, cfg)

    assert len(zones) >= 1, "Should detect the 0.6 m object"
    z = zones[0]
    assert 99.9 < z["start_distance_m"] < 100.1
    assert 100.5 < z["end_distance_m"] < 100.8
    assert z["mean_offset_m"] > 0.05
    assert z["max_offset_m"] > 0.05
    assert z["direction"] == "shallowing"


def test_clean_no_false_positives():
    """Zero-mean noise with amplitude below the 5 cm threshold → zero detections."""
    dist  = np.arange(0, 200, 0.1)
    depth = 0.5 * np.ones_like(dist)
    bp    = _synthetic_bp(dist, mound_center=None, noise_std=0.01, seed=1)

    cfg = _make_config(threshold_m=0.05, min_coherence_length_m=0.5)
    lat = np.full_like(dist, 33.5)
    lon = np.full_like(dist, -111.8)

    zones = _detect_single_run(dist, depth, bp, lat, lon, cfg)
    assert len(zones) == 0, f"Expected 0 zones on clean data, got {len(zones)}"


def test_wide_mound_detected():
    """Wide flat-topped 12 cm deposit → detected, covering most of its 60 m span."""
    dist  = np.arange(0, 200, 0.1)
    depth = 0.5 * np.ones_like(dist)
    np.random.seed(2)
    bp    = np.random.normal(0, 0.005, len(dist))
    bp[(dist >= 70) & (dist <= 130)] -= 0.12

    cfg = _make_config(threshold_m=0.05, min_coherence_length_m=0.5)
    lat = np.full_like(dist, 33.5)
    lon = np.full_like(dist, -111.8)

    zones = _detect_single_run(dist, depth, bp, lat, lon, cfg)

    assert len(zones) >= 1
    total_detected = sum(z["length_m"] for z in zones)
    assert total_detected > 40, f"Should detect most of the 60 m mound, got {total_detected:.0f} m"


# test_contiguous_zones_min_length lived here too, byte-identical to the copy in
# test_shallowing.py. `downscan._contiguous_zones` is a re-export of
# `shallowing._contiguous_zones` — the SAME function object — so the two ran the same
# assertions on the same code. Kept in test_shallowing.py, where the function is defined.
