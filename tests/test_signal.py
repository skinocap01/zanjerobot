import numpy as np
import pytest
from zanjerobot.core.signal import (
    clean_depth,
    resample_uniform,
    bandpass_depth,
    depth_fft,
    sliding_window_psd,
    bridge_gap_mask,
)


def test_bridge_gap_mask_flags_only_the_seam():
    # Real samples: 0..10 m dense, then a 140 m jump to 150, then 150..160 dense
    # (an --exclude seam / dropout). Uniform grid every 0.5 m over the full span.
    distance = np.concatenate([np.arange(0, 11, 1.0), np.arange(150, 161, 1.0)])
    grid = np.arange(0.0, 160.0, 0.5)
    mask = bridge_gap_mask(distance, grid, gap_m=8.0)
    # points inside the 10→150 gap are bridged; points near real samples are not
    assert mask[(grid > 11) & (grid < 149)].all()
    assert not mask[grid <= 10].any()
    assert not mask[grid >= 150].any()


def test_bridge_gap_mask_none_when_dense():
    distance = np.arange(0.0, 100.0, 0.2)   # no gaps larger than 0.2 m
    grid = np.arange(0.0, 100.0, 0.1)
    assert not bridge_gap_mask(distance, grid, gap_m=8.0).any()


def test_bridge_gap_mask_threshold_respected():
    distance = np.array([0.0, 1.0, 6.0, 7.0])   # a 5 m gap between 1 and 6
    grid = np.arange(0.0, 7.0, 0.5)
    assert not bridge_gap_mask(distance, grid, gap_m=8.0).any()   # 5 m < 8 m
    assert bridge_gap_mask(distance, grid, gap_m=4.0)[(grid > 1) & (grid < 6)].all()


def test_clean_depth_removes_spike():
    depth = np.full(100, 0.5)
    depth[50] = 10.0  # spike
    cleaned = clean_depth(depth, spike_factor=4.0)
    assert cleaned[50] < 1.0, "Spike should be interpolated away"
    assert np.allclose(cleaned[40:60], 0.5, atol=0.01)


def test_clean_depth_no_spikes():
    depth = np.linspace(0.4, 0.6, 100)
    cleaned = clean_depth(depth)
    assert np.allclose(cleaned, depth), "Clean signal should be returned unchanged"


def test_resample_uniform_spacing():
    dist = np.array([0.0, 0.1, 0.35, 0.6, 1.0])
    vals = np.array([1.0, 2.0, 3.0,  2.5, 1.5])
    d_u, v_u = resample_uniform(dist, vals, dx=0.1)
    diffs = np.diff(d_u)
    assert np.allclose(diffs, 0.1, atol=1e-10), "Output should be uniformly spaced"
    assert len(d_u) == len(v_u)


def test_bandpass_depth_rejects_below_nyquist():
    dist  = np.arange(0, 100, 0.1)
    depth = np.sin(2 * np.pi * dist / 2.0)
    with pytest.raises(ValueError, match="Nyquist"):
        bandpass_depth(dist, depth, cutoff_short=0.05)


def test_bandpass_depth_passband():
    """A sinusoid within the passband should survive; one outside should be attenuated."""
    dist = np.arange(0, 500, 0.1)
    # 5 m wavelength — clearly inside [0.3, 50] passband
    inside  = np.sin(2 * np.pi * dist / 5.0)
    # 0.25 m wavelength — above Nyquist (0.2 m) but below cutoff_short=0.3 m → rejected
    outside = np.sin(2 * np.pi * dist / 0.25)

    out_inside  = bandpass_depth(dist, inside,  cutoff_short=0.3, cutoff_long=50.0)
    out_outside = bandpass_depth(dist, outside, cutoff_short=0.3, cutoff_long=50.0)

    rms_inside  = np.sqrt(np.mean(out_inside[100:-100]**2))
    rms_outside = np.sqrt(np.mean(out_outside[100:-100]**2))

    assert rms_inside  > 0.3,  "Passband signal should be mostly preserved"
    assert rms_outside < 0.05, "Out-of-band signal should be strongly attenuated"


def test_depth_fft_known_frequency():
    """A pure sinusoid should produce a peak at the correct wavelength."""
    dist  = np.arange(0, 200, 0.1)
    wavelength = 3.0  # meters
    depth = np.sin(2 * np.pi * dist / wavelength)
    wl, power = depth_fft(dist, depth)
    peak_wl = wl[np.argmax(power)]
    assert abs(peak_wl - wavelength) < 0.5, f"Expected peak near {wavelength} m, got {peak_wl:.2f} m"


def test_sliding_window_psd_range():
    """All returned ratios should be between 0 and 1."""
    np.random.seed(42)
    dist  = np.arange(0, 200, 0.1)
    depth = np.random.normal(0, 0.05, len(dist))
    centers, ratios = sliding_window_psd(dist, depth)
    assert len(centers) > 0
    assert np.all(ratios >= 0) and np.all(ratios <= 1)


def test_resample_uniform_anchor_invariant():
    """Resampled VALUES must not depend on a large absolute origin (a far-away anchor).

    A distance axis anchored ~34 km from the survey must give bit-identical resampled values,
    otherwise float-precision noise at that magnitude flips borderline detections.
    """
    rng = np.random.default_rng(0)
    dist = np.cumsum(rng.uniform(0.05, 0.3, 500))
    dist = dist - dist[0]                                   # 0-based
    vals = np.sin(dist) + rng.normal(0, 0.01, dist.size)
    _, v0 = resample_uniform(dist, vals, dx=0.1)
    _, vK = resample_uniform(dist + 34_000.0, vals, dx=0.1)  # +34 km anchor offset
    assert len(v0) == len(vK)
    assert np.max(np.abs(v0 - vK)) < 1e-10   # was ~1.4e-9 before the fix
