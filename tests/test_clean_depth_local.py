"""Deep-side despiking must be LOCAL, and must stay ASYMMETRIC.

The old rule was `depth > spike_factor * GLOBAL median`. Being global and relative, it
switches itself off as the canal deepens: measured 2026-08-21 it removed 322 pings on
mesa_Auto1 (median depth 0.41 m) but **zero** on newsite_reach1_0707 (0.80 m) and
newsite_reach2_tile1_0707 (0.95 m) — the two runs carrying +164 cm and +125 cm false-deep
excursions.

That was believed harmless, because the shallowing detector reads only the negative side
behind a 0.5 m coherence gate. Measured 2026-09-03, it is not: repairing the missed
excursions removes mesa_FullSpd1's ONLY zone (13.0 m -> 0.0 m affected, 3.22% -> 0.00%)
and 19 m of newsite_reach1_0707's. A clean survey was being reported in the dirty range
because of it.

TWO constraints, and the second is the one that makes this dangerous to get wrong:

1. The test must be **local** — a rolling median with a MAD scale — so it does not weaken
   as the canal deepens.
2. It must remain **asymmetric**. A deposit raises the bed, which reads as a SHALLOW
   excursion; that is the signal. A symmetric outlier filter would delete exactly what
   the detector exists to find.
"""
import numpy as np
import pytest

from zanjerobot.core.signal import clean_depth


def _bed(n=1200, depth=0.9, noise=0.01, seed=0):
    rng = np.random.default_rng(seed)
    return np.full(n, depth) + rng.normal(0, noise, n)


def test_sustained_deep_plateau_is_removed_on_a_deep_canal():
    """The real failure: a 40-ping lost-lock plateau at ~2x depth, on a 0.9 m canal where
    the old `> 4 x global median` rule never fires."""
    d = _bed()
    d[500:540] += 1.1                      # +1.1 m for 40 pings, as measured on real runs

    out = clean_depth(d)

    assert np.max(out[495:545]) < 1.1, "the plateau survived"
    assert abs(np.median(out) - 0.9) < 0.02, "the rest of the profile moved"


def test_a_shallow_excursion_is_KEPT():
    """A deposit is a shallow excursion. Removing it would delete the signal."""
    d = _bed()
    d[500:560] -= 0.25                     # 25 cm of sediment over 60 pings

    out = clean_depth(d)

    assert np.min(out[500:560]) < 0.70, "the deposit was despiked away"


def test_the_old_global_rule_still_catches_absurd_values():
    d = _bed()
    d[300] = 12.0                          # lost lock, one ping
    d[301] = 0.0                           # dropout below min_depth

    out = clean_depth(d)

    assert out[300] < 2.0 and out[301] > 0.5


def test_a_clean_profile_is_left_alone():
    """No over-cleaning: on a quiet bed almost nothing should be touched."""
    d = _bed(noise=0.02)

    out = clean_depth(d)

    assert np.allclose(out, d, atol=0.08)


def test_a_real_depth_gradient_is_not_treated_as_outliers():
    """The canal genuinely deepens along its length; a rolling median follows that, a
    global threshold would not."""
    d = np.linspace(0.5, 1.6, 1500) + np.random.default_rng(1).normal(0, 0.01, 1500)

    out = clean_depth(d)

    assert np.allclose(out, d, atol=0.08), "a gradient was mistaken for spikes"


def test_deep_rejection_does_not_weaken_as_the_canal_deepens():
    """The whole point. The same excursion must be caught at 0.4 m and at 1.3 m."""
    caught = []
    for base in (0.4, 0.9, 1.3):
        d = _bed(depth=base)
        d[600:640] += 1.0
        out = clean_depth(d)
        caught.append(np.max(out[595:645]) < base + 0.5)
    assert all(caught), f"missed at some depth: {caught}"


def test_nan_safe_and_length_preserving():
    d = _bed()
    d[100:110] = np.nan

    out = clean_depth(d)

    assert len(out) == len(d)
    assert np.isfinite(out).all(), "NaNs must be interpolated away as before"
