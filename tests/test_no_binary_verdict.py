"""The clean/dirty verdict was dropped 2026-09-02; the section reports a percentage.

Two independent reasons, either sufficient:

* **The labels are administrative.** A survey was called "dirty" because it is
  SCHEDULED FOR CLEANING, not because sediment was measured in it. So the corpus
  cannot validate a clean/dirty classifier — the run then named `newsite_dirty1_0707`
  (now `newsite_reach2_tile1_0707`) carried the dirty label while sitting clean-side on
  every metric: 1.4% of its length sedimented. The run ids were renamed on 2026-09-03
  for exactly this reason; see `run_renames.json`.
* **The cutoff never separated honestly.** At the old 25 m window the classes overlap
  (clean max 11.3% flagged vs dirty min 10.6%), so the run then named
  `newsite_clean_0707` was reported DIRTY. At 10 m they separate by 0.3 percentage points across 11 surveys — a gap the
  size of noise, not a threshold worth fitting.

What remains is the flagged fraction and the percentage of canal length affected,
which the operator triages. `dirty_fraction_threshold` is gone with the verdict: it
existed only to produce it.
"""
import numpy as np
import pytest

from zanjerobot.core.shallowing import classify_section


def _zones(*spans):
    return [{"start_distance_m": a, "end_distance_m": b, "length_m": b - a,
             "max_offset_m": 0.1, "mean_offset_m": 0.07, "direction": "shallowing"}
            for a, b in spans]


def test_classify_section_reports_no_verdict():
    out = classify_section(_zones((10.0, 20.0)), np.arange(0.0, 100.0, 0.1))

    assert "verdict" not in out, "the binary call is gone"
    assert "dirty_fraction_threshold" not in out, "the arbitrary cutoff went with it"


def test_classify_section_reports_the_flagged_fraction_neutrally():
    """`dirty_fraction` carried the administrative word into a measurement."""
    out = classify_section(_zones((10.0, 20.0)), np.arange(0.0, 100.0, 0.1),
                           window_m=10.0)

    assert "flagged_fraction" in out
    assert "n_flagged_windows" in out
    assert "dirty_fraction" not in out
    assert "n_dirty_windows" not in out


def test_flagged_fraction_counts_windows_overlapping_a_zone():
    """One 10 m zone over a 100 m survey tiled into 10 m windows flags ~1 window."""
    out = classify_section(_zones((10.0, 20.0)), np.arange(0.0, 100.0, 0.1),
                           window_m=10.0)

    assert out["n_windows"] == 10
    # Half-open overlap (zone.start < window.end AND zone.end > window.start), so a
    # zone ending exactly on a window edge does NOT flag the next window.
    assert out["n_flagged_windows"] == 1
    assert out["flagged_fraction"] == pytest.approx(0.1)


def test_no_zones_flags_nothing():
    out = classify_section([], np.arange(0.0, 100.0, 0.1), window_m=10.0)

    assert out["n_flagged_windows"] == 0
    assert out["flagged_fraction"] == 0.0


def test_window_default_is_the_calibrated_ten_metres():
    """25 m was the old default; it over-dilates each zone, so the fraction overstates
    the affected length."""
    from zanjerobot.config import ShallowingDetector

    assert ShallowingDetector().window_m == 10.0
    assert not hasattr(ShallowingDetector(), "dirty_fraction_threshold")
