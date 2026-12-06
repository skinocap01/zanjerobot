"""Excluded-band bookkeeping: the CONTROL cell's EXCLUDE bands, carried onto the
sidescan side as a FLAG (never a cut) so labels/windows drawn there are filterable.

Bands are matched by TIME, not by metre number: the downscan axis is built over the
post-speed-gate subset while every sidescan-side axis spans all pings, so a metre on
one is not a metre on the other.
"""
import json

import numpy as np
import pandas as pd
import pytest

from zanjerobot.core.excluded_bands import (ExcludedBands, load_excluded_bands,
                                        resolve_bands, save_excluded_bands)


def _track(n=500, lat0=33.50, lon0=-111.98):
    """A due-east track at 1 m/ping with 1 Hz timestamps."""
    m_per_deg_lon = 111_320.0 * np.cos(np.radians(lat0))
    lon = lon0 + np.arange(n) * (1.0 / m_per_deg_lon)
    lat = np.full(n, lat0)
    times = pd.date_range("2026-07-07T20:00:00Z", periods=n, freq="s")
    return lat, lon, times


def _epoch(times):
    return pd.DatetimeIndex(times).astype("int64").to_numpy() / 1e9


# --------------------------------------------------------------------------
# resolve_bands (shared with downscan — must agree exactly)
# --------------------------------------------------------------------------

def test_resolve_bands_expands_end_to_the_survey_length():
    assert resolve_bands([(0, 10), (50, "end")], 100.0) == [(0.0, 10.0), (50.0, 100.0)]


def test_resolve_bands_accepts_a_single_bare_band():
    assert resolve_bands((5, 20), 100.0) == [(5.0, 20.0)]


def test_resolve_bands_of_none_is_empty():
    assert resolve_bands(None, 100.0) == []


# --------------------------------------------------------------------------
# Building from time ranges
# --------------------------------------------------------------------------

def test_pings_inside_a_time_range_are_flagged():
    lat, lon, times = _track()
    ranges = [(str(times[100]), str(times[200]))]
    eb = ExcludedBands.from_times(_epoch(times), ranges, lat, lon)
    mask = eb.ping_mask()
    assert mask.dtype == bool and mask.size == lat.size
    assert not mask[50]
    assert mask[150]
    assert not mask[300]


def test_a_range_running_past_the_track_end_still_flags_the_tail():
    """The trailing ('4125', 'end') case: the band outlives the sidescan track."""
    lat, lon, times = _track()
    ranges = [(str(times[400]), "2026-07-08T00:00:00Z")]
    eb = ExcludedBands.from_times(_epoch(times), ranges, lat, lon)
    assert eb.ping_mask()[-1]
    assert not eb.ping_mask()[0]


def test_no_ranges_flags_nothing():
    lat, lon, times = _track()
    eb = ExcludedBands.from_times(_epoch(times), [], lat, lon)
    assert not eb.ping_mask().any()
    assert not eb
    assert eb.contains_latlon(lat[10], lon[10]) is False


def test_an_empty_track_flags_nothing_rather_than_raising():
    eb = ExcludedBands.from_times(np.array([]), [("2026-01-01", "2026-01-02")],
                                  np.array([]), np.array([]))
    assert eb.ping_mask().size == 0
    assert eb.segments() == []
    assert eb.contains_latlon(33.5, -111.98) is False


# --------------------------------------------------------------------------
# Queries the consumers use
# --------------------------------------------------------------------------

def test_contains_latlon_uses_the_nearest_ping():
    """Label polygons are geographic — they carry no ping index and no timestamp."""
    lat, lon, times = _track()
    eb = ExcludedBands.from_times(_epoch(times), [(str(times[0]), str(times[100]))],
                                  lat, lon)
    assert eb.contains_latlon(lat[50], lon[50]) is True
    assert eb.contains_latlon(lat[300], lon[300]) is False


def test_contains_ping_range_flags_a_window_straddling_an_edge():
    """features.csv rows carry ping_start/ping_end — flag conservatively."""
    lat, lon, times = _track()
    eb = ExcludedBands.from_times(_epoch(times), [(str(times[0]), str(times[100]))],
                                  lat, lon)
    assert eb.contains_ping_range(95, 105) is True
    assert eb.contains_ping_range(200, 210) is False


def test_ping_ranges_collapse_the_mask_to_index_intervals():
    lat, lon, times = _track()
    eb = ExcludedBands.from_times(
        _epoch(times), [(str(times[10]), str(times[20])),
                        (str(times[100]), str(times[110]))], lat, lon)
    assert eb.ping_ranges() == [[10, 21], [100, 111]]     # half-open


def test_segments_returns_one_latlon_run_per_contiguous_excluded_stretch():
    lat, lon, times = _track()
    eb = ExcludedBands.from_times(
        _epoch(times), [(str(times[0]), str(times[50])),
                        (str(times[400]), str(times[-1]))], lat, lon)
    segs = eb.segments()
    assert len(segs) == 2
    assert segs[0][1][0] == pytest.approx(lon[0])
    assert segs[-1][1][-1] == pytest.approx(lon[-1])


# --------------------------------------------------------------------------
# Per-run provenance record
# --------------------------------------------------------------------------

def test_saved_record_lands_next_to_the_other_sidescan_metadata(tmp_path):
    lat, lon, times = _track()
    eb = ExcludedBands.from_times(_epoch(times), [(str(times[0]), str(times[50]))],
                                  lat, lon)
    path = save_excluded_bands(tmp_path, eb)
    assert path == tmp_path / "03_sidescan" / "excluded_bands.json"
    assert json.loads(path.read_text())["ping_ranges"] == [[0, 51]]


def test_record_keeps_the_metre_bands_for_reading_but_matches_on_ping_index(tmp_path):
    lat, lon, times = _track()
    eb = ExcludedBands.from_times(_epoch(times), [(str(times[0]), str(times[50]))],
                                  lat, lon, spec=[(0, 1071)], bands_m=[(0.0, 1071.0)])
    rec = json.loads(save_excluded_bands(tmp_path, eb).read_text())
    assert rec["spec"] == [[0, 1071]]
    assert rec["bands_m"] == [[0.0, 1071.0]]
    assert rec["bands_m_axis"].startswith("downscan")   # names the axis it came from
    assert rec["ping_ranges"] == [[0, 51]]


def test_load_returns_none_when_no_record_was_written(tmp_path):
    assert load_excluded_bands(tmp_path) is None


def test_bands_rebuild_from_a_saved_record_without_needing_timestamps(tmp_path):
    """The consumption side has the ping track and the record — no .sl3, no clock."""
    lat, lon, times = _track()
    save_excluded_bands(tmp_path, ExcludedBands.from_times(
        _epoch(times), [(str(times[100]), str(times[200]))], lat, lon))
    eb = ExcludedBands.from_run(tmp_path, lat, lon)
    assert eb.ping_ranges() == [[100, 201]]
    assert eb.contains_latlon(lat[150], lon[150]) is True
    assert eb.contains_ping_range(150, 152) is True


def test_from_run_without_a_record_flags_nothing(tmp_path):
    lat, lon, _ = _track()
    eb = ExcludedBands.from_run(tmp_path, lat, lon)
    assert not eb
    assert not eb.ping_mask().any()
