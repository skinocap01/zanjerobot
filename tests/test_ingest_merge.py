"""Merging several .sl3 files that are one continuous survey into one run.

A recorder rollover splits a single transect across files: newsite_reach2_tile1 ends
01:13:35 and tile2 starts 01:13:44, their last and first ping positions
1 m apart. Those are one survey and belong in one run directory, the same way
several .BIN logs are one GPS track. Files from DIFFERENT surveys must not be
merged: see the guards below.
"""
import numpy as np
import pandas as pd
import pytest

from zanjerobot.stages.ingest import merge_sonars


def _stub(t0, n_pings=6, n_samples=8, fill=1, max_range=15.0, name="a.sl3",
          lat=33.60, lon0=-112.18, lon1=-112.17):
    """A minimal stand-in for sonarlight's Sonar: a flat per-ping df + .image().

    ``fill`` paints every image sample, so a merged image can be traced back to
    the file each row came from.
    """
    class _StubSonar:
        def __init__(self):
            t = pd.date_range(pd.Timestamp(t0, unit="s"), periods=n_pings, freq="s")
            self.df = pd.DataFrame({
                "survey": ["sidescan"] * n_pings,
                "datetime": t,
                "latitude": np.full(n_pings, lat),
                "longitude": np.linspace(lon0, lon1, n_pings),
                "gps_heading": np.full(n_pings, 1.5),
                "gps_speed": np.full(n_pings, 1.0),
                "water_depth": np.full(n_pings, 1.0),
                "max_range": np.full(n_pings, max_range),
            })
            self.path = name
            self._img = np.full((n_pings, n_samples), fill, dtype=np.uint8)

        def image(self, which):
            return self._img

    return _StubSonar()


def test_merge_orders_sources_by_time_and_keeps_image_rows_aligned():
    """Sources handed over out of order are merged in TIME order, and image row i
    still describes df row i."""
    later = _stub(t0=2000.0, fill=2, name="second.sl3")
    earlier = _stub(t0=1000.0, fill=1, name="first.sl3")

    merged = merge_sonars([later, earlier])

    df = merged.df
    img = merged.image("sidescan")
    assert len(df) == 12
    assert len(img) == 12
    # Time-ordered, not argument-ordered.
    assert df["datetime"].is_monotonic_increasing
    # Image rows follow the same order: first six pings came from the earlier file.
    assert (img[:6] == 1).all(), "earliest source's image rows must come first"
    assert (img[6:] == 2).all(), "later source's image rows must come second"


def test_merge_refuses_sources_whose_ping_times_overlap():
    """Concatenating in source order equals sorting by time ONLY while the sources
    are disjoint in time. Overlapping files are two recordings of the same water,
    not a continuation, so merging them would scramble the image/df alignment."""
    first = _stub(t0=1000.0, n_pings=10, name="first.sl3")   # 1000..1009
    overlapping = _stub(t0=1005.0, n_pings=10, name="dup.sl3")  # 1005..1014

    with pytest.raises(ValueError, match="overlap"):
        merge_sonars([first, overlapping])


def test_merge_refuses_sources_recorded_at_different_range_settings():
    """_geometric_correct takes the median slant range over the whole merged set and
    _apply_egn divides by its single across-track mean profile, so merging two range
    settings silently rescales one file's cross-track axis by the other's."""
    fifteen = _stub(t0=1000.0, max_range=15.0, name="r15.sl3")
    thirty = _stub(t0=2000.0, max_range=30.0, name="r30.sl3")

    with pytest.raises(ValueError, match="max_range"):
        merge_sonars([fifteen, thirty])


def test_merge_allows_the_per_ping_range_jitter_seen_in_real_files():
    """Real files carry a few stray max_range values (newsite_reach2_tile1_0707 has three
    distinct ones around 14.996 m). That is jitter, not a different setting."""
    a = _stub(t0=1000.0, max_range=14.996, name="a.sl3")
    b = _stub(t0=2000.0, max_range=14.994, name="b.sl3")

    merged = merge_sonars([a, b])

    assert len(merged.df) == 12


def test_merged_image_names_the_channel_when_sample_counts_differ():
    """A bare numpy shape error from deep inside run_sidescan would not say which
    file or which channel was the odd one out."""
    a = _stub(t0=1000.0, n_samples=8, name="eight.sl3")
    b = _stub(t0=2000.0, n_samples=12, name="twelve.sl3")
    merged = merge_sonars([a, b])

    with pytest.raises(ValueError, match="sidescan"):
        merged.image("sidescan")


def test_merged_df_records_which_file_each_ping_came_from():
    """A merged run loses the one-run-one-file assumption every artifact was built
    under, so each ping has to carry its origin for anything downstream to trace a
    detection back to a recording."""
    a = _stub(t0=1000.0, n_pings=4, name="first.sl3")
    b = _stub(t0=2000.0, n_pings=3, name="second.sl3")

    merged = merge_sonars([a, b])

    assert list(merged.df["source_file"]) == ["first.sl3"] * 4 + ["second.sl3"] * 3


def test_merge_refuses_sources_recorded_at_different_sites():
    """The corpus's real trap: newsite_reach1 (14:24) and newsite_reach2_tile1 (00:34) do not
    overlap in time and share a range setting, yet sit 17.8 km apart. Nothing else in
    the guard set would notice."""
    dirty = _stub(t0=1000.0, name="dirty.sl3", lat=33.60, lon0=-112.18, lon1=-112.17)
    clean = _stub(t0=50000.0, name="clean.sl3", lat=33.49, lon0=-111.99, lon1=-111.98)

    with pytest.raises(ValueError, match="km apart|apart"):
        merge_sonars([dirty, clean])


def test_merge_allows_the_real_28_minute_seam_between_dirty_tiles():
    """newsite_reach2_tile2 ends 01:38:48 and tile3 starts 02:07:04, their ping
    positions 28 m apart. That is one survey resuming, and the guard must not reject
    it."""
    lat = 33.605
    # ~28 m of longitude at this latitude
    deg = 28.0 / (111_320.0 * np.cos(np.radians(lat)))
    tile2 = _stub(t0=0.0, name="tile2.sl3", lat=lat, lon0=-112.186, lon1=-112.185)
    tile3 = _stub(t0=1690.0, name="tile3.sl3", lat=lat,
                  lon0=-112.185 + deg, lon1=-112.184 + deg)

    merged = merge_sonars([tile2, tile3])

    assert len(merged.df) == 12


# ---------------------------------------------------------------------------
# run_ingest accepting several .sl3 files, the way it already accepts several .BIN
# ---------------------------------------------------------------------------

def _install_fake_sonarlight(monkeypatch, by_path):
    """Patch sonarlight.Sonar so run_ingest parses stubs instead of real .sl3 files."""
    import sonarlight

    class _FakeSonar:
        def __init__(self, path, clean=True, augment_coords=False):
            self._inner = by_path[str(path)]
            self.df = self._inner.df
            self.path = str(path)

        def image(self, which):
            return self._inner.image(which)

    monkeypatch.setattr(sonarlight, "Sonar", _FakeSonar)


def _downscan_stub(t0, n_pings, name):
    s = _stub(t0=t0, n_pings=n_pings, name=name)
    s.df["survey"] = "downscan"
    return s


def test_run_ingest_merges_a_list_of_sl3_files_into_one_run(tmp_path, monkeypatch):
    """Several .sl3 in, one run directory out — the multi-file behaviour .BIN
    already has."""
    from zanjerobot.config import PipelineConfig
    from zanjerobot.stages.ingest import run_ingest

    _install_fake_sonarlight(monkeypatch, {
        "a.sl3": _downscan_stub(1000.0, 4, "a.sl3"),
        "b.sl3": _downscan_stub(2000.0, 3, "b.sl3"),
    })

    out = run_ingest(["a.sl3", "b.sl3"], tmp_path, PipelineConfig())

    df = pd.read_csv(out["downscan_csv"])
    assert len(df) == 7, "both files' pings must land in the one run"
    assert out["metadata"]["source_file"] == ["a.sl3", "b.sl3"]


def test_run_ingest_still_accepts_a_single_sl3_path(tmp_path, monkeypatch):
    """The single-file call is what every existing caller uses; a list must not
    become mandatory."""
    from zanjerobot.config import PipelineConfig
    from zanjerobot.stages.ingest import run_ingest

    _install_fake_sonarlight(monkeypatch, {"solo.sl3": _downscan_stub(1000.0, 5, "solo.sl3")})

    out = run_ingest("solo.sl3", tmp_path, PipelineConfig())

    assert len(pd.read_csv(out["downscan_csv"])) == 5
    assert out["metadata"]["source_file"] == "solo.sl3"


# ---------------------------------------------------------------------------
# `zanjerobot process` accepting several .sl3 files
# ---------------------------------------------------------------------------

def _stub_stages_capturing_ingest(monkeypatch, seen):
    import numpy as np
    import zanjerobot.stages.ingest as ingest_mod
    import zanjerobot.stages.downscan as downscan_mod
    import zanjerobot.stages.integration as integration_mod

    def fake_ingest(sl3, out, cfg, **kw):
        seen["sl3"] = sl3
        return {"downscan_csv": "ds.csv", "sonar": object(), "bin_df": None,
                "metadata": {"has_sidescan": False}}

    def fake_downscan(csv, out, cfg, **kw):
        return {"obstruction_geojson": None, "obstruction_zones": [],
                "section_verdict": None, "distance": np.array([0.0, 1.0]),
                "excluded_time_ranges": []}

    monkeypatch.setattr(ingest_mod, "run_ingest", fake_ingest)
    monkeypatch.setattr(downscan_mod, "run_downscan", fake_downscan)
    monkeypatch.setattr(integration_mod, "run_integration", lambda *a, **k: {})


def test_process_forwards_several_sl3_files_as_a_list(tmp_path, monkeypatch):
    from click.testing import CliRunner
    from zanjerobot import cli

    seen = {}
    _stub_stages_capturing_ingest(monkeypatch, seen)
    a, b = tmp_path / "a.sl3", tmp_path / "b.sl3"
    a.write_bytes(b""); b.write_bytes(b"")

    res = CliRunner().invoke(cli.main, ["process", str(a), str(b), "-o", str(tmp_path)])

    assert res.exit_code == 0, res.output
    assert seen["sl3"] == [str(a), str(b)]


def test_process_forwards_one_sl3_file_as_a_bare_path(tmp_path, monkeypatch):
    """A single file must reach run_ingest unwrapped, so metadata.source_file stays a
    string and every existing run artifact keeps its shape."""
    from click.testing import CliRunner
    from zanjerobot import cli

    seen = {}
    _stub_stages_capturing_ingest(monkeypatch, seen)
    a = tmp_path / "solo.sl3"
    a.write_bytes(b"")

    res = CliRunner().invoke(cli.main, ["process", str(a), "-o", str(tmp_path)])

    assert res.exit_code == 0, res.output
    assert seen["sl3"] == str(a), "one file must not become a one-element list"


# ---------------------------------------------------------------------------
# Real-data check: the guards must accept the corpus's genuine rollover seams and
# reject its two distinct sites. Skips when the run artifacts are absent.
# ---------------------------------------------------------------------------

from pathlib import Path

# Every results* tree, not a hardcoded results/: the corpus moved to results_v1/ on
# 2026-09-09 and a hardcoded name turns this into a silent skip. Shared definition with
# `zanjerobot rename-runs` so there is one answer to "where is the corpus".
from zanjerobot.stages.rename import discover_results_roots

_PKG = Path(__file__).resolve().parents[1]
_RESULTS_ROOTS = discover_results_roots(_PKG)


def _corpus_csv(run):
    """The run's ingest CSV from whichever results tree holds it, else None."""
    for root in _RESULTS_ROOTS:
        csv = root / run / "01_ingest" / "sidescan.csv"
        if csv.exists():
            return csv
    return None


def _sonar_from_run(run):
    """A stand-in built from a processed run's ingest CSV — real times, positions and
    range settings, without needing the .sl3 itself."""
    csv = _corpus_csv(run)
    if csv is None:
        pytest.skip(f"{run}/01_ingest/sidescan.csv not present under "
                    f"{[str(r) for r in _RESULTS_ROOTS] or 'any results* tree'} "
                    "— process the corpus first")
    df = pd.read_csv(csv, usecols=["datetime", "latitude", "longitude", "max_range"],
                     low_memory=False)
    df["datetime"] = pd.to_datetime(df["datetime"])
    df["survey"] = "sidescan"

    class _RunSonar:
        def __init__(self):
            self.df = df
            self.path = f"{run}.sl3"

        def image(self, which):
            return np.zeros((len(df), 8), dtype=np.uint8)

    return _RunSonar()


def test_realdata_dirty_tiles_merge_as_one_survey():
    """The three dirty tiles are one transect driven in one session; every guard must
    pass them."""
    tiles = [_sonar_from_run(r) for r in
             ("newsite_reach2_tile1_0707", "newsite_reach2_tile2_0707", "newsite_reach2_tile3_0707")]

    merged = merge_sonars(tiles)

    assert [Path(p).stem for p in
            merged.df["source_file"].drop_duplicates()] == [
        "newsite_reach2_tile1_0707", "newsite_reach2_tile2_0707", "newsite_reach2_tile3_0707"]


def test_realdata_clean_and_dirty_are_refused_as_one_survey():
    """17.8 km apart, no time overlap, same range setting — only the seam guard sees it."""
    runs = [_sonar_from_run("newsite_reach1_0707"), _sonar_from_run("newsite_reach2_tile1_0707")]

    with pytest.raises(ValueError, match="apart"):
        merge_sonars(runs)
