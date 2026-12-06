"""The CLI's --exclude-distance must reach the sidescan stage too.

Not to cut anything there — run_sidescan only RECORDS the bands — but because a run
that excluded a stretch and then wrote 'bands_m: []' would be lying to every later
consumer about what the operator dropped.
"""
import numpy as np
from click.testing import CliRunner

from zanjerobot import cli


def _stub_stages(monkeypatch, seen):
    """Replace the three stages with no-ops that record what they were handed."""
    import zanjerobot.stages.ingest as ingest_mod
    import zanjerobot.stages.downscan as downscan_mod
    import zanjerobot.stages.sidescan as sidescan_mod
    import zanjerobot.stages.integration as integration_mod

    def fake_ingest(sl3, out, cfg, **kw):
        return {"downscan_csv": "ds.csv", "sonar": object(), "bin_df": None,
                "metadata": {"has_sidescan": True}}

    def fake_downscan(csv, out, cfg, **kw):
        seen["downscan"] = kw
        return {"obstruction_geojson": None, "obstruction_zones": [],
                "section_verdict": None, "distance": np.array([0.0, 1.0]),
                "excluded_time_ranges": [("2026-07-07T20:00:00", "2026-07-07T20:05:00")]}

    def fake_sidescan(sonar, zones, out, cfg, **kw):
        seen["sidescan"] = kw
        return {}

    monkeypatch.setattr(ingest_mod, "run_ingest", fake_ingest)
    monkeypatch.setattr(downscan_mod, "run_downscan", fake_downscan)
    monkeypatch.setattr(sidescan_mod, "run_sidescan", fake_sidescan)
    monkeypatch.setattr(integration_mod, "run_integration", lambda *a, **k: {})


def test_exclude_distance_reaches_both_downscan_and_sidescan(tmp_path, monkeypatch):
    seen = {}
    _stub_stages(monkeypatch, seen)
    sl3 = tmp_path / "survey.sl3"
    sl3.write_bytes(b"")
    res = CliRunner().invoke(cli.main, ["process", str(sl3), "-o", str(tmp_path),
                                       "--exclude-distance", "100", "250"])
    assert res.exit_code == 0, res.output
    assert seen["downscan"]["exclude_distance"] == (100.0, 250.0)
    # the sidescan gets the TIME the downscan dropped, not the metre numbers
    assert seen["sidescan"]["exclude_time_ranges"] == [
        ("2026-07-07T20:00:00", "2026-07-07T20:05:00")]
    assert seen["sidescan"]["exclude_spec"] == (100.0, 250.0)


def test_no_exclude_flag_forwards_none_to_sidescan(tmp_path, monkeypatch):
    seen = {}
    _stub_stages(monkeypatch, seen)
    sl3 = tmp_path / "survey.sl3"
    sl3.write_bytes(b"")
    res = CliRunner().invoke(cli.main, ["process", str(sl3), "-o", str(tmp_path)])
    assert res.exit_code == 0, res.output
    assert seen["sidescan"]["exclude_spec"] is None
