"""One heading for the whole sidescan pipeline.

Before this, `run_sidescan` derived a heading with savgol(21) on sin/cos of the
Lowrance `gps_heading` and used it for the corrected image, `sidescan_pings.npz`, the
(s,n) canal mosaic, the canal trim, the edge detector and the GeoTIFF raster — while
`mesh_fill.build_sidescan_tiles` independently re-derived a DIFFERENT one (the tangent
of a savgol(51)-smoothed track) for the tile overlay, and `_overlay_keep_mask` measured
its turn-rate gate on that second heading.

Measured on the 07-07 runs, the two disagree by more than 10 degrees on 7-15% of moving
pings, which at the canal half-width moves a wall return 0.30-0.38 m along-track at the
median and up to 2.4 m at p95. So the map and the ML substrate placed the same return in
two different places.

Neither heading is better: the wall-position scatter is identical to 0.04 m (port 1.54
vs 1.54 m, starboard 3.64 vs 3.68 m). Only the disagreement was a defect, so the fix
keeps the heading the ML substrate already uses — leaving every extracted feature valid
— and makes the overlay follow it.
"""
import numpy as np
import pytest

from zanjerobot.core import mesh_fill


def _track(n=80):
    lat = np.full(n, 33.60)
    lon = -112.18 + np.arange(n) * 1e-5
    speed = np.full(n, 1.0)
    gps_heading = np.full(n, 90.0)
    rows = np.full((n, 16), 100.0, dtype=float)
    return lat, lon, gps_heading, speed, rows


def _spy_heading(monkeypatch):
    seen = {}
    real = mesh_fill.supersample_and_bin

    def spy(slat, slon, sheading_deg, *a, **kw):
        seen["heading"] = np.asarray(sheading_deg, float).copy()
        return real(slat, slon, sheading_deg, *a, **kw)

    monkeypatch.setattr(mesh_fill, "supersample_and_bin", spy)
    return seen


def test_tiles_use_a_supplied_heading_verbatim(tmp_path, monkeypatch):
    """The pipeline's single heading must reach the renderer unchanged, not be
    re-derived from the track."""
    from zanjerobot.config import PipelineConfig

    lat, lon, gps_heading, speed, rows = _track()
    supplied = np.linspace(80.0, 100.0, len(lat))     # deliberately NOT the tangent
    seen = _spy_heading(monkeypatch)

    mesh_fill.build_sidescan_tiles(lat, lon, gps_heading, speed, rows, 10.0,
                                   tmp_path / "tiles", PipelineConfig(),
                                   heading=supplied)

    assert np.allclose(seen["heading"], supplied), "supplied heading was overridden"


def test_without_a_supplied_heading_the_old_tangent_behaviour_is_kept(tmp_path, monkeypatch):
    """Callers that pass nothing (and the unit tests around mesh-fill) keep working."""
    from zanjerobot.config import PipelineConfig

    lat, lon, gps_heading, speed, rows = _track()
    seen = _spy_heading(monkeypatch)

    mesh_fill.build_sidescan_tiles(lat, lon, gps_heading, speed, rows, 10.0,
                                   tmp_path / "tiles", PipelineConfig())

    # due east track -> tangent ~90 deg, which is what smooth_track would derive
    assert np.allclose(seen["heading"], 90.0, atol=1.0)


def test_run_sidescan_draws_tiles_with_the_same_heading_it_saves(tmp_path, monkeypatch):
    """The end-to-end guarantee: whatever heading lands in sidescan_pings.npz (and so
    in every object feature) is the heading the tile overlay is rendered with."""
    import json

    from zanjerobot.config import PipelineConfig
    from zanjerobot.core.object_features import load_ping_geometry
    from zanjerobot.stages.sidescan import run_sidescan
    from tests.test_sidescan import _stub_sonar

    seen = _spy_heading(monkeypatch)
    cfg = PipelineConfig()
    cfg.sidescan.canal_trim_enabled = False
    zones = tmp_path / "zones.geojson"
    zones.write_text(json.dumps({"type": "FeatureCollection", "features": []}))

    run_sidescan(_stub_sonar(), str(zones), str(tmp_path), cfg)

    saved = load_ping_geometry(tmp_path)["heading"]
    assert "heading" in seen, "the tile builder never ran"
    assert np.allclose(seen["heading"], saved), (
        "the overlay was drawn with a different heading than the one persisted for "
        "the ML substrate")
