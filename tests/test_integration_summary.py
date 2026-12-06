import numpy as np
from zanjerobot.stages.integration import _build_summary
from zanjerobot.config import PipelineConfig


def _ds_results(section):
    dist = np.arange(0.0, 250.0, 0.1)
    return {
        "distance": dist,
        "obstruction_zones": [],
        "section_summary": section,
    }


def test_summary_includes_the_flagged_fraction_and_no_verdict():
    verdict = {
        "flagged_fraction": 0.2,
        "n_flagged_windows": 2, "n_windows": 10, "zones_per_100m": 1.5,
        "total_length_m": 249.9, "window_m": 10.0, "flagged_windows": [],
    }
    summary = _build_summary(_ds_results(verdict), None, PipelineConfig())
    assert "section_verdict" not in summary, "the binary call is gone"
    assert summary["flagged_window_fraction"] == 0.2
    assert "dirty_fraction_threshold" not in summary, "the arbitrary cutoff went too"
    assert summary["n_flagged_windows"] == 2
    assert summary["zones_per_100m"] == 1.5


def test_summary_handles_a_missing_section_summary():
    """Compare mode passes section_summary=None → the section fields are None, no crash."""
    summary = _build_summary(_ds_results(None), None, PipelineConfig())
    assert summary["flagged_window_fraction"] is None
    assert summary["n_flagged_windows"] is None


def test_build_folium_map_satellite_and_centerline_no_draw(tmp_path):
    import json
    from zanjerobot.stages.integration import _build_folium_map
    dist = np.arange(0.0, 50.0, 0.1)
    ds = {
        "latitude": np.full(len(dist), 33.50),
        "longitude": np.linspace(-111.82, -111.80, len(dist)),
        "depth_clean": np.full(len(dist), 1.0),
        "distance": dist,
        "obstruction_zones": [],
        "bridge_mask": None,
    }
    # The centerline layer is the USER trim centerline (persisted canal_trim.json),
    # not a PCA-derived line — provide one so the layer is present.
    ssm = tmp_path / "03_sidescan"; ssm.mkdir(parents=True)
    (ssm / "canal_trim.json").write_text(json.dumps({
        "centerline_lat": [33.50, 33.50], "centerline_lon": [-111.82, -111.80],
        "half_width_m": 8.0}))
    out = tmp_path / "04_integration"; out.mkdir(parents=True)
    ss = {"edges_geojson": None}
    path = _build_folium_map(ds, ss, out, PipelineConfig())
    html = path.read_text()
    assert "World_Imagery" in html, "Esri satellite tiles present"
    assert "Canal centerline" in html, "user centerline overlay present"
    assert "leaflet.draw" not in html.lower(), "draw tool removed"


def test_build_folium_map_drapes_sidescan_imagery(tmp_path):
    from zanjerobot.stages.integration import _build_folium_map
    from zanjerobot.core.tiles import TILE_PX
    from PIL import Image

    dist = np.arange(0.0, 50.0, 0.1)
    ds = {
        "latitude": np.full(len(dist), 33.50),
        "longitude": np.linspace(-111.82, -111.80, len(dist)),
        "depth_clean": np.full(len(dist), 1.0),
        "distance": dist, "obstruction_zones": [], "bridge_mask": None,
    }
    # sidescan imagery is a single self-contained overlay stitched from the tile
    # pyramid (base64 data: URI) — works standalone AND when embedded elsewhere,
    # unlike the old relative-path XYZ TileLayer.
    out = tmp_path / "04_integration"; out.mkdir(parents=True)
    tiles_dir = out / "sidescan_tiles"
    tp = tiles_dir / "18" / "100"; tp.mkdir(parents=True)
    Image.new("RGBA", (TILE_PX, TILE_PX), (255, 0, 0, 255)).save(tp / "200.png")
    ss = {"edges_geojson": None, "centerline_latlon": None,
          "sidescan_overlay": {"tiles_dir": str(tiles_dir), "min_zoom": 14,
                               "max_zoom": 18,
                               "bounds": [[33.499, -111.821], [33.501, -111.799]]}}
    html = _build_folium_map(ds, ss, out, PipelineConfig()).read_text()
    assert '"Sidescan imagery"' in html, "sidescan imagery overlay present"
    assert "sidescan_tiles/{z}/{x}/{y}.png" not in html, "no relative-path tiled layer"
    assert "data:image/png;base64," in html, "served as an inlined base64 overlay"
