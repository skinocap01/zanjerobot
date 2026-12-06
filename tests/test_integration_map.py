from pathlib import Path
import numpy as np
import pytest
from zanjerobot.config import PipelineConfig
from zanjerobot.stages.integration import _build_folium_map


def _min_ds_results():
    n = 20
    return {
        "latitude": np.linspace(33.5, 33.501, n),
        "longitude": np.linspace(-111.8, -111.799, n),
        "depth_clean": np.linspace(1, 2, n),
        "distance": np.linspace(0, 100, n),
        "obstruction_zones": [],
        "bridge_mask": None,
    }


def test_map_has_single_embedded_sidescan_layer_no_relative_tiles(tmp_path):
    """One sidescan layer only, named plainly 'Sidescan imagery', served as a
    self-contained data: URI (works standalone AND embedded in report_bundle).
    The old relative-path tiled layer is gone (it never rendered inside the
    bundle's iframe -- relative URLs can't resolve there)."""
    out = tmp_path / "04_integration"; out.mkdir(parents=True)
    tiles_dir = out / "sidescan_tiles"
    _write_tile(tiles_dir, 18, 100, 200)
    ss = {"sidescan_overlay": {"tiles_dir": str(tiles_dir), "min_zoom": 16,
                               "max_zoom": 18,
                               "bounds": [[33.5, -111.8], [33.501, -111.799]]},
          "edges_geojson": None, "centerline_latlon": None}
    path = _build_folium_map(_min_ds_results(), ss, out, PipelineConfig())
    html = Path(path).read_text()
    assert "sidescan_tiles/{z}/{x}/{y}.png" not in html   # tiled layer removed
    assert "data:image/png;base64" in html                # embedded overlay present
    assert html.count('"Sidescan imagery"') == 1          # exactly one, plainly named
    assert "Sidescan imagery (embedded)" not in html      # no "(embedded)" suffix


def test_map_enables_polygon_and_rectangle_draw_tools(tmp_path):
    out = tmp_path / "04_integration"; out.mkdir(parents=True)
    tiles_dir = out / "sidescan_tiles"; tiles_dir.mkdir()
    ss = {"sidescan_overlay": {"tiles_dir": str(tiles_dir), "min_zoom": 16,
                               "max_zoom": 21,
                               "bounds": [[33.5, -111.8], [33.501, -111.799]]},
          "edges_geojson": None, "centerline_latlon": None}
    path = _build_folium_map(_min_ds_results(), ss, out, PipelineConfig())
    compact = Path(path).read_text().replace(" ", "")  # robust to JSON spacing
    assert '"polyline":true' in compact       # centerline tool still on
    assert '"polygon":true' in compact        # label tool on
    assert '"rectangle":true' in compact      # label tool on


def test_align_backscatter_handles_reference_anchored_ss_axis():
    """The sidescan path-distance axis is reference-anchored (can start tens of km
    up), while the downscan axis is zero-based. Aligning must zero-base the ss
    axis first — otherwise interp clamps to the left edge and the cross-sensor
    plot's backscatter trace is flat garbage at any site far from the reference."""
    from zanjerobot.stages.integration import align_backscatter
    ds_dist = np.linspace(0.0, 100.0, 51)
    ss_dist = 30_000.0 + np.linspace(0.0, 100.0, 101)   # same track, anchored far away
    backscatter = np.linspace(5.0, 25.0, 101)           # ramp along the track
    aligned = align_backscatter(ds_dist, ss_dist, backscatter)
    expected = np.interp(ds_dist, ss_dist - ss_dist[0], backscatter)
    assert np.allclose(aligned, expected)
    assert aligned[0] != aligned[-1]                    # NOT clamped flat


def test_map_renders_object_and_background_label_polygons(tmp_path):
    import json
    from zanjerobot.stages.integration import _build_folium_map

    labels_store = tmp_path / "labels.geojson"
    obj_box = [[-111.8, 33.5], [-111.8, 33.5001], [-111.7999, 33.5001], [-111.8, 33.5]]
    bg_box = [[-111.79, 33.5], [-111.79, 33.5001], [-111.7899, 33.5001], [-111.79, 33.5]]
    other_box = [[-111.6, 33.5], [-111.6, 33.5001], [-111.5999, 33.5001], [-111.6, 33.5]]
    labels_store.write_text(json.dumps({"type": "FeatureCollection", "features": [
        {"type": "Feature", "geometry": {"type": "Polygon", "coordinates": [obj_box]},
         "properties": {"class": "object", "group": "run1"}},
        {"type": "Feature", "geometry": {"type": "Polygon", "coordinates": [bg_box]},
         "properties": {"class": "background", "group": "run1"}},
        {"type": "Feature", "geometry": {"type": "Polygon", "coordinates": [other_box]},
         "properties": {"class": "object", "group": "other_run"}},
    ]}))

    out = tmp_path / "04_integration"; out.mkdir(parents=True)
    path = _build_folium_map(_min_ds_results(), None, out, PipelineConfig(),
                             labels_path=labels_store, label_group="run1")
    html = Path(path).read_text()
    assert "Object/Background labels" in html
    assert "-111.8" in html and "-111.79" in html      # run1's two polygons made it in
    assert "-111.6" not in html                        # other_run's polygon did NOT (group-scoped)


def test_band_drawn_from_persisted_trim_meta_over_config(tmp_path):
    """The ±W band must come from the run's persisted canal_trim.json (the EXACT
    centerline + W the trim used), not from config -- otherwise a config W that
    drifted from the notebook CONTROL value draws a band that doesn't match the
    trimmed image."""
    import json
    from zanjerobot.stages.integration import _canal_band_layer_for_run
    ss_dir = tmp_path / "03_sidescan"; ss_dir.mkdir(parents=True)
    (ss_dir / "canal_trim.json").write_text(json.dumps({
        "centerline_lat": [33.40, 33.41], "centerline_lon": [-111.90, -111.90],
        "half_width_m": 8.5}))
    cfg = PipelineConfig()
    cfg.sidescan.canal_centerline_geojson = None   # config has nothing -> must use the file
    cfg.sidescan.canal_trim_half_width_m = 6.0     # a STALE config W that must be ignored
    layer = _canal_band_layer_for_run(tmp_path / "04_integration", cfg)
    assert layer is not None   # built from the persisted meta despite empty config


def test_band_layer_none_when_no_meta_and_no_config(tmp_path):
    from zanjerobot.stages.integration import _canal_band_layer_for_run
    (tmp_path / "03_sidescan").mkdir(parents=True)
    cfg = PipelineConfig()
    cfg.sidescan.canal_centerline_geojson = None
    assert _canal_band_layer_for_run(tmp_path / "04_integration", cfg) is None


def test_depth_track_is_toggleable_and_off_by_default(tmp_path):
    """The dense downscan depth-track dots were added straight to the map, always
    on and drawn ON TOP of the sidescan overlay — burying it. They must instead
    live in a toggleable layer that is OFF by default, so a sidescan run opens
    showing the sidescan imagery, not a curtain of dots."""
    import re
    tiles_dir = tmp_path / "sidescan_tiles"; _write_tile(tiles_dir, 18, 100, 200)
    out = tmp_path / "04_integration"; out.mkdir(parents=True)
    ss = {"sidescan_overlay": {"tiles_dir": str(tiles_dir), "min_zoom": 16,
                               "max_zoom": 18, "bounds": None},
          "edges_geojson": None, "centerline_latlon": None}
    html = _build_folium_map(_min_ds_results(), ss, out, PipelineConfig()).read_text()
    # the depth track is a named, toggleable layer
    m = re.search(r'"Depth track[^"]*"\s*:\s*(feature_group_\w+)', html)
    assert m, "depth track should be a named FeatureGroup in the layer control"
    grp = m.group(1)
    # ...and OFF by default: folium omits the group's `.addTo(map_...)` for show=False
    assert not re.search(grp + r"\.addTo\(map_", html), "depth track must be off by default"
    # the sidescan overlay is present (so the map opens on the sidescan, not dots)
    assert '"Sidescan imagery"' in html


def test_sidescan_map_opens_on_imagery_qc_layers_off_by_default(tmp_path):
    """On a sidescan map the imagery is the star: the QC vector layers that bury
    it — depth track, canal centerline, ±W band — are all toggleable but OFF by
    default; only the sidescan imagery and the (lightened) object/background
    labels are on, so the map opens showing the trimmed sidescan."""
    import json, re
    tiles_dir = tmp_path / "sidescan_tiles"; _write_tile(tiles_dir, 18, 100, 200)
    # persisted trim meta so the ±W band layer is built (and testable as off)
    ssm = tmp_path / "03_sidescan"; ssm.mkdir(parents=True)
    (ssm / "canal_trim.json").write_text(json.dumps({
        "centerline_lat": [33.5, 33.501], "centerline_lon": [-111.8, -111.8],
        "half_width_m": 8.5}))
    labels = tmp_path / "labels.geojson"
    labels.write_text(json.dumps({"type": "FeatureCollection", "features": [
        {"type": "Feature", "geometry": {"type": "Polygon", "coordinates": [
            [[-111.801, 33.5], [-111.801, 33.5005], [-111.8005, 33.5005], [-111.801, 33.5]]]},
         "properties": {"class": "object", "group": "g1"}}]}))
    out = tmp_path / "04_integration"; out.mkdir(parents=True)
    ss = {"sidescan_overlay": {"tiles_dir": str(tiles_dir), "min_zoom": 16, "max_zoom": 18,
                               "bounds": None},
          "edges_geojson": None,
          "centerline_latlon": ([33.5, 33.501], [-111.8, -111.8])}
    html = _build_folium_map(_min_ds_results(), ss, out, PipelineConfig(),
                             labels_path=labels, label_group="g1").read_text()

    def _off(name):
        m = re.search(r'"' + re.escape(name) + r'[^"]*"\s*:\s*(feature_group_\w+)', html)
        assert m, f"{name!r} should be a named toggleable layer"
        return not re.search(m.group(1) + r"\.addTo\(map_", html)

    assert _off("Depth track"), "depth track off by default"
    assert _off("Canal centerline"), "centerline off by default"
    assert _off("Canal trim"), "±W band off by default"
    # labels stay ON (the deliverable) but lightened so the sidescan shows through
    lm = re.search(r'"Object/Background labels"\s*:\s*(feature_group_\w+)', html)
    assert lm and re.search(lm.group(1) + r"\.addTo\(map_", html), "labels on by default"
    assert '"fillOpacity": 0.15' in html, "labels lightened for see-through"


def test_map_without_labels_path_is_unaffected(tmp_path):
    out = tmp_path / "04_integration"; out.mkdir(parents=True)
    path = _build_folium_map(_min_ds_results(), None, out, PipelineConfig())
    assert Path(path).exists()   # backward compatible: no labels_path -> no crash, no layer


# ---------------------------------------------------------------------------
# _embedded_sidescan_overlays — self-contained (base64) sidescan for the report
# bundle, where the folium map is embedded via a data: URI iframe and any
# relative-path TileLayer (the on-disk sidescan_tiles/) can never resolve.
# Stitches the max-zoom tile pyramid into ONE image (same native resolution as
# the crisp tiled layer -- NOT a separately-rendered coarse mosaic) so the
# embedded layer isn't blurrier than the tiled one.
# ---------------------------------------------------------------------------

def _write_tile(tiles_dir, z, x, y, color=(255, 0, 0, 255)):
    from PIL import Image
    from zanjerobot.core.tiles import TILE_PX
    p = Path(tiles_dir) / str(z) / str(x) / f"{y}.png"
    p.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGBA", (TILE_PX, TILE_PX), color).save(p)


def test_embedded_sidescan_overlay_stitches_tiles_and_returns_bounds(tmp_path):
    from zanjerobot.stages.integration import _embedded_sidescan_overlays
    from zanjerobot.core.tiles import global_pixel_to_lonlat, TILE_PX
    tiles_dir = tmp_path / "sidescan_tiles"
    # a 2x1 tile block at zoom 18: (100,200) and (101,200)
    _write_tile(tiles_dir, 18, 100, 200)
    _write_tile(tiles_dir, 18, 101, 200)
    chunks = _embedded_sidescan_overlays(tiles_dir, 18)
    assert len(chunks) == 1                      # comfortably under the pixel cap
    data_uri, bounds = chunks[0]
    assert data_uri.startswith("data:image/png;base64,")
    exp_w, exp_n = global_pixel_to_lonlat(100 * TILE_PX, 200 * TILE_PX, 18)
    exp_e, exp_s = global_pixel_to_lonlat(102 * TILE_PX, 201 * TILE_PX, 18)
    assert bounds == [[pytest.approx(exp_s), pytest.approx(exp_w)],
                      [pytest.approx(exp_n), pytest.approx(exp_e)]]
    # decoded image spans exactly the 2x1 tile canvas -- native tile resolution,
    # not downsampled
    import base64, io
    from PIL import Image
    raw = base64.b64decode(data_uri.split(",", 1)[1])
    img = Image.open(io.BytesIO(raw))
    assert img.size == (2 * TILE_PX, TILE_PX)


def test_embedded_sidescan_overlay_missing_tiles_dir_yields_nothing(tmp_path):
    from zanjerobot.stages.integration import _embedded_sidescan_overlays
    assert _embedded_sidescan_overlays(tmp_path / "nope", 18) == []


def test_embedded_sidescan_overlay_none_args_yield_nothing():
    from zanjerobot.stages.integration import _embedded_sidescan_overlays
    assert _embedded_sidescan_overlays(None, 18) == []
    assert _embedded_sidescan_overlays("some/dir", None) == []


def test_map_embeds_sidescan_overlay_as_inline_data_uri(tmp_path):
    """The whole point: this layer must work even when canal_map.html's own
    content is later embedded as a data: URI iframe (report_bundle.html), where
    a relative-path TileLayer can never resolve. An inline data: URI has no such
    dependency."""
    tiles_dir = tmp_path / "sidescan_tiles"
    _write_tile(tiles_dir, 18, 100, 200)
    out = tmp_path / "04_integration"; out.mkdir(parents=True)
    ss = {"sidescan_overlay": {"tiles_dir": str(tiles_dir), "min_zoom": 14, "max_zoom": 18,
                               "bounds": [[33.5, -111.8], [33.501, -111.799]]},
          "edges_geojson": None, "centerline_latlon": None}
    path = _build_folium_map(_min_ds_results(), ss, out, PipelineConfig())
    html = Path(path).read_text()
    assert '"Sidescan imagery"' in html
    assert "data:image/png;base64," in html


# ---------------------------------------------------------------------------
# _detection_layers / _detection_layer_for_run — the "Detected objects" map
# layer, resolved from <run>/05_objects/detections.geojson (Task 9's output).
# ---------------------------------------------------------------------------

def _detections_file(run, feats):
    import json
    d = run / "05_objects"
    d.mkdir(parents=True, exist_ok=True)
    (d / "detections.geojson").write_text(
        json.dumps({"type": "FeatureCollection", "features": feats}))
    return d / "detections.geojson"


def _point(lat, lon, p_max=0.9):
    return {"type": "Feature",
            "geometry": {"type": "Point", "coordinates": [lon, lat]},
            "properties": {"p_max": p_max, "p_mean": 0.7, "n_windows": 4,
                           "side": "port", "s_along": 12.5, "ground_range": 3.3}}


def test_map_renders_detected_object_markers_when_the_file_exists(tmp_path):
    from zanjerobot.stages.integration import _detection_layers
    path = _detections_file(tmp_path, [_point(33.0, -112.0), _point(33.001, -112.0, 0.55)])
    fg = _detection_layers(path)
    assert fg is not None and fg.layer_name == "Detected objects"
    assert len(fg._children) == 2


def test_detection_layer_is_none_when_the_file_is_absent_or_empty(tmp_path):
    from zanjerobot.stages.integration import _detection_layers
    assert _detection_layers(None) is None
    assert _detection_layers(tmp_path / "nope.geojson") is None
    assert _detection_layers(_detections_file(tmp_path, [])) is None


def test_map_includes_detections_layer_for_a_run_that_has_them(tmp_path):
    """Mirrors test_map_renders_object_and_background_label_polygons: the layer shows up
    in the rendered map exactly when the run has a detections file."""
    from zanjerobot.stages.integration import _build_folium_map
    run = tmp_path / "results" / "r"
    out_dir = run / "04_integration"
    out_dir.mkdir(parents=True)
    _detections_file(run, [_point(33.0, -112.0)])
    path = _build_folium_map(_min_ds_results(), None, out_dir, PipelineConfig())
    assert "Detected objects" in path.read_text(encoding="utf-8")


def test_map_without_detections_has_no_detections_layer(tmp_path):
    from zanjerobot.stages.integration import _build_folium_map
    out_dir = tmp_path / "results" / "r" / "04_integration"
    out_dir.mkdir(parents=True)
    path = _build_folium_map(_min_ds_results(), None, out_dir, PipelineConfig())
    assert "Detected objects" not in path.read_text(encoding="utf-8")


def test_detection_marker_with_nan_p_max_gets_a_finite_radius(tmp_path):
    """json.loads accepts the bare NaN token, so a detections file can carry a
    non-finite p_max without failing to parse. Unguarded, that NaN survives
    into the marker radius, Folium serialises it as the JS token NaN, and
    Leaflet silently draws nothing -- no exception, no console error, the
    marker just never appears. The radius must stay finite (and land inside
    the documented 4.0-12.0 clamp) even when p_max itself is unusable."""
    import math
    from zanjerobot.stages.integration import _detection_layers
    feat = _point(33.0, -112.0, p_max=float("nan"))
    path = _detections_file(tmp_path, [feat])
    fg = _detection_layers(path)
    assert fg is not None and len(fg._children) == 1
    radius = next(iter(fg._children.values())).options["radius"]
    assert math.isfinite(radius)
    assert 4.0 <= radius <= 12.0


def test_a_malformed_property_does_not_prevent_other_detections_rendering(tmp_path):
    """One untrusted-file record with a bad property (n_windows=NaN here) must
    not take down the whole layer -- the detections layer is the newest, least
    essential thing on canal_map.html, and every other layer (depth track,
    sidescan overlay, labels, canal band) must not be collateral damage from a
    single bad row."""
    from zanjerobot.stages.integration import _detection_layers
    bad  = _point(33.0, -112.0)
    bad["properties"]["n_windows"] = float("nan")
    good = _point(33.001, -112.0, p_max=0.6)
    path = _detections_file(tmp_path, [bad, good])
    fg = _detection_layers(path)
    assert fg is not None
    assert len(fg._children) == 2   # the bad record degrades gracefully rather than vanishing


def test_a_feature_with_unusable_geometry_is_skipped_not_fatal(tmp_path):
    """Belt-and-suspenders on top of the property-level coercion above: even a
    structurally broken feature (empty coordinates -- can't unpack lat/lon at
    all) must be logged and skipped, not raise out of _detection_layers and
    take the rest of the map build down with it."""
    from zanjerobot.stages.integration import _detection_layers
    broken = {"type": "Feature", "geometry": {"type": "Point", "coordinates": []},
              "properties": {}}
    good = _point(33.0, -112.0)
    path = _detections_file(tmp_path, [broken, good])
    fg = _detection_layers(path)
    assert fg is not None
    assert len(fg._children) == 1   # only the good feature rendered, no exception


def test_detection_layer_is_none_for_a_non_feature_collection_json(tmp_path):
    """Same threat model as the already-handled corrupt-JSON case: syntactically
    valid JSON that isn't a FeatureCollection object (e.g. a bare list) must
    degrade to None, not raise AttributeError out of gj.get('features', [])."""
    import json
    from zanjerobot.stages.integration import _detection_layers
    path = tmp_path / "not_a_collection.geojson"
    path.write_text(json.dumps([1, 2, 3]))
    assert _detection_layers(path) is None


def test_detection_marker_with_infinite_coordinates_is_skipped_not_silently_added(tmp_path):
    """D7: float('inf')/-inf UNPACKS and converts just fine -- float() only raises
    on genuinely unparsable input, not on non-finite values. Folium's own
    ``validate_location`` happens to catch NaN specifically (verified empirically:
    ``folium.CircleMarker(location=[nan, x])`` raises ValueError, which the
    existing try/except already catches) -- but it does NOT catch Infinity
    (verified: ``location=[inf, x]`` constructs without error). A detections file
    is untrusted input and ``json.loads`` accepts the bare ``Infinity``/``-Infinity``
    tokens same as ``NaN`` (the same reasoning ``_safe_float``'s docstring already
    gives for every property), so an infinite ground_range/upstream division could
    write an infinite coordinate that sails through this gap and creates a marker
    at an unrenderable location -- exactly the silent-vanishing failure mode
    ``_safe_float`` already guards every property against, just not yet applied to
    the geometry itself. Confirms the bad feature is excluded while a good sibling
    still renders."""
    from zanjerobot.stages.integration import _detection_layers
    bad = _point(float("inf"), -112.0)
    good = _point(33.001, -112.0, p_max=0.6)
    path = _detections_file(tmp_path, [bad, good])
    fg = _detection_layers(path)
    assert fg is not None
    assert len(fg._children) == 1   # only the good feature rendered


def test_detection_layer_filters_non_point_features_down_to_non_empty(tmp_path):
    """Complement to the all-non-Point -> None case already covered: a
    FeatureCollection mixing a Point with a non-Point geometry must keep the
    Point and drop the other, ending up with a real (non-empty) layer."""
    from zanjerobot.stages.integration import _detection_layers
    point = _point(33.0, -112.0)
    polygon = {"type": "Feature",
               "geometry": {"type": "Polygon",
                            "coordinates": [[[0, 0], [0, 1], [1, 1], [0, 0]]]},
               "properties": {}}
    path = _detections_file(tmp_path, [point, polygon])
    fg = _detection_layers(path)
    assert fg is not None
    assert len(fg._children) == 1


# ---------------------------------------------------------------------------
# Excluded-band layer on the labeling map
# ---------------------------------------------------------------------------

def _bands_over(ds_results, lo, hi):
    import pandas as pd
    from zanjerobot.core.excluded_bands import ExcludedBands
    lat, lon = ds_results["latitude"], ds_results["longitude"]
    times = pd.date_range("2026-07-07T20:00:00Z", periods=len(lat), freq="s")
    epoch = pd.DatetimeIndex(times).astype("int64").to_numpy() / 1e9
    return ExcludedBands.from_times(epoch, [(str(times[lo]), str(times[hi - 1]))],
                                    lat, lon)


def test_map_shades_excluded_stretches_as_a_named_layer(tmp_path):
    out = tmp_path / "04_integration"; out.mkdir(parents=True)
    ds_results = _min_ds_results()
    path = _build_folium_map(ds_results, None, out, PipelineConfig(),
                             excluded_bands=_bands_over(ds_results, 0, 10))
    html = Path(path).read_text()
    assert "Excluded from sediment analysis" in html


def test_map_without_excluded_bands_has_no_such_layer(tmp_path):
    out = tmp_path / "04_integration"; out.mkdir(parents=True)
    path = _build_folium_map(_min_ds_results(), None, out, PipelineConfig())
    assert "Excluded from sediment analysis" not in Path(path).read_text()


def test_run_integration_forwards_excluded_bands_to_the_map(tmp_path):
    from zanjerobot.stages.integration import run_integration
    ds_results = _min_ds_results()
    ds_results["obstruction_geojson"] = None
    res = run_integration(ds_results, None, tmp_path, PipelineConfig(),
                          excluded_bands=_bands_over(ds_results, 0, 10))
    assert "Excluded from sediment analysis" in Path(res["map_html"]).read_text()


# ---------------------------------------------------------------------------
# Embedded overlay must stay inside the browser's per-image decode limit
# ---------------------------------------------------------------------------
# newsite_reach1_0707 stitched its z20 pyramid into ONE 29,184 x 22,272 PNG =
# 650 MP (~2.6 GB decoded RGBA). Chrome/Firefox refuse that and render a broken
# image box; every other layer loaded fine. newsite_reach2_tile3_0707 at 126.8 MP still
# worked, so the cliff sits between. Dropping a zoom level would fix the size but
# cost resolution the labelers need: z20 is 12.4 cm/px, z18 only 49.8 cm/px, which
# shrinks a 1 m object's shadow to ~2 px. So keep native resolution and SPLIT.

def _fake_pyramid(tiles_dir, z, nx, ny, tile_px=256):
    """A z-level pyramid of nx x ny solid tiles."""
    from PIL import Image
    d = tiles_dir / str(z)
    for tx in range(100, 100 + nx):
        (d / str(tx)).mkdir(parents=True, exist_ok=True)
        for ty in range(200, 200 + ny):
            Image.new("RGBA", (tile_px, tile_px), (10, 20, 30, 255)).save(
                d / str(tx) / f"{ty}.png")
    return d


def _decode(data_uri):
    import base64, struct
    raw = base64.b64decode(data_uri.split(",", 1)[1])
    return struct.unpack(">II", raw[16:24])          # (width, height) from IHDR


def test_a_small_pyramid_still_embeds_as_one_image(tmp_path):
    from zanjerobot.stages.integration import _embedded_sidescan_overlays
    _fake_pyramid(tmp_path, 20, 2, 2)
    chunks = _embedded_sidescan_overlays(tmp_path, 20, max_pixels=64_000_000)
    assert len(chunks) == 1
    assert _decode(chunks[0][0]) == (512, 512)


def test_an_oversized_pyramid_is_split_into_several_images(tmp_path):
    from zanjerobot.stages.integration import _embedded_sidescan_overlays
    _fake_pyramid(tmp_path, 20, 8, 8)                       # 2048 x 2048 = 4.2 MP
    chunks = _embedded_sidescan_overlays(tmp_path, 20, max_pixels=1_000_000)
    assert len(chunks) > 1
    for uri, _ in chunks:
        w, h = _decode(uri)
        assert w * h <= 1_000_000, f"chunk {w}x{h} exceeds the cap"


def test_split_chunks_tile_the_full_extent_without_gaps_or_overlap(tmp_path):
    """The union of the pieces must cover exactly what one image would have."""
    from zanjerobot.stages.integration import _embedded_sidescan_overlays
    _fake_pyramid(tmp_path, 20, 8, 8)
    whole = _embedded_sidescan_overlays(tmp_path, 20, max_pixels=10**9)
    parts = _embedded_sidescan_overlays(tmp_path, 20, max_pixels=1_000_000)
    (ws, ww), (wn, we) = whole[0][1]
    south = min(b[0][0] for _, b in parts); west = min(b[0][1] for _, b in parts)
    north = max(b[1][0] for _, b in parts); east = max(b[1][1] for _, b in parts)
    assert (south, west, north, east) == pytest.approx((ws, ww, wn, we), abs=1e-9)
    # pixel area is conserved: no chunk dropped, none double-counted
    assert sum(_decode(u)[0] * _decode(u)[1] for u, _ in parts) == \
           _decode(whole[0][0])[0] * _decode(whole[0][0])[1]


def test_missing_zoom_level_yields_no_chunks(tmp_path):
    from zanjerobot.stages.integration import _embedded_sidescan_overlays
    assert _embedded_sidescan_overlays(tmp_path, 20, max_pixels=10**9) == []
    assert _embedded_sidescan_overlays(None, None) == []


def test_map_shows_one_sidescan_entry_even_when_split(tmp_path):
    """Several <img> overlays, but still a single toggle in the layer control."""
    out = tmp_path / "04_integration"; out.mkdir(parents=True)
    tiles = out / "sidescan_tiles"
    _fake_pyramid(tiles, 18, 8, 8)
    ss = {"sidescan_overlay": {"tiles_dir": str(tiles), "min_zoom": 16, "max_zoom": 18,
                               "bounds": [[33.5, -111.8], [33.501, -111.799]]},
          "edges_geojson": None, "centerline_latlon": None}
    import zanjerobot.stages.integration as integ
    orig = integ.MAX_EMBED_PIXELS
    integ.MAX_EMBED_PIXELS = 1_000_000               # force a split
    try:
        path = _build_folium_map(_min_ds_results(), ss, out, PipelineConfig())
    finally:
        integ.MAX_EMBED_PIXELS = orig
    html = Path(path).read_text()
    assert html.count('"Sidescan imagery"') == 1     # one layer-control entry
    assert html.count("data:image/png;base64") > 1   # but several images


# ---------------------------------------------------------------------------
# map_render — rebuilding a run's canal_map.html from what is already on disk,
# so a run that gained 05_objects/detections.geojson after its map was rendered
# can pick the "Detected objects" layer up without re-ingesting the .sl3 or
# re-running sidescan (both of which cost minutes and gigabytes).
# ---------------------------------------------------------------------------

def _zone(start_lat=33.5, start_lon=-111.8, mean_m=0.066, max_m=0.084):
    return {"start_distance_m": 248.5, "end_distance_m": 251.1, "length_m": 2.6,
            "max_offset_m": max_m, "mean_offset_m": mean_m, "direction": "shallowing",
            "start_lat": start_lat, "start_lon": start_lon,
            "end_lat": start_lat + 1e-5, "end_lon": start_lon + 1e-5,
            "detection_mode": "single-run", "severity": "minor"}


def _synthetic_run(root, *, zones=None, summary=True, sidescan=True, detections=False,
                   n=20):
    """A results dir holding only the ARTIFACTS a finished run leaves behind."""
    import json
    import pandas as pd
    run = Path(root) / "newsite_fake_0707"
    ds = run / "02_downscan"; ds.mkdir(parents=True)
    lat = np.linspace(33.5, 33.501, n)
    lon = np.linspace(-111.8, -111.799, n)
    pd.DataFrame({"distance_m": np.linspace(0, 100, n),
                  "depth_m": np.linspace(1.0, 2.0, n),
                  "latitude": lat, "longitude": lon}).to_csv(
        ds / "depth_cleaned.csv", index=False)

    zones = [_zone()] if zones is None else zones
    (ds / "obstruction_zones.geojson").write_text(json.dumps({
        "type": "FeatureCollection",
        "features": [{"type": "Feature",
                      "geometry": {"type": "LineString",
                                   "coordinates": [[z["start_lon"], z["start_lat"]],
                                                   [z["end_lon"], z["end_lat"]]]},
                      "properties": {"zone_id": i,
                                     "start_distance_m": z["start_distance_m"],
                                     "end_distance_m": z["end_distance_m"],
                                     "length_m": z["length_m"],
                                     "mean_offset_cm": round(z["mean_offset_m"] * 100, 1),
                                     "max_offset_cm": round(z["max_offset_m"] * 100, 1),
                                     "direction": z["direction"],
                                     "severity": z["severity"],
                                     "detection_mode": z["detection_mode"]}}
                     for i, z in enumerate(zones)]}))

    integ = run / "04_integration"; integ.mkdir(parents=True)
    if summary:
        (integ / "summary.json").write_text(json.dumps(
            {"total_survey_length_m": 100.0, "n_obstruction_zones": len(zones),
             "zones": zones}))

    if sidescan:
        ss = run / "03_sidescan"; ss.mkdir(parents=True)
        _write_tile(ss / "sidescan_tiles", 18, 100, 200)
        (ss / "obstruction_edges.geojson").write_text(
            json.dumps({"type": "FeatureCollection", "features": []}))
        np.savez(ss / "sidescan_pings.npz", lat=lat, lon=lon)
        (ss / "excluded_bands.json").write_text(json.dumps(
            {"ping_ranges": [], "time_ranges": [], "spec": [], "bands_m": []}))

    if detections:
        _detections_file(run, [_point(33.5005, -111.7995)])
    return run


def test_results_from_run_dir_rebuilds_the_track_and_zones(tmp_path):
    """The depth track and obstruction zones come back off disk in the shapes
    _build_folium_map consumes — offsets in METRES (the map multiplies by 100
    for the popup), lat/lon as arrays."""
    from zanjerobot.stages.map_render import results_from_run_dir
    run = _synthetic_run(tmp_path)
    ds, ss, bands = results_from_run_dir(run)
    assert len(ds["latitude"]) == 20
    assert ds["depth_clean"][0] == pytest.approx(1.0)
    assert ds["distance"][-1] == pytest.approx(100.0)
    assert ds["bridge_mask"] is None
    assert len(ds["obstruction_zones"]) == 1
    z = ds["obstruction_zones"][0]
    assert z["mean_offset_m"] == pytest.approx(0.066)
    assert z["severity"] == "minor" and z["start_lat"] == pytest.approx(33.5)


def test_results_from_run_dir_falls_back_to_the_zone_geojson(tmp_path):
    """Without summary.json the zones must still come back, rebuilt from the
    geojson — whose offsets are stored in CENTIMETRES and whose endpoints live
    in the geometry, not the properties. Getting either wrong silently scales
    every zone popup by 100x."""
    from zanjerobot.stages.map_render import results_from_run_dir
    run = _synthetic_run(tmp_path, summary=False)
    ds, _, _ = results_from_run_dir(run)
    z = ds["obstruction_zones"][0]
    assert z["mean_offset_m"] == pytest.approx(0.066, abs=1e-3)
    assert z["max_offset_m"] == pytest.approx(0.084, abs=1e-3)
    assert z["start_lat"] == pytest.approx(33.5)
    assert z["end_lon"] == pytest.approx(-111.8 + 1e-5)


def test_results_from_run_dir_resolves_the_sidescan_overlay(tmp_path):
    from zanjerobot.stages.map_render import results_from_run_dir
    run = _synthetic_run(tmp_path)
    _, ss, bands = results_from_run_dir(run)
    assert ss["sidescan_overlay"]["max_zoom"] == 18
    assert ss["sidescan_overlay"]["min_zoom"] == 18
    assert Path(ss["sidescan_overlay"]["tiles_dir"]).name == "sidescan_tiles"
    assert ss["edges_geojson"] is not None
    assert bool(bands) is False          # nothing excluded in this run


def test_results_from_run_dir_handles_a_downscan_only_run(tmp_path):
    from zanjerobot.stages.map_render import results_from_run_dir
    run = _synthetic_run(tmp_path, sidescan=False)
    ds, ss, bands = results_from_run_dir(run)
    assert ss is None and bands is None
    assert len(ds["latitude"]) == 20


def test_results_from_run_dir_rejects_a_run_with_no_downscan_csv(tmp_path):
    from zanjerobot.stages.map_render import results_from_run_dir
    run = tmp_path / "empty"; (run / "02_downscan").mkdir(parents=True)
    with pytest.raises(FileNotFoundError, match="depth_cleaned.csv"):
        results_from_run_dir(run)


def test_render_map_picks_up_detections_without_rewriting_the_summary(tmp_path):
    """The whole point: a run whose map predates its detections gets the layer,
    and the summary artifacts are NOT touched — re-rendering a map must not
    silently restate the sediment numbers from a partial reconstruction."""
    from zanjerobot.stages.map_render import render_map
    run = _synthetic_run(tmp_path, detections=True)
    summary = run / "04_integration" / "summary.json"
    before = summary.read_text()
    (run / "04_integration" / "summary.csv").write_text("sentinel\n")

    path = render_map(run, PipelineConfig())

    html = Path(path).read_text(encoding="utf-8")
    assert "Detected objects" in html
    assert "Depth track (downscan)" in html
    assert "Sidescan imagery" in html
    assert summary.read_text() == before
    assert (run / "04_integration" / "summary.csv").read_text() == "sentinel\n"


def test_render_map_on_a_run_without_detections_has_no_such_layer(tmp_path):
    from zanjerobot.stages.map_render import render_map
    run = _synthetic_run(tmp_path, detections=False)
    html = Path(render_map(run, PipelineConfig())).read_text(encoding="utf-8")
    assert "Detected objects" not in html
    assert "Depth track (downscan)" in html
