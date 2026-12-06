import base64
import json
import logging
import math
from pathlib import Path

import numpy as np
import folium
from folium.plugins import Draw

from zanjerobot.config import PipelineConfig
from zanjerobot.core.plotting import COLORS, DPI, save_figure

logger = logging.getLogger(__name__)

ESRI_WORLD_IMAGERY = (
    "https://server.arcgisonline.com/ArcGIS/rest/services/"
    "World_Imagery/MapServer/tile/{z}/{y}/{x}"
)


#: Pixel cap for ONE embedded overlay image. newsite_reach1_0707 stitched its z20
#: pyramid into a single 29,184 x 22,272 PNG (650 MP, ~2.6 GB decoded RGBA); the
#: browser refused to decode it and drew a broken-image box while every other layer
#: rendered. 126.8 MP (newsite_reach2_tile3_0707) still worked, so the cliff is between —
#: 64 MP leaves headroom on every browser the three annotators might use.
MAX_EMBED_PIXELS = 64_000_000


def _embedded_sidescan_overlays(tiles_dir, max_zoom, max_pixels=None):
    """Stitch the max-zoom sidescan pyramid into inline base64 PNG(s) + bounds.

    Returns a list of ``(data_uri, bounds)`` — usually one entry, but SPLIT into a
    grid of pieces when a single image would exceed ``max_pixels``. Native tile
    resolution is preserved either way: dropping to a coarser zoom would shrink the
    file too, but z20 is ~12 cm/px against z18's ~50 cm/px, and a 1 m object's
    shadow has to survive as more than a couple of pixels for anyone to label it.

    Splitting keeps every piece inside the browser's per-image decode limit, and
    lets it rasterise and evict them independently instead of demanding one
    contiguous multi-GB surface. All pieces go into a single FeatureGroup, so the
    layer control still shows one "Sidescan imagery" toggle.

    The point of inlining at all: the tiled ``sidescan_tiles/`` TileLayer references
    its PNGs by a RELATIVE path, which only resolves when ``canal_map.html`` is
    opened as a real file. Embedded later as a ``data:text/html;base64,...`` iframe
    (report_bundle.html) that page has no base path, so the tile URLs can never
    resolve — the layer toggles but nothing draws. A data: URI has no such
    dependency and works in both contexts.

    ``(tiles_dir, max_zoom)`` falsy, or that zoom level empty -> ``[]``.
    """
    if not tiles_dir or max_zoom is None:
        return []
    import io
    from PIL import Image
    from zanjerobot.core.tiles import TILE_PX, global_pixel_to_lonlat
    zdir = Path(tiles_dir) / str(int(max_zoom))
    tile_paths = list(zdir.glob("*/*.png")) if zdir.is_dir() else []
    if not tile_paths:
        return []
    cap = int(max_pixels if max_pixels is not None else MAX_EMBED_PIXELS)

    by_xy = {(int(p.parent.name), int(p.stem)): p for p in tile_paths}
    xs = [x for x, _ in by_xy]
    ys = [y for _, y in by_xy]
    x0, x1 = min(xs), max(xs)
    y0, y1 = min(ys), max(ys)

    # Largest square block of tiles whose stitched pixels fit the cap; at least 1x1
    # so a pathologically small cap still produces (oversized) single-tile pieces
    # rather than an empty map.
    block = max(1, int((cap ** 0.5) // TILE_PX))

    chunks = []
    for bx in range(x0, x1 + 1, block):
        for by in range(y0, y1 + 1, block):
            bx1 = min(bx + block - 1, x1)
            by1 = min(by + block - 1, y1)
            members = [(x, y) for (x, y) in by_xy
                       if bx <= x <= bx1 and by <= y <= by1]
            if not members:
                continue
            canvas = Image.new("RGBA", ((bx1 - bx + 1) * TILE_PX,
                                        (by1 - by + 1) * TILE_PX), (0, 0, 0, 0))
            for x, y in members:
                canvas.paste(Image.open(by_xy[(x, y)]),
                             ((x - bx) * TILE_PX, (y - by) * TILE_PX))
            lon_w, lat_n = global_pixel_to_lonlat(bx * TILE_PX, by * TILE_PX,
                                                  int(max_zoom))
            lon_e, lat_s = global_pixel_to_lonlat((bx1 + 1) * TILE_PX,
                                                  (by1 + 1) * TILE_PX, int(max_zoom))
            buf = io.BytesIO()
            canvas.save(buf, format="PNG")
            chunks.append(("data:image/png;base64,"
                           + base64.b64encode(buf.getvalue()).decode(),
                           [[float(lat_s), float(lon_w)],
                            [float(lat_n), float(lon_e)]]))
    return chunks


_LABEL_COLORS = {"object": "#d62728", "background": "#2ca02c"}   # red / green


def _label_layers(labels_path, group):
    """FeatureGroup rendering one run's {object,background} label polygons, or
    None if there's no store yet or the group has nothing. Object = red,
    background = green (matches the report's "results of the labels" section)."""
    if not labels_path or not group:
        return None
    from zanjerobot.core.labels import label_features_for_group
    feats = label_features_for_group(labels_path, group)
    if not feats:
        return None
    fg = folium.FeatureGroup(name="Object/Background labels")
    for feat in feats:
        cls = (feat.get("properties") or {}).get("class", "background")
        color = _LABEL_COLORS.get(cls, "gray")
        # Light fill + thin border so the sidescan imagery reads through the label
        # regions (they mark objects/background ON the imagery, not hide it).
        folium.GeoJson(
            feat, style_function=lambda _f, c=color: {
                "color": c, "weight": 1, "fillColor": c, "fillOpacity": 0.15},
            tooltip=cls,
        ).add_to(fg)
    return fg


def _safe_float(value, default=0.0):
    """Coerce ``value`` to a FINITE float, or ``default`` when it's missing,
    non-numeric, or NaN/Inf.

    ``json.loads`` happily parses the bare tokens ``NaN``/``Infinity`` (a
    Python extension to the JSON spec), so a detections file can contain a
    non-finite number without ever failing to parse. ``float(nan)`` then
    passes silently through an ordinary ``try/except (TypeError, ValueError)``
    guard — the exception it's meant to catch never fires. Left unchecked, a
    NaN ``p_max`` produces a NaN marker radius, which Folium serialises as the
    bare JS token ``NaN``; Leaflet can't draw that, so the marker vanishes
    with no error anywhere. Every numeric property from this untrusted file
    is routed through here so that failure mode can't recur silently.
    """
    try:
        f = float(value)
    except (TypeError, ValueError):
        return default
    return f if math.isfinite(f) else default


def _safe_int(value, default=0):
    """Like :func:`_safe_float` but for integer properties (``n_windows``)."""
    f = _safe_float(value, None)
    return default if f is None else int(f)


def _detection_layers(detections_path):
    """FeatureGroup of detected-object markers, or None when there is no detections
    file / it holds no points. Mirrors :func:`_label_layers`.

    Markers scale with ``p_max`` so a confident detection reads at a glance. These are
    OBJECTS — sediment is the downscan pipeline's job and never appears here.

    This is the newest, least essential layer on the map, reading a file this
    module already treats as untrusted (corrupt/absent/empty are handled
    above) — so a single malformed FEATURE (bad coordinates, unparseable
    properties) must not take down the whole map build the way an uncaught
    exception here would. Each feature is rendered inside its own try/except:
    a bad record is logged and skipped, the rest of the run's detections
    still show up.
    """
    if not detections_path:
        return None
    path = Path(detections_path)
    if not path.exists():
        return None
    try:
        with open(path) as f:
            gj = json.load(f)
    except (OSError, json.JSONDecodeError):
        logger.warning("  could not read detections %s — skipping the layer", path)
        return None
    if not isinstance(gj, dict):
        logger.warning("  detections %s is not a FeatureCollection object — skipping "
                       "the layer", path)
        return None
    feats = [f for f in gj.get("features", [])
             if (f.get("geometry") or {}).get("type") == "Point"]
    if not feats:
        return None
    fg = folium.FeatureGroup(name="Detected objects")
    for feat in feats:
        try:
            lon_raw, lat_raw = feat["geometry"]["coordinates"][:2]
            # Apply the SAME finite check to the geometry that every property
            # below it already gets: plain float() does not raise on inf/-inf
            # (and folium's own NaN guard on `location` cannot be relied on for
            # Infinity — verified empirically), so an untrusted coordinate can
            # sail through to CircleMarker and create an unrenderable marker
            # with no error anywhere. _safe_float(..., default=None) makes a
            # non-finite/unparsable coordinate an explicit skip instead.
            lat, lon = _safe_float(lat_raw, None), _safe_float(lon_raw, None)
            if lat is None or lon is None:
                raise ValueError(
                    f"non-finite or unparsable coordinates: {feat['geometry']['coordinates']}")
            pr = feat.get("properties") or {}
            p_max        = _safe_float(pr.get("p_max"), 0.0)
            p_mean       = _safe_float(pr.get("p_mean"), 0.0)
            n_windows    = _safe_int(pr.get("n_windows"), 0)
            side         = pr.get("side", "?")
            s_along      = _safe_float(pr.get("s_along"), float("nan"))
            ground_range = _safe_float(pr.get("ground_range"), float("nan"))
            popup = ("<b>Detected object</b><br>"
                     f"p_max {p_max:.2f} &middot; p_mean {p_mean:.2f}<br>"
                     f"{n_windows} window(s), {side}<br>"
                     f"s_along {s_along:.1f} m &middot; "
                     f"ground range {ground_range:.1f} m")
            folium.CircleMarker(
                location=[lat, lon],
                radius=4.0 + 8.0 * min(max(p_max, 0.0), 1.0),
                color="#ff7f0e", weight=2, fill=True, fill_color="#ff7f0e", fill_opacity=0.45,
                popup=folium.Popup(popup, max_width=280),
                tooltip=f"p={p_max:.2f}",
            ).add_to(fg)
        except Exception as exc:   # noqa: BLE001 — one bad record must not sink the map
            logger.warning("  skipping a malformed detection feature: %s", exc)
            continue
    return fg if fg._children else None


def _detection_layer_for_run(out_dir):
    """The run's detections layer, resolved from ``<run>/05_objects/detections.geojson``.

    Resolved from the run directory rather than passed in, exactly like
    :func:`_resolve_trim_centerline`, so re-rendering the map after `detect-objects`
    picks the markers up with no caller change. ``out_dir`` is ``04_integration``.
    """
    return _detection_layers(Path(out_dir).parent / "05_objects" / "detections.geojson")


def _resolve_trim_centerline(out_dir, config):
    """Resolve the USER centerline + half-width the trim used → ``(poly_lat,
    poly_lon, W)`` or None. Source precedence:

    1. the run's persisted ``03_sidescan/canal_trim.json`` — the exact user-drawn
       centerline + W the trim used, saved by run_sidescan (matches by construction);
    2. else ``config``'s ``canal_centerline_geojson`` + ``canal_trim_half_width_m``.

    ``out_dir`` is the ``04_integration`` directory (the run dir is its parent)."""
    from zanjerobot.core.canal_trim import load_canal_trim_meta
    meta = load_canal_trim_meta(Path(out_dir).parent)
    if meta is not None:
        return (np.asarray(meta["centerline_lat"], float),
                np.asarray(meta["centerline_lon"], float), float(meta["half_width_m"]))
    geojson = config.sidescan.canal_centerline_geojson
    if geojson and Path(geojson).exists():
        from zanjerobot.core.canal_frame import load_centerline_geojson
        poly = load_centerline_geojson(geojson)
        if poly is not None:
            return poly[0], poly[1], config.sidescan.canal_trim_half_width_m
    return None


def _canal_band_layers(poly_lat, poly_lon, half_width_m):
    """FeatureGroup with the ±W wall band (two dashed orange lines), or None.

    The walls are the centerline offset perpendicular by ±W per segment
    (``frame.unproject(s, ±W)``); the actual per-ping trim clips at nearest-segment
    (capsule) distance ≤ W. The two agree along straight reaches but diverge at
    bends (perpendicular offsets miter the corners; the capsule rounds them), so a
    small band-vs-image gap at a bend is expected, not a bug. The centerline itself
    is drawn by the separate "Canal centerline" layer (same resolved source)."""
    from zanjerobot.core.canal_frame import CenterlineFrame
    poly_lat = np.asarray(poly_lat, float)
    poly_lon = np.asarray(poly_lon, float)
    if poly_lat.size < 2:
        return None
    frame = CenterlineFrame(poly_lat, poly_lon,
                            float(np.mean(poly_lat)), float(np.mean(poly_lon)))
    s, _ = frame.project(poly_lat, poly_lon)
    s_grid = np.linspace(float(np.min(s)), float(np.max(s)), 100)
    fg = folium.FeatureGroup(name="Canal trim (±W)", show=False)   # QC layer, toggle on to check
    for sign, color in ((+1, "orange"), (-1, "orange")):
        blat, blon = frame.unproject(s_grid, np.full_like(s_grid, sign * half_width_m))
        folium.PolyLine([[float(la), float(lo)] for la, lo in zip(blat, blon)],
                        color=color, weight=2, opacity=0.8, dash_array="5").add_to(fg)
    return fg


def _excluded_band_layer(excluded_bands):
    """FeatureGroup shading the stretches EXCLUDEd from sediment detection, or None.

    Shown by default: its whole job is to be visible while you draw labels, so the
    imagery it sits on is a deliberate choice rather than an unmarked one. The
    sidescan underneath is untouched — those bands are dropped from the DEPTH
    analysis, not from the mosaic.
    """
    if not excluded_bands:
        return None
    segs = excluded_bands.segments()
    if not segs:
        return None
    fg = folium.FeatureGroup(name="Excluded from sediment analysis")
    for seg_lat, seg_lon in segs:
        folium.PolyLine([[float(la), float(lo)] for la, lo in zip(seg_lat, seg_lon)],
                        color="#d62728", weight=9, opacity=0.35).add_to(fg)
    return fg


def _canal_band_layer_for_run(out_dir, config):
    """The ±W wall band for a run, from the resolved trim centerline, or None."""
    trim = _resolve_trim_centerline(out_dir, config)
    if trim is None:
        return None
    return _canal_band_layers(trim[0], trim[1], trim[2])


def run_integration(
    downscan_results: dict,
    sidescan_results: dict | None,
    output_dir: str | Path,
    config: PipelineConfig,
    labels_path: str | Path | None = None,
    label_group: str | None = None,
    excluded_bands=None,
) -> dict:
    """Stage 4: Integration and mapping.

    ``labels_path`` (the accumulating label store) + ``label_group`` are optional;
    when both are given, the map gets a toggleable "Object/Background labels"
    layer for that group's drawn regions (red=object, green=background). Cheap
    to call again later (e.g. from a report cell) once labels exist — it only
    re-renders the HTML, it does not re-run sidescan/downscan.
    """
    out = Path(output_dir) / "04_integration"
    out.mkdir(parents=True, exist_ok=True)

    map_path = _build_folium_map(downscan_results, sidescan_results, out, config,
                                 labels_path=labels_path, label_group=label_group,
                                 excluded_bands=excluded_bands)
    summary  = _build_summary(downscan_results, sidescan_results, config)

    summary_json = out / "summary.json"
    with open(summary_json, "w") as f:
        json.dump(summary, f, indent=2)

    import pandas as pd
    zones = summary.pop("zones")
    pd.DataFrame(zones).to_csv(out / "summary.csv", index=False)
    summary["zones"] = zones

    if sidescan_results is not None:
        _plot_cross_sensor(downscan_results, sidescan_results, out, config)

    return {"map_html": map_path, "summary": summary}


# ---------------------------------------------------------------------------
# Folium map
# ---------------------------------------------------------------------------

def _depth_to_hex(norm_val: float) -> str:
    """Map a normalised depth (0=shallow, 1=deep) to a hex colour string."""
    # shallow = red (#d62728), deep = blue (#1f77b4) — interpolate in RGB
    r = int(0xd6 + (0x1f - 0xd6) * norm_val)
    g = int(0x27 + (0x77 - 0x27) * norm_val)
    b = int(0x28 + (0xb4 - 0x28) * norm_val)
    return f"#{r:02x}{g:02x}{b:02x}"


def _build_folium_map(ds_results, ss_results, out_dir, config,
                      labels_path=None, label_group=None,
                      excluded_bands=None) -> Path:
    """Build an interactive Leaflet map with OpenStreetMap basemap."""
    lat    = ds_results["latitude"]
    lon    = ds_results["longitude"]
    depth  = ds_results["depth_clean"]
    dist   = ds_results["distance"]
    zones  = ds_results["obstruction_zones"]
    # Interpolated bridge points across an --exclude seam or GPS dropout aren't
    # real survey positions — leave a true gap on the map rather than a fake line.
    bridge = ds_results.get("bridge_mask")
    # Despiked dropouts: the depth there is a straight line drawn by clean_depth, not a
    # reading. Leave the depth track gapped and mark the span in its own layer.
    noread = ds_results.get("no_reading_mask")

    center = [float(np.median(lat)), float(np.median(lon))]
    # Use an OpenStreetMap basemap so the track has geographic context. (Earlier
    # versions used tiles=None to "avoid stalling the browser", but the real
    # cause of the stall was a 100+ MB inlined edge layer, fixed below — OSM
    # tiles load fine.)
    # max_zoom well past the tiles' native level (19) so you can zoom right in on the
    # sidescan overlay; the basemap tiles upscale (get softer) past ~19 but the map
    # keeps zooming instead of stopping.
    m = folium.Map(location=center, zoom_start=16, tiles=None, max_zoom=24)
    folium.TileLayer(
        tiles="OpenStreetMap", name="OpenStreetMap",
        max_zoom=24, max_native_zoom=19, control=True,
    ).add_to(m)
    folium.TileLayer(
        tiles=ESRI_WORLD_IMAGERY, attr="Esri World Imagery",
        name="Satellite (Esri)", overlay=False, control=True,
        max_zoom=24, max_native_zoom=19,
    ).add_to(m)

    # GPS track coloured by depth — a downscan concern, and (dense + opaque) the
    # worst occluder of the sidescan overlay. Put it in its own toggleable layer
    # that is OFF by default when a sidescan overlay exists (so the map opens on
    # the sidescan imagery, not a curtain of dots); ON by default otherwise (a
    # downscan-only map has nothing else to show).
    has_sidescan = bool(ss_results and ss_results.get("sidescan_overlay"))
    depth_fg = folium.FeatureGroup(name="Depth track (downscan)", show=not has_sidescan)
    depth_norm = (depth - depth.min()) / (depth.max() - depth.min() + 1e-9)
    step = max(1, len(lat) // 500)
    for i in range(0, len(lat), step):
        if bridge is not None and bridge[i]:
            continue  # interpolated across a portage/dropout — show a gap, not a line
        if noread is not None and noread[i]:
            continue  # filled across a sonar dropout — no reading to colour
        color = _depth_to_hex(float(depth_norm[i]))
        folium.CircleMarker(
            [float(lat[i]), float(lon[i])],
            radius=3,
            color=color,
            fill=True,
            fill_opacity=0.8,
            weight=0,
            popup=f"Dist: {dist[i]:.0f} m · Depth: {depth[i]:.2f} m",
        ).add_to(depth_fg)
    depth_fg.add_to(m)

    if noread is not None and np.any(noread):
        from zanjerobot.core.signal import mask_runs
        nr_fg = folium.FeatureGroup(name="No depth reading (sonar dropout)")
        for a, b in mask_runs(noread):
            b = min(b + 1, len(lat) - 1)
            pts = [[float(lat[j]), float(lon[j])] for j in range(a, b + 1)]
            folium.PolyLine(
                pts, color="#7f8c8d", weight=6, opacity=0.9, dash_array="6,6",
                popup=folium.Popup(
                    f"<b>No depth reading</b><br>{dist[a]:.0f} to {dist[b]:.0f} m<br>"
                    f"Sonar dropout; excluded from sediment detection", max_width=240),
            ).add_to(nr_fg)
        nr_fg.add_to(m)

    # Fit the view to the surveyed track
    m.fit_bounds([[float(lat.min()), float(lon.min())],
                  [float(lat.max()), float(lon.max())]])

    # Obstruction zones as highlighted polylines, in their own toggleable layer.
    sev_color  = {"significant": "red", "moderate": "orange", "minor": "yellow"}

    shallow_fg = folium.FeatureGroup(name="Shallowing zones")
    for z in zones:
        color  = sev_color.get(z.get("severity", ""), "gray")
        coords = [[z["start_lat"], z["start_lon"]], [z["end_lat"], z["end_lon"]]]
        popup  = folium.Popup(
            f"<b>Shallowing zone</b><br>"
            f"Length: {z['length_m']:.0f} m<br>"
            f"Mean offset: {z['mean_offset_m']*100:.1f} cm<br>"
            f"Max offset:  {z['max_offset_m']*100:.1f} cm<br>"
            f"Severity: {z.get('severity','?')}<br>"
            f"Mode: {z.get('detection_mode','?')}",
            max_width=260,
        )
        folium.PolyLine(coords, color=color, weight=6, opacity=0.85,
                        popup=popup).add_to(shallow_fg)
    shallow_fg.add_to(m)

    # Sidescan edge overlay — decimated to keep HTML size manageable.
    # Raw edge GeoJSON can contain 800k+ features; inlining all of them
    # produces a >100 MB HTML file that hangs the browser on a blank page.
    if ss_results and ss_results.get("edges_geojson"):
        edge_layer = _decimated_edge_layer(Path(ss_results["edges_geojson"]))
        if edge_layer is not None:
            edge_layer.add_to(m)

    # Sidescan imagery as a self-contained inline base64 image, stitched from the
    # max-zoom tile pyramid at native resolution. A single data: URI (not a
    # relative-path XYZ TileLayer) so it renders identically whether canal_map.html
    # is opened directly OR embedded elsewhere (report_bundle.html) — a relative
    # tile URL can't resolve once the HTML is embedded, so that older tiled layer
    # was dead weight and is gone.
    overlay = ss_results.get("sidescan_overlay") if ss_results else None
    if overlay:
        chunks = _embedded_sidescan_overlays(
            overlay.get("tiles_dir"), overlay.get("max_zoom"))
        if chunks:
            # One FeatureGroup holding every piece, so a split image is still a
            # single toggle in the layer control.
            fg = folium.FeatureGroup(name="Sidescan imagery")
            for data_uri, img_bounds in chunks:
                folium.raster_layers.ImageOverlay(
                    data_uri, bounds=img_bounds, opacity=0.85,
                ).add_to(fg)
            fg.add_to(m)

    # Canal centerline — the SAME user-drawn line the trim used (persisted →
    # config), so it lies down the middle of the trimmed ribbon. QC/reference
    # line, off by default (a thick line buries the ribbon).
    trim = _resolve_trim_centerline(out_dir, config)
    if trim is not None:
        poly_lat, poly_lon = trim[0], trim[1]
        fg = folium.FeatureGroup(name="Canal centerline", show=False)
        folium.PolyLine(
            [[float(la), float(lo)] for la, lo in zip(poly_lat, poly_lon)],
            color="yellow", weight=3, opacity=0.9,
        ).add_to(fg)
        fg.add_to(m)

    # trace tool for drawing the canal centerline on the sidescan overlay (in-frame)
    if ss_results and ss_results.get("sidescan_overlay"):
        Draw(export=True, draw_options={"polyline": True, "polygon": True,
             "rectangle": True, "circle": False, "marker": False,
             "circlemarker": False}).add_to(m)
    band = _canal_band_layer_for_run(out_dir, config)
    if band is not None:
        band.add_to(m)

    excluded_layer = _excluded_band_layer(excluded_bands)
    if excluded_layer is not None:
        excluded_layer.add_to(m)

    labels_layer = _label_layers(labels_path, label_group)
    if labels_layer is not None:
        labels_layer.add_to(m)

    detections_layer = _detection_layer_for_run(out_dir)
    if detections_layer is not None:
        detections_layer.add_to(m)

    folium.LayerControl().add_to(m)

    path = out_dir / "canal_map.html"
    m.save(str(path))
    logger.info("  Map saved → %s", path)
    return path


def _decimated_edge_layer(
    geojson_path: Path,
    max_features: int = 2_000,
) -> folium.FeatureGroup | None:
    """Load edge GeoJSON and return a render-safe Folium layer.

    Subsamples LineString / Point features to max_features on a uniform stride.
    LineString boundaries (port=magenta, starboard=cyan) are drawn as PolyLines;
    legacy Point features become small CircleMarkers.
    """
    try:
        with open(geojson_path) as f:
            gj = json.load(f)
    except (OSError, json.JSONDecodeError) as exc:
        logger.warning("  Could not load edge GeoJSON: %s", exc)
        return None

    features = gj.get("features", [])
    n_total  = len(features)
    if n_total == 0:
        return None

    stride   = max(1, n_total // max_features)
    shown    = features[::stride]
    group    = folium.FeatureGroup(
        name=f"Obstruction edges ({len(shown)} of {n_total} shown)"
    )

    for feat in shown:
        geom  = feat.get("geometry", {})
        props = feat.get("properties", {})
        gtype = geom.get("type")

        if gtype == "LineString":
            coords = [[c[1], c[0]] for c in geom["coordinates"]]  # lon,lat → lat,lon
            side   = props.get("side", "")
            color  = "cyan" if side == "starboard" else "magenta"
            folium.PolyLine(coords, color=color, weight=2, opacity=0.7).add_to(group)

        elif gtype == "Point":
            lat_p = geom["coordinates"][1]
            lon_p = geom["coordinates"][0]
            folium.CircleMarker(
                [lat_p, lon_p], radius=1.5, color="cyan",
                fill=True, fill_opacity=0.7, weight=0,
            ).add_to(group)

    logger.info("  Edge layer: %d of %d features rendered", len(shown), n_total)
    return group


# ---------------------------------------------------------------------------
# Summary statistics
# ---------------------------------------------------------------------------

def _build_summary(ds_results, ss_results, config) -> dict:
    dist  = ds_results["distance"]
    zones = ds_results["obstruction_zones"]

    total_length      = float(dist[-1] - dist[0])
    obstructed_length = sum(z["length_m"] for z in zones)

    # The share of the segment affected is taken over the length that was actually
    # MEASURED: grid points bridged across a GPS seam or filled across a sonar dropout
    # carry no reading, so they belong in neither the numerator (detection already keeps
    # zones off them) nor the denominator.
    dx = float(np.median(np.diff(dist))) if len(dist) > 1 else 0.0
    unmeasured = np.zeros(len(dist), dtype=bool)
    for key in ("bridge_mask", "no_reading_mask"):
        mk = ds_results.get(key)
        if mk is not None:
            unmeasured |= np.asarray(mk, dtype=bool)
    nr = ds_results.get("no_reading_mask")
    no_reading_length = float(np.asarray(nr, dtype=bool).sum() * dx) if nr is not None else 0.0
    measured_length = max(total_length - float(unmeasured.sum() * dx), 0.0)

    sv = ds_results.get("section_summary") or {}
    return {
        "total_survey_length_m": total_length,
        "n_obstruction_zones":   len(zones),
        "obstructed_length_m":   obstructed_length,
        "obstructed_fraction":   obstructed_length / measured_length if measured_length > 0 else 0.0,
        "measured_length_m":     measured_length,
        "no_reading_length_m":   no_reading_length,
        "flagged_window_fraction": sv.get("flagged_fraction"),
        "n_flagged_windows":     sv.get("n_flagged_windows"),
        "n_windows":             sv.get("n_windows"),
        "window_m":              sv.get("window_m"),
        "zones_per_100m":        sv.get("zones_per_100m"),
        "zones":                 zones,
    }


# ---------------------------------------------------------------------------
# Cross-sensor correlation plot (Phase 8 — called when sidescan is available)
# ---------------------------------------------------------------------------

def align_backscatter(ds_dist, ss_dist, backscatter):
    """Interpolate per-ping mean backscatter onto the downscan distance axis.

    ``ds_dist`` is the downscan stage's ZERO-BASED uniform grid; ``ss_dist`` is
    the sidescan pings' reference-anchored path distance (can start tens of km
    up the axis at a site far from the reference point). Zero-base the sidescan
    axis before interpolating — without this the interp clamps to its left edge
    and the trace comes out flat. Residual imprecision remains (the downscan
    axis is zeroed after its moving-only gate / crops, the sidescan's is not),
    acceptable for this diagnostic overlay.
    """
    ss_dist = np.asarray(ss_dist, float)
    return np.interp(np.asarray(ds_dist, float), ss_dist - ss_dist[0],
                     np.asarray(backscatter, float))


def _plot_cross_sensor(ds_results, ss_results, out_dir, config):
    """Dual-axis plot: depth profile (top) + backscatter intensity (bottom)."""
    import matplotlib.pyplot as plt
    from zanjerobot.core.geometry import path_distance

    dist  = ds_results["distance"]
    depth = ds_results["depth_clean"]
    zones = ds_results["obstruction_zones"]

    ss_img   = ss_results["sidescan_corrected"]
    ping_lat = ss_results["ping_lat"]
    ping_lon = ss_results["ping_lon"]

    backscatter = np.mean(ss_img.astype(float), axis=1)
    ss_ping_dist = path_distance(
        ping_lat, ping_lon,
        ref_lat=config.reference_point.latitude,
        ref_lon=config.reference_point.longitude,
    )
    backscatter_aligned = align_backscatter(dist, ss_ping_dist, backscatter)

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 6), sharex=True)

    ax1.plot(dist, depth, color=COLORS["primary"], lw=0.8)
    ax1.invert_yaxis()
    ax1.set_ylabel("Sonar-measured depth (m)")

    ax2.plot(dist, backscatter_aligned, color=COLORS["secondary"], lw=0.5)
    ax2.set_ylabel("Mean backscatter intensity")
    ax2.set_xlabel("Distance along canal path (m)")

    for z in zones:
        for ax in (ax1, ax2):
            ax.axvspan(z["start_distance_m"], z["end_distance_m"], alpha=0.15, color="red")

    fig.tight_layout()
    save_figure(fig, str(out_dir / "cross_sensor_plot.png"), config.dpi)
