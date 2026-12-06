"""Re-render a finished run's ``canal_map.html`` from what is already on disk.

The map is normally a by-product of :func:`zanjerobot.stages.integration.run_integration`,
which takes the in-memory dicts ``run_downscan``/``run_sidescan`` returned earlier in
the same session. That is fine while a run is being processed and useless afterwards:
picking up a layer that only appeared later — ``05_objects/detections.geojson``, written
by ``detect-objects`` long after the map was rendered — would otherwise mean re-parsing
the ``.sl3`` and re-running sidescan, which costs minutes and a 0.5-1.5 GB array per run
to redraw an HTML file.

So this module reconstructs the *subset* of those dicts the map actually reads, from the
artifacts the run already left behind, and calls ``_build_folium_map`` directly.

It deliberately does NOT go through ``run_integration``. That function also rewrites
``summary.json``/``summary.csv`` and the cross-sensor plot, and the reconstruction here
is partial by design — it recovers what the MAP needs, not the full analysis state.
Letting it restate the sediment numbers from a partial reconstruction would be a silent
downgrade of the run's headline result to redraw a picture. Re-rendering a map changes
the map and nothing else.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

import numpy as np

logger = logging.getLogger(__name__)


def _zones_from_summary(summary_json: Path):
    """Zone dicts as ``_build_summary`` wrote them — the preferred source.

    ``summary.json`` round-trips the exact dicts the detector produced, offsets in
    metres and endpoints included, so nothing has to be reconstructed or rescaled.
    """
    if not summary_json.exists():
        return None
    try:
        zones = (json.loads(summary_json.read_text()) or {}).get("zones")
    except (OSError, json.JSONDecodeError):
        logger.warning("  could not read %s — falling back to the zone geojson",
                       summary_json)
        return None
    return zones if isinstance(zones, list) else None


def _zones_from_geojson(path: Path):
    """Zone dicts rebuilt from ``obstruction_zones.geojson`` — the fallback.

    Two conversions are load-bearing and easy to get silently wrong. The geojson
    stores ``mean_offset_cm``/``max_offset_cm`` in CENTIMETRES while the map's popup
    multiplies ``mean_offset_m`` by 100, so a straight copy would report every zone
    100x too deep; and the endpoints live in the LineString geometry, not in the
    properties, so ``start_lat``/``end_lon`` have to come off the coordinates.
    """
    if not path.exists():
        return []
    try:
        gj = json.loads(path.read_text())
    except (OSError, json.JSONDecodeError):
        logger.warning("  could not read %s — no obstruction zones on the map", path)
        return []
    zones = []
    for feat in (gj.get("features") or []):
        pr = feat.get("properties") or {}
        coords = ((feat.get("geometry") or {}).get("coordinates") or [])
        if len(coords) < 2:
            continue
        (s_lon, s_lat), (e_lon, e_lat) = coords[0][:2], coords[-1][:2]
        zone = {
            "start_distance_m": pr.get("start_distance_m"),
            "end_distance_m":   pr.get("end_distance_m"),
            "length_m":         float(pr.get("length_m", 0.0)),
            "mean_offset_m":    float(pr.get("mean_offset_cm", 0.0)) / 100.0,
            "max_offset_m":     float(pr.get("max_offset_cm", 0.0)) / 100.0,
            "direction":        pr.get("direction", "shallowing"),
            "severity":         pr.get("severity", "unknown"),
            "detection_mode":   pr.get("detection_mode", "unknown"),
            "start_lat": float(s_lat), "start_lon": float(s_lon),
            "end_lat":   float(e_lat), "end_lon":   float(e_lon),
        }
        zones.append(zone)
    return zones


def _sidescan_results(run_dir: Path):
    """``(ss_results, excluded_bands)`` for a run, or ``(None, None)`` when the run
    has no sidescan (a downscan-only survey renders a perfectly good map)."""
    ss_dir = run_dir / "03_sidescan"
    tiles_dir = ss_dir / "sidescan_tiles"
    if not ss_dir.is_dir():
        return None, None

    overlay = None
    zooms = sorted(int(p.name) for p in tiles_dir.iterdir()
                   if p.is_dir() and p.name.isdigit()) if tiles_dir.is_dir() else []
    if zooms:
        overlay = {
            "tiles_dir": str(tiles_dir),
            "min_zoom": zooms[0],
            "max_zoom": zooms[-1],
            # Not reconstructed: _embedded_sidescan_overlays derives each chunk's
            # bounds from the tile indices themselves, so the map never reads this
            # key. Recomputing it here would be a second, divergent source of truth.
            "bounds": None,
        }

    edges = ss_dir / "obstruction_edges.geojson"
    ss_results = {
        "edges_geojson": str(edges) if edges.exists() else None,
        "sidescan_overlay": overlay,
        "centerline_latlon": None,   # the map resolves the centerline from canal_trim.json
    }

    # The excluded-band layer needs per-PING positions (the bands are recorded as ping
    # index ranges), which is a different array from the downscan track: the sidescan
    # keeps only the post-speed-gate pings. Reading the downscan lat/lon here instead
    # would index the ranges into the wrong array and shade the wrong stretch.
    bands = None
    pings = ss_dir / "sidescan_pings.npz"
    if pings.exists():
        from zanjerobot.core.excluded_bands import ExcludedBands
        with np.load(pings) as npz:
            bands = ExcludedBands.from_run(run_dir, npz["lat"], npz["lon"])
    return ss_results, bands


def results_from_run_dir(run_dir):
    """``(ds_results, ss_results, excluded_bands)`` rebuilt from a finished run dir.

    Only the keys ``_build_folium_map`` reads are populated — this is a map-rendering
    reconstruction, not a general way to resurrect a pipeline run's state.

    ``bridge_mask`` is NOT recoverable: it marks samples interpolated across an
    ``--exclude`` seam or a GPS dropout and is never persisted, so the depth track
    draws a line where a re-render should show a gap. It is returned as ``None`` (the
    same value a run with no seams passes) and a warning is logged when the track
    actually looks gapped, so the one case where it matters is visible rather than
    quietly wrong.
    """
    import pandas as pd

    run_dir = Path(run_dir)
    csv = run_dir / "02_downscan" / "depth_cleaned.csv"
    if not csv.exists():
        raise FileNotFoundError(
            f"{csv} not found — a map can only be re-rendered for a run that has "
            f"already been processed through the downscan stage.")
    df = pd.read_csv(csv)

    dist = df["distance_m"].to_numpy(float)
    zones = _zones_from_summary(run_dir / "04_integration" / "summary.json")
    if zones is None:
        zones = _zones_from_geojson(run_dir / "02_downscan" / "obstruction_zones.geojson")

    # A jump many times the median sample spacing is what a bridged seam looks like
    # from here. Cheap to check, and it turns "the track has a fake line across it"
    # from an invisible artifact into a logged warning.
    if dist.size > 2:
        steps = np.diff(dist)
        med = float(np.median(steps))
        if med > 0 and float(steps.max()) > 20.0 * med:
            logger.warning(
                "  %s: the track has a %.1f m gap (median step %.2f m) but bridge_mask "
                "is not persisted — the depth track will draw a line across it.",
                run_dir.name, float(steps.max()), med)

    ds_results = {
        "latitude":    df["latitude"].to_numpy(float),
        "longitude":   df["longitude"].to_numpy(float),
        "depth_clean": df["depth_m"].to_numpy(float),
        "distance":    dist,
        "obstruction_zones": zones,
        "bridge_mask": None,
        # Persisted since 2026-09-23; older runs have no column and re-render without it.
        "no_reading_mask": (df["no_reading"].to_numpy(bool)
                            if "no_reading" in df.columns else None),
    }
    ss_results, bands = _sidescan_results(run_dir)
    return ds_results, ss_results, bands


def render_map(run_dir, config):
    """Rebuild ``<run_dir>/04_integration/canal_map.html``. Returns its path.

    Picks up every layer the run currently has artifacts for — including "Detected
    objects" once ``detect-objects`` has written ``05_objects/detections.geojson``.
    Touches no other file in the run.
    """
    from zanjerobot.stages.integration import _build_folium_map

    run_dir = Path(run_dir)
    ds_results, ss_results, bands = results_from_run_dir(run_dir)
    out = run_dir / "04_integration"
    out.mkdir(parents=True, exist_ok=True)
    return _build_folium_map(ds_results, ss_results, out, config, excluded_bands=bands)
