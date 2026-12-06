"""Label store for sidescan object/background training regions.

Ingests polygons exported from the folium map's Draw tool into one accumulating
GeoJSON FeatureCollection, stamping each with class/group/provenance. Raw WGS84
polygons only — projection, windowing, and features are subsystem 3's job. See
docs/superpowers/specs/2026-08-06-sidescan-label-store-design.md.
"""
import json
import logging
import os
import re
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

logger = logging.getLogger(__name__)

CLASSES = ("object", "background")

#: Per-annotator stores live here, one file each. Three people appending to a
#: single JSON blob conflicts on every commit and git cannot merge it
#: semantically, so the store is split by annotator rather than shared.
BY_ANNOTATOR_DIR = "labels/by_annotator"

_ANNOTATOR_SLUG = re.compile(r"^[a-z0-9._-]+$")


def normalise_annotator(annotator):
    """Lowercase, underscore-joined slug for ``annotator``.

    The id becomes a file name (``labels/by_annotator/<annotator>.geojson``), so a
    path separator or a bare dot is refused rather than silently escaping the
    store directory.
    """
    if annotator is None:
        raise ValueError("annotator is required")
    slug = "_".join(str(annotator).split()).lower()
    if not slug:
        raise ValueError("annotator is required")
    if not _ANNOTATOR_SLUG.match(slug) or set(slug) <= {"."}:
        raise ValueError(
            f"annotator {annotator!r} is not a usable file name — use letters, digits, "
            f"'-' or '_' (it becomes {BY_ANNOTATOR_DIR}/<annotator>.geojson)")
    return slug


def store_path_for_annotator(annotator, root="."):
    """The conventional per-annotator store path for a (normalised) annotator."""
    return Path(root) / BY_ANNOTATOR_DIR / f"{normalise_annotator(annotator)}.geojson"


@dataclass
class IngestReport:
    group: str
    added: int = 0
    skipped_non_polygon: int = 0
    skipped_duplicate: int = 0
    conflicting_class_skipped: int = 0
    outside_canal_warned: int = 0
    in_excluded_band: int = 0
    group_classes: set = field(default_factory=set)


def _load_store(store_path):
    """Return the store FeatureCollection dict, or a fresh empty one if absent."""
    p = Path(store_path)
    if not p.exists():
        return {"type": "FeatureCollection", "features": []}
    with open(p) as f:
        fc = json.load(f)
    fc.setdefault("features", [])
    return fc


def _write_store(store_path, fc):
    """Atomically write the FeatureCollection (temp file + os.replace)."""
    p = Path(store_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + ".tmp")
    with open(tmp, "w") as f:
        json.dump(fc, f, indent=2)
    os.replace(tmp, p)


def _is_duplicate(feature, existing):
    """True if an existing feature has identical geometry coords AND class."""
    coords = (feature.get("geometry") or {}).get("coordinates")
    cls = (feature.get("properties") or {}).get("class")
    for e in existing:
        if ((e.get("geometry") or {}).get("coordinates") == coords
                and (e.get("properties") or {}).get("class") == cls):
            return True
    return False


def _conflicting_class(feature, existing):
    """True if an existing feature has identical geometry coords but a DIFFERENT class
    (a contradictory label — the same area tagged as both object and background, e.g. from
    the folium Export-all trap). Checked only after the same-class duplicate test."""
    coords = (feature.get("geometry") or {}).get("coordinates")
    cls = (feature.get("properties") or {}).get("class")
    for e in existing:
        if ((e.get("geometry") or {}).get("coordinates") == coords
                and (e.get("properties") or {}).get("class") != cls):
            return True
    return False


def _polygon_centroid(geom):
    """(lat, lon) mean of the outer ring's vertices (closing duplicate dropped).

    Returns None if the geometry has no rings, or the outer ring has zero
    usable vertices after dropping the closing duplicate (degenerate polygon).
    """
    rings = geom.get("coordinates") or []
    if not rings:
        return None
    ring = rings[0]
    pts = ring[:-1] if len(ring) > 1 and ring[0] == ring[-1] else ring
    if not pts:
        return None
    lons = [p[0] for p in pts]
    lats = [p[1] for p in pts]
    return sum(lats) / len(lats), sum(lons) / len(lons)


def _group_class_coverage(features, group):
    """Set of classes present in the store for the given group."""
    return {
        f["properties"]["class"]
        for f in features
        if (f.get("properties") or {}).get("group") == group
        and (f.get("properties") or {}).get("class") in CLASSES
    }


def label_context_for_run(run_dir):
    """``(frame, half_width_m, exclude_bands)`` for ``run_dir``, loaded from disk.

    Everything :func:`ingest_labels` wants beyond the export itself, recovered from
    what the pipeline already persisted — so ingesting a drawn GeoJSON never
    requires re-running the sidescan stage. Three annotators label the same runs
    from their own machines; rebuilding a 141M-return mosaic just to stamp a
    polygon would tie labeling to a full pipeline run.

    Sources, all written by ``run_sidescan``:
      * ``03_sidescan/canal_trim.json`` -> the centerline + W the trim ACTUALLY used
      * ``03_sidescan/excluded_bands.json`` + ``sidescan_pings.npz`` -> the bands

    Each part degrades independently: a run with no centerline still yields its
    bands, and vice versa. ``exclude_bands`` is ``None`` — never an empty
    :class:`~zanjerobot.core.excluded_bands.ExcludedBands` — when the run recorded no
    bands, so ``ingest_labels`` omits ``in_excluded_band`` rather than stamping a
    ``false`` that was never checked against a record.
    """
    from zanjerobot.core.canal_frame import CenterlineFrame
    from zanjerobot.core.canal_trim import load_canal_trim_meta
    from zanjerobot.core.excluded_bands import ExcludedBands, load_excluded_bands
    from zanjerobot.core.object_features import load_ping_geometry
    import numpy as np

    run_dir = Path(run_dir)

    frame = half_width_m = None
    meta = load_canal_trim_meta(run_dir)
    if meta and meta.get("centerline_lat"):
        clat = np.asarray(meta["centerline_lat"], float)
        clon = np.asarray(meta["centerline_lon"], float)
        if clat.size >= 2:
            frame = CenterlineFrame(clat, clon, float(clat.mean()), float(clon.mean()))
            half_width_m = meta.get("half_width_m")

    exclude_bands = None
    if load_excluded_bands(run_dir) is not None:
        try:
            geom = load_ping_geometry(run_dir)
        except FileNotFoundError:
            logger.warning("  %s records excluded bands but has no ping-geometry "
                           "sidecar — labels will not be flagged", run_dir)
        else:
            exclude_bands = ExcludedBands.from_run(run_dir, geom["lat"], geom["lon"])

    return frame, half_width_m, exclude_bands


def ingest_labels(export_geojson, label_class, group, store_path, *, annotator,
                  source_file=None, frame=None, half_width_m=None,
                  exclude_bands=None):
    """Append one class-export's polygons to the accumulating store.

    ``exclude_bands`` (a :class:`zanjerobot.core.excluded_bands.ExcludedBands`) stamps
    each polygon with ``in_excluded_band`` — whether its centroid falls in a stretch
    the CONTROL cell's ``EXCLUDE`` dropped from sediment detection. Purely a flag:
    the label is stored either way, exactly like the outside-canal warning. Omitted
    entirely when no bands are supplied, so a store never carries a ``false`` that
    was never actually checked.
    """
    if label_class not in CLASSES:
        raise ValueError(f"label_class must be one of {CLASSES}, got {label_class!r}")
    if not group:
        raise ValueError("group is required")
    annotator = normalise_annotator(annotator)
    with open(export_geojson) as f:
        export = json.load(f)

    fc = _load_store(store_path)
    features = fc["features"]
    ts = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    report = IngestReport(group=group)

    for feat in export.get("features", []):
        geom = feat.get("geometry") or {}
        if geom.get("type") != "Polygon":
            report.skipped_non_polygon += 1
            continue
        stamped = {
            "type": "Feature",
            "geometry": geom,
            "properties": {
                "class": label_class,
                "group": group,
                "annotator": annotator,
                "source_file": source_file or Path(export_geojson).name,
                "ingested_at": ts,
            },
        }
        if exclude_bands is not None:
            centroid = _polygon_centroid(geom)
            if centroid is not None:
                lat_c, lon_c = centroid
                excluded = bool(exclude_bands.contains_latlon(lat_c, lon_c))
                stamped["properties"]["in_excluded_band"] = excluded
                if excluded:
                    logger.warning(
                        "  Label centroid falls in a stretch EXCLUDEd from sediment "
                        "detection — storing and flagging it; the sidescan there is "
                        "real imagery, but downscan dropped that band.")
                    report.in_excluded_band += 1
        if _is_duplicate(stamped, features):
            report.skipped_duplicate += 1
            continue
        if _conflicting_class(stamped, features):
            logger.warning(
                "  Label geometry already stored under a DIFFERENT class — skipping this "
                "%r polygon to avoid a contradictory label (delete the existing label first "
                "if you truly mean to reclassify it).", label_class)
            report.conflicting_class_skipped += 1
            continue
        if frame is not None and half_width_m is not None:
            centroid = _polygon_centroid(geom)
            if centroid is not None:
                lat_c, lon_c = centroid
                _, n = frame.project(lat_c, lon_c)
                if abs(float(n[0])) > half_width_m:
                    logger.warning(
                        "  Label centroid outside canal (|n|=%.1f m > W=%.1f m) — "
                        "storing anyway", abs(float(n[0])), half_width_m)
                    report.outside_canal_warned += 1
        features.append(stamped)
        report.added += 1

    _write_store(store_path, fc)
    report.group_classes = _group_class_coverage(features, group)
    return report


def stamp_annotator(store_path, annotator, out_path):
    """Backfill ``annotator`` onto every feature of ``store_path``, writing ``out_path``.

    One-time migration for labels drawn before attribution existed. The source
    store is left untouched; everything else on each feature (class, group,
    source_file, ingested_at) is preserved. Returns the number of features written.

    Refuses to write over a store that already belongs to a *different* annotator —
    that would silently reassign someone else's polygons.
    """
    annotator = normalise_annotator(annotator)
    fc = _load_store(store_path)

    out = Path(out_path)
    if out.exists():
        existing = {(f.get("properties") or {}).get("annotator")
                    for f in _load_store(out)["features"]}
        foreign = {a for a in existing if a and a != annotator}
        if foreign:
            raise ValueError(
                f"{out} already holds labels by {sorted(foreign)} — refusing to "
                f"overwrite them with {annotator!r}")

    for feat in fc["features"]:
        props = feat.get("properties")
        if props is None:
            props = feat["properties"] = {}
        props["annotator"] = annotator
    _write_store(out, fc)
    return len(fc["features"])


def annotators_in_store(store_path):
    """Sorted annotator ids present in a store (``[]`` if absent/unattributed)."""
    p = Path(store_path)
    if not p.exists():
        return []
    return sorted({a for a in
                   ((f.get("properties") or {}).get("annotator")
                    for f in _load_store(p)["features"]) if a})


def label_features_for_group(store_path, group):
    """The store's raw GeoJSON Polygon features for one ``group``, or ``[]`` if the
    store doesn't exist yet. For rendering a group's labels on a map / reporting."""
    p = Path(store_path)
    if not p.exists():
        return []
    fc = _load_store(p)
    return [f for f in fc["features"]
            if (f.get("properties") or {}).get("group") == group]


def label_class_counts(features):
    """``{class: count}`` over CLASSES for the given feature list (0 if absent).

    Counts whatever it's given — compose with
    ``label_class_counts(label_features_for_group(store, group))`` to scope to one run."""
    counts = {c: 0 for c in CLASSES}
    for f in features:
        cls = (f.get("properties") or {}).get("class")
        if cls in counts:
            counts[cls] += 1
    return counts
