"""Geographic canal trim: drop sidescan returns with |n| > W from the centerline.

Pure numpy + CenterlineFrame. See
docs/superpowers/specs/2026-08-06-sidescan-canal-trim-design.md.
"""
import json
from pathlib import Path

import numpy as np

from zanjerobot.core.georef import pixel_to_latlon, col_ground_range

_TRIM_META_NAME = "canal_trim.json"


def save_trim_spec(path, poly_lat, poly_lon, half_width_m, run=None):
    """Write a centerline + half-width to ``path`` as a shareable trim spec.

    Same schema as the per-run ``canal_trim.json``, so a run's own meta file *is* a
    spec and can be handed to another annotator as-is. W travels with the line
    deliberately: an identical centerline trimmed at a different W still produces a
    different labelable band, which would show up as annotator disagreement.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    spec = {"centerline_lat": [float(x) for x in np.asarray(poly_lat, float)],
            "centerline_lon": [float(x) for x in np.asarray(poly_lon, float)],
            "half_width_m": float(half_width_m)}
    if run is not None:
        spec["run"] = str(run)
    with open(path, "w") as f:
        json.dump(spec, f, indent=2)
    return path


def load_trim_spec(path):
    """Load a trim spec written by :func:`save_trim_spec`, or ``None`` if absent
    or unreadable."""
    path = Path(path)
    if not path.exists():
        return None
    try:
        with open(path) as f:
            return json.load(f)
    except (OSError, json.JSONDecodeError):
        return None


def find_trim_spec(run_dir):
    """``(spec, source)`` — the trim spec belonging to ``run_dir``.

    Precedence: the run's own ``03_sidescan/canal_trim.json`` (``source='run'``),
    then the shared ``centerlines/<run>.json`` sitting beside ``results/``
    (``source='shared'``), else ``(None, None)``.

    Per-run first because ``config.sidescan.canal_centerline_geojson`` is a single
    global path applied to every run: framing one reach against another reach's
    centerline yields silently wrong ``n_signed``/``s_along`` — no error, just a
    bad feature table, which ``artifact_filter`` then cuts on.
    """
    run_dir = Path(run_dir)
    spec = load_trim_spec(run_dir / "03_sidescan" / _TRIM_META_NAME)
    if spec and spec.get("centerline_lat"):
        return spec, "run"
    spec = load_trim_spec(run_dir.parent.parent / "centerlines" / f"{run_dir.name}.json")
    if spec and spec.get("centerline_lat"):
        return spec, "shared"
    return None, None


def resolve_trim_spec(spec_path, *, centerline=None, half_width_m=None):
    """``(poly_lat, poly_lon, half_width_m, source)`` for the trim to actually use.

    A spec file on disk WINS over a locally traced ``centerline`` and the caller's
    ``half_width_m``. That precedence is the point: every annotator working a run
    trims from one shared line and one shared W, so the labelable band is identical
    on every machine and disagreement measures judgement rather than geometry.

    ``source`` is ``'spec'``, ``'traced'``, or ``None`` when there is neither.
    """
    spec = load_trim_spec(spec_path) if spec_path else None
    if spec and spec.get("centerline_lat"):
        return (np.asarray(spec["centerline_lat"], float),
                np.asarray(spec["centerline_lon"], float),
                float(spec["half_width_m"]), "spec")
    if centerline is not None:
        poly_lat, poly_lon = centerline
        return (np.asarray(poly_lat, float), np.asarray(poly_lon, float),
                half_width_m, "traced")
    return None, None, half_width_m, None


def save_canal_trim_meta(ss_dir, poly_lat, poly_lon, half_width_m):
    """Persist the EXACT trim centerline + half-width the run used, so the map's
    ±W band is drawn from these (matching the trim by construction) rather than
    re-guessed from config. Written to ``<ss_dir>/canal_trim.json``.
    """
    ss_dir = Path(ss_dir)
    ss_dir.mkdir(parents=True, exist_ok=True)
    return save_trim_spec(ss_dir / _TRIM_META_NAME, poly_lat, poly_lon, half_width_m)


def load_canal_trim_meta(run_dir):
    """Load ``<run_dir>/03_sidescan/canal_trim.json`` written by
    :func:`save_canal_trim_meta`, or ``None`` if absent/unreadable.

    Returns ``{"centerline_lat": [...], "centerline_lon": [...], "half_width_m": W}``.
    """
    path = Path(run_dir) / "03_sidescan" / _TRIM_META_NAME
    if not path.exists():
        return None
    try:
        with open(path) as f:
            return json.load(f)
    except (OSError, json.JSONDecodeError):
        return None


def compute_canal_cutoff(ping_lat, ping_lon, ping_heading, ping_speed,
                         max_ground_range, n_samples, frame, half_width_m,
                         min_speed_mps, step_m=0.25):
    """Per-ping (port, starboard) cutoff ground-range where |n| first exceeds W.

    Every ping with finite position/heading is trimmed — including stationary /
    station-keeping pings — because the cutoff uses the same smoothed heading the
    mosaic is drawn with, so it removes exactly what appears outside the walls.
    NaN only for pings with non-finite geometry; max_ground_range when no crossing
    exists. ``min_speed_mps``/``ping_speed`` are retained for signature compatibility
    but no longer exclude pings (canal-trim spec §1/§7).
    """
    ping_lat = np.asarray(ping_lat, float); ping_lon = np.asarray(ping_lon, float)
    ping_heading = np.asarray(ping_heading, float)
    n_pings = len(ping_lat)
    cutoff = np.full((n_pings, 2), np.nan)

    ranges = np.arange(0.0, max_ground_range + step_m, step_m)     # (R,)
    valid = np.isfinite(ping_lat) & np.isfinite(ping_lon) & np.isfinite(ping_heading)
    idx = np.where(valid)[0]
    if idx.size == 0:
        return cutoff

    la = ping_lat[idx][:, None]; lo = ping_lon[idx][:, None]; hd = ping_heading[idx][:, None]
    rg = ranges[None, :]
    for side_idx, side in ((0, "port"), (1, "starboard")):
        latg, long = pixel_to_latlon(la, lo, hd, rg, side)         # (M, R) each
        # true nearest-segment distance (capsule): |n| collapses past the polyline
        # ends, so a bare |n|>W crossing would leak returns beyond the trace ends.
        _, _, d = frame.project(latg.ravel(), long.ravel(), return_dist=True)
        over = (d.reshape(latg.shape) > half_width_m)              # (M, R)
        has = over.any(axis=1)
        first = over.argmax(axis=1)                                # first True per row
        cutoff[idx, side_idx] = np.where(has, ranges[first], max_ground_range)
    return cutoff


def apply_canal_cutoff(ss, cutoff_range_m, max_ground_range):
    """Zero samples beyond each side's cutoff. Geometric — works on any image.

    NOTE: a NaN cutoff (a ping with non-finite position/heading) leaves that ping's
    full swath intact and is flagged NaN in ``cutoff_range.npy``. Stationary pings are
    NOT NaN — they are trimmed like any other ping.
    """
    ss = np.asarray(ss, dtype=float).copy()
    n_pings, n_samples = ss.shape
    gr, side_sign = col_ground_range(n_samples, max_ground_range)
    for i in range(n_pings):
        pc, sc = cutoff_range_m[i]
        if np.isfinite(pc):
            ss[i, (side_sign < 0) & (gr > pc)] = 0.0
        if np.isfinite(sc):
            ss[i, (side_sign > 0) & (gr > sc)] = 0.0
    return ss
