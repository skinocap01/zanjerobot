"""Label and detection overlays drawn on a run's canal-frame (s, n) mosaic.

The label store holds lat/lon polygons; the rendered sidescan lives in canal
coordinates. ``canal_frame_meta.json`` carries the centerline that bridges the two,
so every overlay here is the run's OWN frame — never a global centerline, which
would place polygons off another reach's geometry with no error at all (the same
precedence rule label-ingest and extract-features already follow).

Two hazards are shaded because they fake the bright->dark object signature and a
polygon drawn in either one is a labelling mistake, not a detection:

* the NADIR band, which is a GROUND-RANGE concept measured from the boat track.
  The track is not the centerline — on these runs it sits metres off it — so the
  band follows the projected track, and shading a fixed ``|n| < min_ground_range``
  around n=0 would put it in the wrong place wherever the boat ran off-centre.
* the WALL EDGE, which IS a centerline concept: ``|n| > W - wall_margin_m``.

A reach is 700-4500 m long and ~15 m wide. Drawn as one strip that is a 40:1
smear, so the figure is PAGED into fixed-length rows stacked vertically, each at
equal aspect — the only layout in which a 2 m polygon is visible at report scale.
"""
import json
import logging
from pathlib import Path

import numpy as np

logger = logging.getLogger(__name__)

# Colour encodes ANNOTATOR, linestyle encodes CLASS, so a two-annotator overlay
# stays readable in one legend. Both hues are high-chroma because the substrate
# is a greyscale sonar mosaic.
ANNOTATOR_COLORS = {"mz": "#00ff88", "zw": "#ff00d0"}
_FALLBACK_COLORS = ["#ffd400", "#00d0ff", "#ff6a00", "#b388ff"]

CLASS_STYLE = {"object": {"linestyle": "-", "linewidth": 1.4},
               "background": {"linestyle": ":", "linewidth": 0.9}}

NADIR_COLOR = "#ff3b30"
WALL_COLOR = "#ff9500"

DEFAULT_SEGMENT_M = 150.0

# Defaults mirror objects.min_ground_range_m / objects.wall_margin_m so a figure
# drawn without explicit values shades the SAME zones artifact_filter drops.
# Measured 2026-08-28 on all four newsite runs: the nadir excess is 1.6-1.7x bed at
# 0.12 m ground range and back to bed level by 0.62 m, so 1.0 m covers it with room;
# the previous 2.3 m discarded ~1.7 m of clean bed per side (water is 0.8-1.3 m deep).
DEFAULT_MIN_GROUND_RANGE_M = 1.0
# Measured: the wall return peaks INSIDE the trim edge on all three dirty runs
# (1.29x bed at W-0.95 on dirty1, 1.44x at W-0.55 on dirty2, 1.39x at W-0.80 on
# dirty3); clean_0707 is flat until W. Set to 1.6 on 2026-08-29 by sweeping against
# the dirty1 adjudication. The excluded near-bank strip is NOT written off: the
# adjudication grid spans it and reports it as its own stratum, so the detector's
# blind spot there is measured rather than assumed empty — and on clean_0707 that
# strip turned out to hold 97 of the site's 220 confirmed objects.
DEFAULT_WALL_MARGIN_M = 1.6


def load_frame_meta(run_dir):
    """``canal_frame_meta.json`` for a run. Raises FileNotFoundError if absent."""
    p = Path(run_dir) / "canal_frame_meta.json"
    if not p.exists():
        raise FileNotFoundError(
            f"{p} not found — render the canal frame for this run before overlaying "
            "labels on it (zanjerobot.core.canal_frame.build_canal_figure).")
    return json.loads(p.read_text())


def load_frame_mosaic(run_dir):
    """The float ``canal_frame.npy`` mosaic. Raises FileNotFoundError if absent."""
    p = Path(run_dir) / "canal_frame.npy"
    if not p.exists():
        raise FileNotFoundError(f"{p} not found — no canal frame to draw on.")
    return np.load(p)


def frame_from_meta(meta):
    """Rebuild the run's :class:`CenterlineFrame` from its canal-frame metadata."""
    from zanjerobot.core.canal_frame import CenterlineFrame
    return CenterlineFrame(np.asarray(meta["centerline_lat"], float),
                           np.asarray(meta["centerline_lon"], float),
                           float(meta["origin_lat"]), float(meta["origin_lon"]))


def half_width_for_run(run_dir):
    """The run's own trim half-width W in metres, or ``None`` if it has no trim."""
    p = Path(run_dir) / "03_sidescan" / "canal_trim.json"
    if not p.exists():
        return None
    try:
        return float(json.loads(p.read_text())["half_width_m"])
    except (json.JSONDecodeError, KeyError, TypeError, ValueError, OSError):
        return None


def wall_zone_bounds(half_width_m, wall_margin_m):
    """The ``(lo, hi)`` cross-canal band the artifact filter KEEPS."""
    edge = float(half_width_m) - float(wall_margin_m)
    return -edge, edge


def project_ring(frame, ring):
    """A GeoJSON linear ring (``[[lon, lat], ...]``) as an ``(N, 2)`` array of (s, n)."""
    arr = np.asarray(ring, float)
    s, n = frame.project(arr[:, 1], arr[:, 0])
    return np.column_stack([s, n])


def label_polygons(store_path, group, frame):
    """One run's label polygons from an annotator store, projected into (s, n).

    Returns ``[{"cls", "annotator", "sn", "props"}, ...]``; ``[]`` when the store
    does not exist yet, so a missing second annotator is not an error.
    """
    p = Path(store_path)
    if not p.exists():
        return []
    try:
        fc = json.loads(p.read_text())
    except (json.JSONDecodeError, OSError):
        logger.warning("could not read label store %s — skipping", p)
        return []
    out = []
    for f in fc.get("features") or []:
        props = f.get("properties") or {}
        if props.get("group") != group:
            continue
        geom = f.get("geometry") or {}
        if geom.get("type") != "Polygon" or not geom.get("coordinates"):
            continue
        out.append({"cls": props.get("class"),
                    "annotator": props.get("annotator"),
                    "sn": project_ring(frame, geom["coordinates"][0]),
                    "props": props})
    return out


def track_n_profile(run_dir, frame, s_grid):
    """Cross-canal position of the BOAT TRACK at each ``s_grid`` point.

    ``NaN`` where no ping falls in that bin — the nadir band is undefined there
    rather than interpolated across a gap in coverage.
    """
    from zanjerobot.core.object_features import load_ping_geometry
    pg = load_ping_geometry(run_dir)
    s_ping, n_ping = frame.project(pg["lat"], pg["lon"])
    s_grid = np.atleast_1d(np.asarray(s_grid, float))
    half = (float(np.median(np.diff(s_grid))) / 2.0 if s_grid.size > 1 else 1.0)
    half = max(half, 1e-6)
    n_track = np.full(s_grid.shape, np.nan)
    for i, c in enumerate(s_grid):
        m = np.abs(s_ping - c) <= half
        if m.any():
            n_track[i] = float(np.median(n_ping[m]))
    return s_grid, n_track


def _track_n_at(run_dir, frame, s_values, s_lo, s_hi):
    """Track offset interpolated onto arbitrary ``s`` values (NaN outside coverage)."""
    step = max((s_hi - s_lo) / 200.0, 1.0)
    grid = np.arange(s_lo, s_hi + step, step)
    grid, prof = track_n_profile(run_dir, frame, grid)
    ok = np.isfinite(prof)
    if not ok.any():
        return np.full(np.shape(s_values), np.nan)
    return np.interp(np.asarray(s_values, float), grid[ok], prof[ok],
                     left=np.nan, right=np.nan)


def segment_rows(s_lo, s_hi, seg_m):
    """Page ``[s_lo, s_hi]`` into rows of at most ``seg_m`` metres."""
    seg_m = float(seg_m)
    if seg_m <= 0:
        raise ValueError(f"seg_m must be positive, got {seg_m}")
    rows, lo = [], float(s_lo)
    while lo < float(s_hi) - 1e-9:
        hi = min(lo + seg_m, float(s_hi))
        rows.append((lo, hi))
        lo = hi
    return rows or [(float(s_lo), float(s_hi))]


def _scatter_vmax(p, threshold):
    """Top of the probability colour ramp: above the operating point and above the
    bulk of the scores, so both are visible. Falls back to 1.0 only if neither is
    usable."""
    finite = np.asarray(p, float)
    finite = finite[np.isfinite(finite)]
    hi = float(np.percentile(finite, 99)) if finite.size else 0.0
    if np.isfinite(threshold):
        hi = max(hi, 2.0 * float(threshold))
    return hi if hi > 1e-6 else 1.0


def _centroid_sn(sn):
    """Ring centroid in (s, n), ignoring the duplicated closing vertex."""
    pts = sn[:-1] if len(sn) > 2 and np.allclose(sn[0], sn[-1]) else sn
    return float(pts[:, 0].mean()), float(pts[:, 1].mean())


def _classify_zone(s_c, n_c, n_track_c, wall_lo, wall_hi, min_ground_range_m):
    """Which artifact zone a polygon centroid sits in.

    Nadir takes precedence over wall: a polygon can satisfy both only on a run
    whose track hugs the wall, and the nadir return is the stronger artifact.
    """
    if np.isfinite(n_track_c) and abs(n_c - n_track_c) < float(min_ground_range_m):
        return "nadir"
    if wall_lo is not None and not (wall_lo <= n_c <= wall_hi):
        return "wall"
    return "clean"


def label_overlay(run_dir, stores, out_path, *, group=None, s_range=None,
                  seg_m=DEFAULT_SEGMENT_M, min_ground_range_m=DEFAULT_MIN_GROUND_RANGE_M,
                  wall_margin_m=DEFAULT_WALL_MARGIN_M,
                  half_width_m=None, dpi=200, title=None, return_summary=False,
                  _extra_layers=None):
    """Draw one run's label polygons over its canal-frame mosaic.

    ``stores`` maps annotator name -> label store path. Returns the written path,
    or a summary dict when ``return_summary`` is set.
    """
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch, Polygon as MplPolygon, Rectangle

    from zanjerobot.core.plotting import SONAR_CMAP, save_figure

    run_dir = Path(run_dir)
    meta = load_frame_meta(run_dir)
    mosaic = load_frame_mosaic(run_dir)
    frame = frame_from_meta(meta)
    group = group or run_dir.name
    W = half_width_m if half_width_m is not None else half_width_for_run(run_dir)
    wall_lo, wall_hi = (wall_zone_bounds(W, wall_margin_m) if W is not None
                        else (None, None))

    s_min, s_max = float(meta["s_min"]), float(meta["s_max"])
    n_min, n_max = float(meta["n_min"]), float(meta["n_max"])
    px = float(meta["pixel_size_m"])
    s_lo, s_hi = (float(s_range[0]), float(s_range[1])) if s_range else (s_min, s_max)
    s_lo, s_hi = max(s_lo, s_min), min(s_hi, s_max)

    polys, counts, flags = [], {}, {}
    for i, (ann, store) in enumerate(sorted(stores.items())):
        got = label_polygons(store, group, frame)
        counts[ann] = {"object": 0, "background": 0}
        flags[ann] = {"nadir": 0, "wall": 0, "clean": 0}
        kept = []
        for p in got:
            s_c, n_c = _centroid_sn(p["sn"])
            if not (s_lo <= s_c <= s_hi):
                continue
            p["centroid"] = (s_c, n_c)
            p["color"] = ANNOTATOR_COLORS.get(
                ann, _FALLBACK_COLORS[i % len(_FALLBACK_COLORS)])
            kept.append(p)
            if p["cls"] in counts[ann]:
                counts[ann][p["cls"]] += 1
        if kept:
            n_tr = _track_n_at(run_dir, frame, [p["centroid"][0] for p in kept],
                               s_lo, s_hi)
            for p, ntc in zip(kept, n_tr):
                zone = _classify_zone(*p["centroid"], ntc, wall_lo, wall_hi,
                                      min_ground_range_m)
                p["zone"] = zone
                if p["cls"] == "object":
                    flags[ann][zone] += 1
        polys.extend(kept)

    rows = segment_rows(s_lo, s_hi, seg_m)
    nz = mosaic[mosaic > 0]
    vmin = float(np.percentile(nz, 5)) if nz.size else 0.0
    vmax = float(np.percentile(nz, 95)) if nz.size else 1.0

    fig_w = 14.0
    row_h = max(1.1, fig_w * 0.78 * (n_max - n_min) / max(seg_m, 1e-6))
    fig, axes = plt.subplots(len(rows), 1, figsize=(fig_w, row_h * len(rows) + 1.6),
                             squeeze=False)
    axes = axes[:, 0]

    for ax, (lo, hi) in zip(axes, rows):
        c0 = int(np.floor((lo - s_min) / px))
        c1 = int(np.ceil((hi - s_min) / px))
        c0, c1 = max(c0, 0), min(c1, mosaic.shape[1])
        if c1 > c0:
            ax.imshow(mosaic[:, c0:c1], cmap=SONAR_CMAP, origin="lower",
                      extent=[s_min + c0 * px, s_min + c1 * px, n_min, n_max],
                      vmin=vmin, vmax=vmax, aspect="equal", interpolation="nearest")
        ax.set_xlim(lo, hi)
        ax.set_ylim(n_min, n_max)

        grid = np.linspace(lo, hi, 200)
        _, prof = track_n_profile(run_dir, frame, grid)
        ok = np.isfinite(prof)
        if ok.any():
            ax.fill_between(grid[ok], prof[ok] - min_ground_range_m,
                            prof[ok] + min_ground_range_m,
                            color=NADIR_COLOR, alpha=0.13, lw=0, zorder=2)
            ax.plot(grid[ok], prof[ok], color=NADIR_COLOR, lw=0.6, alpha=0.5, zorder=2)
        if wall_lo is not None:
            ax.axhspan(n_min, wall_lo, color=WALL_COLOR, alpha=0.13, lw=0, zorder=2)
            ax.axhspan(wall_hi, n_max, color=WALL_COLOR, alpha=0.13, lw=0, zorder=2)
            for edge in (-W, W):
                if n_min <= edge <= n_max:
                    ax.axhline(edge, color=WALL_COLOR, lw=0.8, ls="--", alpha=0.8,
                               zorder=2)

        for p in polys:
            if p["centroid"][0] < lo or p["centroid"][0] > hi:
                continue
            style = CLASS_STYLE.get(p["cls"], CLASS_STYLE["background"])
            ax.add_patch(MplPolygon(p["sn"], closed=True, fill=False,
                                    edgecolor=p["color"], zorder=3, **style))
        if _extra_layers is not None:
            scored_df, boxes, _lmeta = _extra_layers
            thr = float((_lmeta or {}).get("threshold", float("nan")))
            s_w, n_w = frame.project(scored_df["centroid_lat"].to_numpy(float),
                                     scored_df["centroid_lon"].to_numpy(float))
            p_w = scored_df["p_object"].to_numpy(float)
            sel = np.isfinite(p_w) & (s_w >= lo) & (s_w <= hi)
            if sel.any():
                # Scale to the SCORE DISTRIBUTION, not to [0, 1]. Calibrated p at ~3.5%
                # prevalence sits almost entirely below 0.2, so a 0-1 ramp renders the
                # whole layer as one dark colour and shows nothing. Anchoring the top of
                # the ramp above the operating point puts the threshold mid-scale, where
                # the eye can actually see which windows cleared it.
                ax.scatter(s_w[sel], n_w[sel], c=p_w[sel], cmap="plasma",
                           vmin=0.0, vmax=_scatter_vmax(p_w, thr), s=6, alpha=0.55,
                           linewidths=0, zorder=4)
            for b in boxes:
                if b["s_hi"] < lo or b["s_lo"] > hi:
                    continue
                # A cluster can straddle a row boundary; anchoring its label at s_lo
                # then draws the text outside the axes on the following row.
                t_x = min(max(b["s_lo"], lo), hi)
                ax.add_patch(Rectangle((b["s_lo"], b["n_lo"]),
                                       b["s_hi"] - b["s_lo"], b["n_hi"] - b["n_lo"],
                                       fill=False, edgecolor="#00e5ff", lw=1.6,
                                       zorder=5))
                ax.text(t_x, b["n_hi"], f"{b['p_max']:.2f}", fontsize=6,
                        color="#00e5ff", va="bottom", zorder=5)
        ax.set_ylabel("n (m)", fontsize=8)
        ax.tick_params(labelsize=7)
    axes[-1].set_xlabel("Along-canal distance s (m)")

    handles = [Line2D([], [], color=ANNOTATOR_COLORS.get(a, "#ffd400"),
                      label=f"{a} object ({counts[a]['object']})", **CLASS_STYLE["object"])
               for a in sorted(counts)]
    handles += [Line2D([], [], color=ANNOTATOR_COLORS.get(a, "#ffd400"),
                       label=f"{a} background ({counts[a]['background']})",
                       **CLASS_STYLE["background"]) for a in sorted(counts)]
    handles += [Patch(facecolor=NADIR_COLOR, alpha=0.25,
                      label=f"nadir band (ground range < {min_ground_range_m:g} m)"),
                Patch(facecolor=WALL_COLOR, alpha=0.25,
                      label=("wall margin (|n| > W - "
                             f"{wall_margin_m:g} m)" if W is not None
                             else "wall margin (no trim)"))]
    axes[0].legend(handles=handles, loc="upper left", fontsize=7, ncol=3,
                   framealpha=0.75).set_zorder(5)

    flag_txt = "; ".join(
        f"{a}: {flags[a]['clean']} clean / {flags[a]['nadir']} nadir / "
        f"{flags[a]['wall']} wall" for a in sorted(flags))
    w_txt = f" (W = {W:.1f} m)" if W is not None else ""
    fig.suptitle(title or f"{group} — drawn labels on the canal frame{w_txt}",
                 fontsize=11, y=0.995)
    fig.text(0.01, 0.005,
             f"objects by zone — {flag_txt}   |   s {s_lo:.0f}-{s_hi:.0f} m, "
             f"{len(rows)} row(s) of {seg_m:g} m",
             fontsize=7, color="#444")

    need_dpi = int(np.ceil(seg_m / px / (fig_w * 0.78)) + 1)
    save_figure(fig, str(out_path), max(int(dpi), need_dpi))

    summary = {"run": run_dir.name, "group": group, "half_width_m": W,
               "counts": counts, "artifact_flags": flags,
               "s_range": (s_lo, s_hi), "n_rows": len(rows), "path": Path(out_path)}
    return summary if return_summary else Path(out_path)


def detection_boxes(detections_df, windows_scored_df, frame):
    """One ``(s, n)`` bounding box per detection cluster, from its MEMBER windows.

    ``window_idx`` is a comma-separated list of ROW POSITIONS in the scored table
    (``detect.cluster_windows`` writes it that way). Each member's lat/lon centroid is
    projected through the run's own frame; the ``ground_range`` column is deliberately
    NOT used, because ground range is measured from the boat track while ``n`` is
    measured from the centerline, and the two differ by however far off-centre the
    boat ran.

    Out-of-range member indices are skipped rather than raising: a stale detections.csv
    beside a re-extracted scoring table must not take the figure down.
    """
    lat = windows_scored_df["centroid_lat"].to_numpy(float)
    lon = windows_scored_df["centroid_lon"].to_numpy(float)
    out = []
    for _, r in detections_df.iterrows():
        members = [int(k) for k in str(r["window_idx"]).split(",") if k.strip() != ""]
        members = [k for k in members if 0 <= k < len(lat)]
        if not members:
            continue
        s_m, n_m = frame.project(lat[members], lon[members])
        out.append({"s_lo": float(np.min(s_m)), "s_hi": float(np.max(s_m)),
                    "n_lo": float(np.min(n_m)), "n_hi": float(np.max(n_m)),
                    "p_max": float(r.get("p_max", float("nan"))),
                    "n_windows": int(r.get("n_windows", len(members)))})
    return out


def detection_overlay(run_dir, stores, out_path, *, group=None, s_range=None,
                      seg_m=DEFAULT_SEGMENT_M,
                      min_ground_range_m=DEFAULT_MIN_GROUND_RANGE_M,
                      wall_margin_m=DEFAULT_WALL_MARGIN_M, half_width_m=None,
                      dpi=200, title=None, return_summary=False):
    """Label polygons + per-window probability + detection boxes on the canal frame.

    Draws through :func:`label_overlay` rather than beside it, so the two figures
    cannot drift in paging, hazard shading or intensity scaling. The returned summary
    carries which fit produced these detections and at what threshold, reusing
    ``report_panel.SCOPE_QUALIFIER`` so the figure and the report cannot describe the
    same CV scope differently.
    """
    import pandas as pd

    from zanjerobot.ml.report_panel import SCOPE_QUALIFIER

    run_dir = Path(run_dir)
    d = run_dir / "05_objects"
    scored_path, det_path = d / "windows_scored.csv", d / "detections.csv"
    if not scored_path.exists():
        raise FileNotFoundError(
            f"{scored_path} not found — run `zanjerobot detect-objects --run-dir "
            f"{run_dir}` first.")
    scored = pd.read_csv(scored_path)
    dets = (pd.read_csv(det_path) if det_path.exists()
            else pd.DataFrame(columns=["window_idx", "p_max", "n_windows"]))
    meta_path = d / "detections_meta.json"
    dmeta = json.loads(meta_path.read_text()) if meta_path.exists() else {}

    frame = frame_from_meta(load_frame_meta(run_dir))
    boxes = detection_boxes(dets, scored, frame) if len(dets) else []

    summary = label_overlay(run_dir, stores, out_path, group=group, s_range=s_range,
                            seg_m=seg_m, min_ground_range_m=min_ground_range_m,
                            wall_margin_m=wall_margin_m, half_width_m=half_width_m,
                            dpi=dpi, title=title, return_summary=True,
                            _extra_layers=(scored, boxes, dmeta))
    scope = ((dmeta.get("model") or {}).get("cv") or {}).get("scope", "?")
    # Count only what was DRAWN: reporting the whole-run total beside an --s-range
    # inset puts a number in the caption that the picture does not show.
    s_lo, s_hi = summary["s_range"]
    drawn = [b for b in boxes if b["s_hi"] >= s_lo and b["s_lo"] <= s_hi]
    summary.update({
        "n_detections": int(len(drawn)),
        "n_detections_run_total": int(len(boxes)),
        "threshold": float(dmeta.get("threshold", float("nan"))),
        "threshold_source": dmeta.get("threshold_source", "?"),
        "scored_by": dmeta.get("scored_by", "?"),
        "scope": scope, "scope_qualifier": SCOPE_QUALIFIER.get(scope, "")})
    return summary if return_summary else Path(out_path)


def _colourbar(fig, cax, p_floor, p_vmax):
    """Horizontal probability colour bar spanning the DECISION range, not [0, 1]."""
    from matplotlib.cm import ScalarMappable
    from matplotlib.colors import Normalize
    cb = fig.colorbar(ScalarMappable(norm=Normalize(p_floor, p_vmax), cmap="plasma"),
                      cax=cax, orientation="horizontal")
    cb.set_label(f"RF $p$(object), windows $\\geq$ {p_floor:.3f}", fontsize=6.5,
                 labelpad=1.5)
    cb.ax.tick_params(labelsize=6, length=2, pad=1)
    return cb


def _drawn_window_count(scored, frame, p_all, p_floor, rows):
    """How many scored windows the figure actually plots, across the drawn panels."""
    if scored is None or not len(scored):
        return 0
    s_w, _ = frame.project(scored["centroid_lat"].to_numpy(float),
                           scored["centroid_lon"].to_numpy(float))
    in_panel = np.zeros(len(s_w), bool)
    for a, b in rows:
        in_panel |= (s_w >= a) & (s_w <= b)
    return int((np.isfinite(p_all) & (p_all >= p_floor) & in_panel).sum())


def _paper_ylim(half_width_m, n_min, n_max, *, pad=0.8):
    """Cross-canal limits for a publication panel: the canal, not the whole mosaic.

    A canal-frame mosaic spans the full swath (±15 m here) while the canal is ±7.2 m.
    Printing the mosaic extent spends over half the figure height on dead outer
    returns, which at journal column width is what makes a 2 m object unreadable.
    """
    if half_width_m is None or not np.isfinite(half_width_m):
        return float(n_min), float(n_max)
    edge = float(half_width_m) + float(pad)
    return max(float(n_min), -edge), min(float(n_max), edge)


def paper_figure(run_dir, stores, out_path, *, group=None, s_range=None, seg_m=40.0,
                 min_ground_range_m=DEFAULT_MIN_GROUND_RANGE_M,
                 wall_margin_m=DEFAULT_WALL_MARGIN_M, half_width_m=None,
                 fig_w_in=7.16, dpi=600, min_p=None, show_windows=True,
                 annotator_labels=None, return_summary=False):
    """One compact, self-contained publication figure. Writes PNG **and** PDF.

    Differs from :func:`detection_overlay` in layout, not content: cropped to the
    canal, no title (the caption carries it), panel letters for cross-referencing, a
    single horizontal legend and a probability colourbar beneath the panels rather
    than a box floating over the data. ``fig_w_in`` defaults to a two-column width.
    """
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch, Polygon as MplPolygon, Rectangle

    import pandas as pd

    from zanjerobot.core.plotting import SONAR_CMAP

    run_dir = Path(run_dir)
    meta = load_frame_meta(run_dir)
    mosaic = load_frame_mosaic(run_dir)
    frame = frame_from_meta(meta)
    group = group or run_dir.name
    W = half_width_m if half_width_m is not None else half_width_for_run(run_dir)
    wall_lo, wall_hi = (wall_zone_bounds(W, wall_margin_m) if W is not None
                        else (None, None))

    d = run_dir / "05_objects"
    scored = (pd.read_csv(d / "windows_scored.csv")
              if (d / "windows_scored.csv").exists() else None)
    dets = (pd.read_csv(d / "detections.csv")
            if (d / "detections.csv").exists() else pd.DataFrame())
    dmeta = (json.loads((d / "detections_meta.json").read_text())
             if (d / "detections_meta.json").exists() else {})
    boxes = detection_boxes(dets, scored, frame) if (scored is not None
                                                     and len(dets)) else []
    thr = float(dmeta.get("threshold", float("nan")))

    s_min, s_max = float(meta["s_min"]), float(meta["s_max"])
    n_min, n_max = float(meta["n_min"]), float(meta["n_max"])
    px = float(meta["pixel_size_m"])
    explicit_rows = bool(s_range) and np.ndim(s_range[0]) > 0
    if explicit_rows:
        rows = [(max(float(a), s_min), min(float(b), s_max)) for a, b in s_range]
    else:
        lo_1, hi_1 = ((float(s_range[0]), float(s_range[1])) if s_range
                      else (s_min, s_max))
        rows = segment_rows(max(lo_1, s_min), min(hi_1, s_max), seg_m)
    s_lo, s_hi = min(r[0] for r in rows), max(r[1] for r in rows)
    y_lo, y_hi = _paper_ylim(W, n_min, n_max)
    in_any = lambda v: any(a <= v <= b for a, b in rows)

    polys, counts = [], {}
    for i, (ann, store) in enumerate(sorted(stores.items())):
        counts[ann] = {"object": 0, "background": 0}
        for p in label_polygons(store, group, frame):
            s_c, n_c = _centroid_sn(p["sn"])
            if not in_any(s_c):
                continue
            p["color"] = ANNOTATOR_COLORS.get(
                ann, _FALLBACK_COLORS[i % len(_FALLBACK_COLORS)])
            polys.append(p)
            if p["cls"] in counts[ann]:
                counts[ann][p["cls"]] += 1

    panels = [chr(ord("a") + i) for i in range(len(rows))] if len(rows) > 1 else []
    nz = mosaic[mosaic > 0]
    vmin = float(np.percentile(nz, 5)) if nz.size else 0.0
    vmax = float(np.percentile(nz, 95)) if nz.size else 1.0
    p_all = (scored["p_object"].to_numpy(float) if scored is not None
             else np.zeros(0))
    p_floor = (float(thr) if min_p is None and np.isfinite(thr)
               else float(min_p or 0.0))
    p_vmax = _scatter_vmax(p_all, thr)

    widest = max((b - a) for a, b in rows)
    row_h = fig_w_in * 0.94 * (y_hi - y_lo) / max(widest, 1e-6)
    fig, axes = plt.subplots(len(rows), 1, squeeze=False,
                             figsize=(fig_w_in, row_h * len(rows) + 1.05))
    axes = axes[:, 0]
    fig.subplots_adjust(left=0.075, right=0.995, top=0.995,
                        bottom=1.00 / (row_h * len(rows) + 1.05), hspace=0.16)

    for i, (ax, (lo, hi)) in enumerate(zip(axes, rows)):
        c0 = max(int(np.floor((lo - s_min) / px)), 0)
        c1 = min(int(np.ceil((hi - s_min) / px)), mosaic.shape[1])
        if c1 > c0:
            ax.imshow(mosaic[:, c0:c1], cmap=SONAR_CMAP, origin="lower",
                      extent=[s_min + c0 * px, s_min + c1 * px, n_min, n_max],
                      vmin=vmin, vmax=vmax, aspect="equal", interpolation="nearest")
        ax.set_xlim(lo, hi)
        ax.set_ylim(y_lo, y_hi)

        grid = np.linspace(lo, hi, 240)
        _, prof = track_n_profile(run_dir, frame, grid)
        ok = np.isfinite(prof)
        if ok.any():
            ax.fill_between(grid[ok], prof[ok] - min_ground_range_m,
                            prof[ok] + min_ground_range_m, color=NADIR_COLOR,
                            alpha=0.16, lw=0, zorder=2)
        if wall_lo is not None:
            ax.axhspan(y_lo, wall_lo, color=WALL_COLOR, alpha=0.16, lw=0, zorder=2)
            ax.axhspan(wall_hi, y_hi, color=WALL_COLOR, alpha=0.16, lw=0, zorder=2)

        if scored is not None and show_windows:
            s_w, n_w = frame.project(scored["centroid_lat"].to_numpy(float),
                                     scored["centroid_lon"].to_numpy(float))
            sel = (np.isfinite(p_all) & (p_all >= p_floor)
                   & (s_w >= lo) & (s_w <= hi))
            if sel.any():
                ax.scatter(s_w[sel], n_w[sel], c=p_all[sel], cmap="plasma",
                           vmin=p_floor, vmax=p_vmax, s=9, alpha=0.85,
                           linewidths=0, zorder=3)
        for p in polys:
            s_c, _ = _centroid_sn(p["sn"])
            if not (lo <= s_c <= hi):
                continue
            st = CLASS_STYLE.get(p["cls"], CLASS_STYLE["background"])
            ax.add_patch(MplPolygon(p["sn"], closed=True, fill=False,
                                    edgecolor=p["color"], zorder=4, **st))
        for b in boxes:
            if b["s_hi"] < lo or b["s_lo"] > hi:
                continue
            ax.add_patch(Rectangle((b["s_lo"], b["n_lo"]), b["s_hi"] - b["s_lo"],
                                   b["n_hi"] - b["n_lo"], fill=False,
                                   edgecolor="#00e5ff", lw=1.1, zorder=5))
        if panels:
            ax.text(0.004, 0.97, f"({panels[i]})", transform=ax.transAxes,
                    fontsize=8, fontweight="bold", color="white", va="top",
                    ha="left", zorder=6)
        ax.set_ylabel("$n$ (m)", fontsize=8)
        ax.tick_params(labelsize=7, length=2.5, pad=1.5)
        # Contiguous rows share one continuous axis, so only the bottom one is
        # labelled. Explicitly-given panels are DIFFERENT stretches of the reach, and
        # hiding their ticks would leave the reader unable to tell where each panel is.
        if i < len(rows) - 1 and not explicit_rows:
            ax.set_xticklabels([])
    axes[-1].set_xlabel("along-canal distance $s$ (m)", fontsize=8)

    names = dict(annotator_labels or {})
    handles = []
    for a in sorted(counts):
        col = ANNOTATOR_COLORS.get(a, "#ffd400")
        disp = names.get(a, a)
        handles.append(Line2D([], [], color=col, label=f"{disp} object",
                              **CLASS_STYLE["object"]))
        handles.append(Line2D([], [], color=col, label=f"{disp} background",
                              **CLASS_STYLE["background"]))
    handles += [
        Line2D([], [], color="#00e5ff", lw=1.1, label="RF detection"),
        Patch(facecolor=NADIR_COLOR, alpha=0.3,
              label=f"nadir (<{min_ground_range_m:g} m ground range)"),
        Patch(facecolor=WALL_COLOR, alpha=0.3,
              label=(f"wall margin (|n|>W$-${wall_margin_m:g} m)" if W is not None
                     else "wall margin")),
    ]
    leg = fig.legend(handles=handles, loc="lower left",
                     bbox_to_anchor=(0.075, 0.008), ncol=3, fontsize=6.5,
                     frameon=False, handlelength=1.6, columnspacing=1.1,
                     handletextpad=0.5, labelspacing=0.35)
    leg.set_zorder(7)

    if show_windows:
        _colourbar(fig, fig.add_axes([0.70, 0.045, 0.28, 0.014]), p_floor, p_vmax)

    out_path = Path(out_path)
    fig.savefig(out_path, dpi=dpi)
    # Always emit vector alongside the raster: plotting.SAVE_PDF exists to keep QC
    # runs cheap, but a journal figure needs the PDF regardless of that toggle.
    fig.savefig(out_path.with_suffix(".pdf"))
    plt.close(fig)

    scope = ((dmeta.get("model") or {}).get("cv") or {}).get("scope", "?")
    summary = {"run": run_dir.name, "group": group, "half_width_m": W,
               "counts": counts, "s_range": (s_lo, s_hi), "rows": list(rows),
               "n_rows": len(rows),
               "panels": panels,
               "n_detections": int(sum(1 for b in boxes if any(
                   b["s_hi"] >= a and b["s_lo"] <= c for a, c in rows))),
               "threshold": thr, "min_p": p_floor,
               # Restricted to the drawn range, like n_detections: a summary that
               # mixes whole-run and windowed counts puts a number in the caption the
               # picture does not show.
               # What was actually DRAWN — zero when the probability layer is off,
               # and restricted to the drawn range like n_detections.
               "n_windows_drawn": (int(_drawn_window_count(scored, frame, p_all,
                                                           p_floor, rows))
                                   if show_windows else 0),
               "scored_by": dmeta.get("scored_by", "?"),
               "scope": scope, "path": out_path}
    return summary if return_summary else out_path
