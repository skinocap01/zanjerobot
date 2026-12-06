"""A methods figure: the detector's feature windows drawn on real sidescan.

Two panels of the same patch — bare, then with every window outlined — so a reader
can see the imagery underneath AND the 2 m x 2 m tiling at 1 m stride that covers
every point on the bed roughly four times.

Drawn in the RAW ``(ping, sample)`` array, not the ``(s, n)`` canal-frame mosaic.
Two reasons: the raw array is ~1.1 cm per sample across-track against the mosaic's
20 cm per pixel, so a 2 m window is ~188 samples instead of 10 pixels; and the
windows are *defined* as ping/sample rectangles, so they are true rectangles here
and only approximately so after rectification. The axes are still labelled in
metres (along-track distance, ground range) with an equal aspect, so nothing about
the raw array's anisotropy reaches the reader.

The rectangles come from the run's own ``05_objects/windows.csv`` — the table
``extract-features`` wrote — never from re-deriving the grid here. The figure's
claim is "these are the windows the pipeline cut", and a regenerated grid could
drift from the real one while still looking perfectly plausible.
"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np

logger = logging.getLogger(__name__)

# Emphasis colours for the windows covering the probe point. No blue: the faint
# background tiling is cyan, and a blue emphasised box read as part of that grid
# rather than as one of the overlapping windows being called out.
_COVER_COLOURS = ["#ff7f0e", "#2ca02c", "#d62728", "#e377c2", "#9467bd", "#8c564b"]


def scored_keys(run_dir):
    """``(side, ping_start, samp_start)`` of every window that SURVIVED the artifact
    filter, or None when the run has not been scored.

    ``windows.csv`` is the full extraction; ``windows_scored.csv`` is the subset the
    filter kept (``ground_range >= min_ground_range_m`` and ``|n| <= W - wall_margin_m``).
    Drawing the former without marking the difference makes the tiling look as though
    it runs right up to the bank, when in fact ~23% of it is discarded before scoring.
    """
    import pandas as pd
    p = Path(run_dir) / "05_objects" / "windows_scored.csv"
    if not p.exists():
        return None
    d = pd.read_csv(p, low_memory=False)
    return set(zip(d["side"].astype(str), d["ping_start"].astype(int),
                   d["samp_start"].astype(int)))


def scored_boundary(rects):
    """The upper edge of the scored region as ``(s, gr)`` points, one per window column.

    The artifact filter cuts on ``|n|`` — cross-canal position — not on ground range,
    and the boat's offset from the centerline drifts, so the boundary is a CURVE in
    (s, ground range), not a horizontal level. Measured on one 8 m patch it moves from
    7.3 m to 5.3 m. Drawing it as a straight line would be wrong wherever the boat
    was not parallel to the centerline.
    """
    cols = {}
    for r in rects:
        if not r.get("scored", True):
            continue
        k = round(0.5 * (r["s_lo"] + r["s_hi"]), 3)
        cols[k] = max(cols.get(k, -np.inf), r["gr_hi"])
    return sorted(cols.items())


def window_rects(windows_df, s_axis, gr, *, side, s_lo, s_hi, gr_lo, gr_hi,
                 keep=None):
    """Windows overlapping a patch, as metre rectangles.

    ``s_axis`` is per-ping along-CANAL distance (frame ``s``, matching the
    table's own ``s_along``); ``gr`` is per-sample ground range. Each
    returned dict is ``{s_lo, s_hi, gr_lo, gr_hi}`` plus the row's own
    ``ground_range`` for checking.

    The range bounds are ORDERED rather than taken in sample-index order. On port
    the ground range increases as the sample index decreases, so
    ``gr[samp_start] .. gr[samp_end]`` comes out high-then-low and a rectangle
    built from it has negative height and never renders.
    """
    s_axis = np.asarray(s_axis, float); gr = np.asarray(gr, float)
    rects = []
    for _, w in windows_df.iterrows():
        if str(w["side"]) != side:
            continue
        # ping_end is HALF-OPEN — iter_windows yields `band.max() + 1` — so the last
        # ping that actually contributed is ping_end - 1. Using ping_end itself would
        # draw each box one ping spacing (~4 cm) wider than the data it covers.
        p0 = int(w["ping_start"])
        p1 = min(int(w["ping_end"]) - 1, len(s_axis) - 1)
        if p1 < p0:
            continue
        s0, s1 = float(s_axis[p0]), float(s_axis[p1])
        a, b = float(gr[int(w["samp_start"])]), float(gr[int(w["samp_end"])])
        g0, g1 = min(a, b), max(a, b)
        if s1 < s_lo or s0 > s_hi or g1 < gr_lo or g0 > gr_hi:
            continue
        rects.append({"s_lo": s0, "s_hi": s1, "gr_lo": g0, "gr_hi": g1,
                      "ground_range": float(w["ground_range"]),
                      "scored": True if keep is None else
                                (side, p0, int(w["samp_start"])) in keep})
    return rects


def windows_covering(rects, s, gr):
    """Indices of the rectangles containing the point — the overlap, counted.

    This is the figure's actual assertion. If it returns 1 across the patch the
    stride is not overlapping and the figure would be showing a plain tiling.
    """
    return [i for i, r in enumerate(rects)
            if r["s_lo"] <= s <= r["s_hi"] and r["gr_lo"] <= gr <= r["gr_hi"]]


def resample_columns_to_uniform_s(seg_s, n_cols=None):
    """Ping indices (into ``seg_s``) sampling the patch uniformly in ``s``.

    ``imshow(extent=...)`` maps column index LINEARLY onto the axis, but pings are
    not evenly spaced in ``s`` — the boat speeds up and slows down, and measured on
    one 8 m patch the spacing varies 6x (1.2-6.8 cm). Drawn raw, the imagery is
    displaced from its true ``s`` by up to 34 cm, which is 17% of a 2 m window: the
    rectangles (placed at true ``s``) would no longer sit over the pixels they claim
    to cover, which is the one thing this figure must get right.

    Nearest-ping resampling, not interpolation: it re-orders real returns instead of
    inventing intermediate ones.
    """
    seg_s = np.asarray(seg_s, float)
    if seg_s.size < 2:
        return np.arange(seg_s.size)
    n = int(n_cols or seg_s.size)
    grid = np.linspace(float(seg_s[0]), float(seg_s[-1]), n)
    idx = np.interp(grid, seg_s, np.arange(seg_s.size))
    return np.clip(np.rint(idx).astype(int), 0, seg_s.size - 1)


def _ping_s_axis(run_dir, lat, lon):
    """Per-ping along-CANAL distance ``s``, from the run's own trim centerline.

    This must be the canal-frame ``s``, not raw cumulative track distance. Every
    other along-track number in the project — ``windows.csv``'s ``s_along``, the
    adjudication cells, the overlay figures — is frame ``s``, and the two disagree
    by a non-constant 18-55 m on a real run because the frame projects a weaving
    track onto the centerline. Mixing them silently draws a patch tens of metres
    from the place the caller asked for.

    Built the same way ``extract_features`` builds it (``find_trim_spec`` ->
    ``CenterlineFrame``), so the axis reproduces ``s_along`` rather than
    approximating it. Returns ``(s, source)``; ``source`` is None when the run has
    no trim spec and the caller must fall back.
    """
    from zanjerobot.core.canal_trim import find_trim_spec
    from zanjerobot.core.canal_frame import CenterlineFrame

    spec, src = find_trim_spec(run_dir)
    if spec is None:
        return None, None
    plat = np.asarray(spec["centerline_lat"], float)
    plon = np.asarray(spec["centerline_lon"], float)
    frame = CenterlineFrame(plat, plon, float(np.mean(plat)), float(np.mean(plon)))
    s, _ = frame.project(np.asarray(lat, float), np.asarray(lon, float))
    return s, src


def _load(run_dir):
    import pandas as pd
    from zanjerobot.core.georef import col_ground_range
    from zanjerobot.core.object_features import cumulative_along_track_m, load_ping_geometry

    run_dir = Path(run_dir)
    win_csv = run_dir / "05_objects" / "windows.csv"
    if not win_csv.exists():
        raise FileNotFoundError(
            f"{win_csv} not found — run `zanjerobot extract-features --all-windows` for "
            "this run first; the figure draws that table, it does not rebuild it.")
    # mmap: the corrected sidescan runs 0.5-1.5 GB per run and only a patch of a
    # few hundred pings is ever read.
    img = np.load(run_dir / "03_sidescan" / "sidescan_corrected.npy", mmap_mode="r")
    geom = load_ping_geometry(run_dir)
    s_axis, src = _ping_s_axis(run_dir, geom["lat"], geom["lon"])
    if s_axis is None:
        # No trim spec, so there is no canal frame and no s_along either — the table's
        # own s_along is NaN for such a run. Raw track distance is then the only axis
        # available, and the caller is told so rather than left to assume otherwise.
        s_axis, src = cumulative_along_track_m(geom["lat"], geom["lon"]), None
        logger.warning(
            "  %s has no canal_trim.json — falling back to raw cumulative track "
            "distance for the s axis. This does NOT match windows.csv's s_along or "
            "the adjudication cells.", run_dir.name)
    gr, _ = col_ground_range(img.shape[1], geom["max_ground_range"])
    return pd.read_csv(win_csv, low_memory=False), img, s_axis, gr, src


def windowing_figure(run_dir, out_path, *, s_center, side="port", half_span_m=6.0,
                     gr_range=(1.0, 7.0), probe=None, dpi=200, title=None):
    """Write the two-panel windowing figure. Returns a small summary dict.

    ``probe`` is the point whose covering windows get emphasised; it defaults to
    the middle of the patch. ``gr_range`` bounds the across-track extent drawn.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle

    from zanjerobot.core.plotting import SONAR_CMAP

    windows, img, s_axis, gr, s_source = _load(run_dir)
    s_lo, s_hi = float(s_center - half_span_m), float(s_center + half_span_m)
    g_lo, g_hi = float(gr_range[0]), float(gr_range[1])

    pings = np.where((s_axis >= s_lo) & (s_axis <= s_hi))[0]
    if pings.size < 2:
        raise ValueError(
            f"the patch s={s_lo:.1f}-{s_hi:.1f} m covers {pings.size} ping(s) — "
            "widen --half-span-m or pick an s inside the run's extent "
            f"(0-{np.nanmax(s_axis):.0f} m).")

    # Columns for this side only, ordered by ground range so the drawn patch has a
    # monotonically increasing y axis. On port the sample index runs the other way,
    # which is exactly what this sort absorbs.
    centre = img.shape[1] // 2
    side_cols = np.arange(0, centre) if side == "port" else np.arange(centre, img.shape[1])
    side_cols = side_cols[(gr[side_cols] >= g_lo) & (gr[side_cols] <= g_hi)]
    side_cols = side_cols[np.argsort(gr[side_cols])]
    if side_cols.size < 2:
        raise ValueError(f"ground-range window {g_lo}-{g_hi} m selects "
                         f"{side_cols.size} sample(s) on {side}.")

    raw = np.asarray(img[pings[0]:pings[-1] + 1, :])[:, side_cols]
    seg_s = s_axis[pings[0]:pings[-1] + 1]
    # Re-sample the columns so the drawn image is linear in s, matching how imshow's
    # extent maps them and how the rectangles are positioned. Without this the pixels
    # slide up to 34 cm away from the boxes that are supposed to bound them.
    patch = raw[resample_columns_to_uniform_s(seg_s), :].T
    extent = [float(seg_s[0]), float(seg_s[-1]),
              float(gr[side_cols[-1]]), float(gr[side_cols[0]])]

    rects = window_rects(windows, s_axis, gr, side=side,
                         s_lo=extent[0], s_hi=extent[1], gr_lo=g_lo, gr_hi=g_hi,
                         keep=scored_keys(run_dir))
    if not rects:
        raise ValueError(
            f"no windows from windows.csv fall in this patch (s {extent[0]:.1f}-"
            f"{extent[1]:.1f} m, ground range {g_lo}-{g_hi} m, {side}). A bare patch "
            "with no boxes would look like a working figure while showing nothing.")
    n_excluded = sum(1 for r in rects if not r["scored"])

    p_s, p_gr = probe if probe else (0.5 * (extent[0] + extent[1]),
                                     0.5 * (g_lo + g_hi))
    cover = windows_covering(rects, p_s, p_gr)

    # Percentile stretch: raw EGN backscatter has a long bright tail, and letting it
    # set the display range washes the bed to flat grey — the shadow and highlight
    # this figure exists to show are exactly what gets lost.
    finite = patch[np.isfinite(patch) & (patch > 0)]
    vmin, vmax = ((float(np.percentile(finite, 2)), float(np.percentile(finite, 98)))
                  if finite.size else (0.0, 1.0))

    # wspace is set explicitly and tight_layout is NOT used: tight_layout reflows the
    # gap from the axes' bounding boxes, and with aspect="equal" those boxes are
    # narrower than their grid slots, so it re-inserts the gap it was meant to close.
    # Size the canvas from the PATCH's own aspect. With aspect="equal" the axes shrink
    # to whatever shape the data demands, so a fixed figsize only looks snug at one
    # gr_range and reopens a gap at every other — changing --gr-range would otherwise
    # silently undo the panel spacing.
    _panel_h = 4.2
    _panel_w = _panel_h * max((extent[1] - extent[0]) / max(g_hi - g_lo, 1e-6), 0.35)
    fig, axes = plt.subplots(1, 2, sharex=True, sharey=True,
                             figsize=(2 * _panel_w + 1.5, _panel_h + 1.5),
                             gridspec_kw={"wspace": 0.02})
    for ax in axes:
        ax.imshow(patch, cmap=SONAR_CMAP, aspect="equal", extent=extent,
                  origin="upper", vmin=vmin, vmax=vmax, interpolation="nearest")
        ax.set_xlabel("along-canal distance $s$ (m)")
        # Clamp to the patch. An equal-aspect imshow otherwise pads the short axis
        # out to the subplot's shape, which on a wide 2-panel layout leaves most of
        # the figure blank and shrinks the imagery to a strip.
        ax.set_xlim(extent[0], extent[1])
        ax.set_ylim(extent[2], extent[3])
    axes[0].set_ylabel("ground range (m)")
    # sharey hides the right panel's tick LABELS but still draws its tick marks, and
    # those marks hold the two panels apart. The axis is shared, so they carry nothing.
    axes[1].tick_params(axis="y", length=0)
    axes[0].set_title("sidescan backscatter", fontsize=10)
    axes[1].set_title(f"{len(rects)} feature windows (2 m $\\times$ 2 m, 1 m stride)",
                      fontsize=10)
    # Stated in the title rather than in a box on the imagery: an annotation large
    # enough to read covers several windows, i.e. it hides the thing it describes.
    # Two short lines rather than one long one: a single caption wide enough to hold
    # both clauses overflows the panel and gets clipped by bbox_inches="tight".
    _sub = f"coloured: the {len(cover)} windows covering the marked point"
    if n_excluded:
        _sub += f"\ndashed red: {n_excluded} windows discarded by the artifact filter"
    axes[1].set_xlabel("along-canal distance $s$ (m)\n" + _sub, fontsize=9)

    for i, r in enumerate(rects):
        on = i in cover
        # Windows the artifact filter discards are drawn dashed and dimmer, so the
        # tiling visibly STOPS short of the bank instead of appearing to run into it.
        colour = (_COVER_COLOURS[cover.index(i) % len(_COVER_COLOURS)] if on
                  else ("#00e5ff" if r["scored"] else "#ff4d4d"))
        axes[1].add_patch(Rectangle(
            (r["s_lo"], r["gr_lo"]), r["s_hi"] - r["s_lo"], r["gr_hi"] - r["gr_lo"],
            fill=False, linewidth=1.8 if on else 0.6, edgecolor=colour,
            linestyle="-" if (on or r["scored"]) else (0, (2, 2)),
            # Cyan rather than white for the background tiling: the patch contains
            # bright specular returns, and white-on-white made the grid vanish over
            # exactly the features the windows are there to measure.
            alpha=1.0 if on else (0.45 if r["scored"] else 0.75),
            zorder=3 if on else 2))

    bnd = scored_boundary(rects)
    if bnd and n_excluded:
        axes[1].plot([s for s, _ in bnd], [g for _, g in bnd], drawstyle="steps-mid",
                     color="#ffd400", linewidth=2.0, zorder=5,
                     label="artifact-filter cut ($|n| = W - $margin)")
        axes[1].legend(loc="upper left", fontsize=8, framealpha=0.85,
                       borderpad=0.3, handlelength=1.6)

    axes[1].plot([p_s], [p_gr], marker="o", markersize=5, color="#ffffff",
                 markeredgecolor="black", markeredgewidth=0.8, zorder=4)
    if title:
        fig.suptitle(title, fontsize=11)
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)

    return {"out": out_path, "n_windows_drawn": len(rects),
            "coverage_at_probe": len(cover), "probe": (p_s, p_gr),
            "s_range": (extent[0], extent[1]), "gr_range": (g_lo, g_hi),
            "n_pings": int(pings.size), "side": side,
            "s_source": s_source, "n_excluded": n_excluded}
