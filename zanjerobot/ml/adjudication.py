"""Blinded cell grid for the manual TP/FP/TN/FN adjudication.

The confusion matrix's hard part is TN: at object level a "correct negative" has no
natural unit, so specificity can be made arbitrarily good by shrinking whatever is
counted. The unit is therefore an explicit, stated one — a fixed along-track cell on
one side — and every output derived from it prints the cell size.

Two files come out, not one. The adjudicator opens ``adjudication_cells.csv``, which
carries no model output at all; the predictions live in a separate file joined only at
scoring time. Blinding by file layout rather than by discipline is the only version
that survives someone being in a hurry.

Cells carry a **stratum**. ``mid-canal`` is the band the detector actually covers;
``near-wall`` is the strip ``artifact_filter`` removes, which the detector therefore
cannot score. Near-wall cells have zero scored windows BY CONSTRUCTION — that is the
measurement of the blind spot, not a detector failure, and consumers must label it so.
"""
import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd

from zanjerobot.analysis import overlay_figure as ovf

logger = logging.getLogger(__name__)

CELL_COLUMNS = ["cell_id", "side", "s_lo", "s_hi", "n_lo", "n_hi", "stratum",
                "truth", "notes"]
PREDICTION_COLUMNS = ["cell_id", "n_windows", "n_scored", "n_det", "p_max",
                      "data_coverage", "rel_intensity"]
STRATA = ("mid-canal", "near-wall")
TRUTH_VALUES = ("object", "background", "unassessable")
# `unassessable` exists because a near-wall cell is often the bright wall return, and a
# dropout cell is nothing at all. Forcing either into `background` scores it as a TRUE
# NEGATIVE and inflates specificity with cells where nothing could have been seen
# whichever way. Such cells leave the 2x2 and are reported as a coverage figure.
# Single letters are accepted because ~900 verdicts get typed by hand; the canonical
# values are unchanged, so a file already holding the full words still validates.
TRUTH_ALIASES = {"o": "object", "obj": "object", "object": "object",
                 "b": "background", "bg": "background", "background": "background",
                 "x": "unassessable", "w": "unassessable", "wall": "unassessable",
                 "unassessable": "unassessable"}


def normalise_truth(value):
    """A typed verdict as its canonical form, ``None`` if blank.

    ``None`` for blank rather than a default, so a caller can tell "not adjudicated
    yet" from "adjudicated as background" — scoring a blank as background would
    inflate specificity with cells nobody looked at.
    """
    if value is None:
        return None
    text = str(value).strip().lower()
    if text in ("", "nan"):
        return None
    try:
        return TRUTH_ALIASES[text]
    except KeyError:
        raise ValueError(
            f"unrecognised verdict {value!r} — use one of "
            f"{sorted(set(TRUTH_ALIASES))}") from None


# `notes` is free text, but `straddle` earns shorthand because it is read back
# mechanically: it marks a cell whose verdict turned on an object lying ACROSS the cell
# boundary, so the matrix can be scored twice — as adjudicated, and with straddle cells
# excluded — as a sensitivity check on the cell size.
#
# Named "straddle", not "edge": in a canal context "edge" reads as "canal wall edge",
# and an adjudicator following that reading tags every near-wall cell (50.2% of them)
# instead of the ~6% that genuinely straddle. Wall-edge needs no note anyway — it is
# already in `stratum`, in the cell_id suffix, and in the measured `rel_intensity`.
# "e" is deliberately NOT an alias, so a stray legacy "E" stays literal and visible
# rather than being silently counted as a straddle.
NOTE_ALIASES = {"s": "straddle", "straddle": "straddle"}
STRADDLE_NOTE = "straddle"


def normalise_note(value):
    """Expand shorthand in the free-text notes column; anything else passes through.

    Comma-separated notes are expanded token by token, so ``"E, wall shadow"`` becomes
    ``"edge, wall shadow"`` and an unrecognised note is never silently dropped.
    """
    if value is None:
        return ""
    text = str(value).strip()
    if not text or text.lower() == "nan":
        return ""
    if text.lower() in NOTE_ALIASES:
        return NOTE_ALIASES[text.lower()]
    parts = [t.strip() for t in text.split(",")]
    return ", ".join(NOTE_ALIASES.get(t.lower(), t) for t in parts if t)


def has_straddle_note(value):
    """Whether a notes cell flags this verdict as a boundary call."""
    return STRADDLE_NOTE in [t.strip()
                             for t in normalise_note(value).lower().split(",")]


def build_grid(run_dir, *, cell_m=5.0, s_range=None,
               wall_margin_m=ovf.DEFAULT_WALL_MARGIN_M,
               min_ground_range_m=ovf.DEFAULT_MIN_GROUND_RANGE_M,
               half_width_m=None):
    """``(cells_df, predictions_df)`` for one run. See the module docstring on blinding.

    The mid-canal band's INNER edge follows the boat track, not the centerline: ground
    range is measured from the track, and on these runs the track sits metres off
    centre, so a fixed ``|n| < min_ground_range_m`` band would put the nadir exclusion
    in the wrong place. The OUTER edge is a centerline concept (the trim criterion is
    distance-to-centerline), so it stays fixed at ``W - wall_margin_m``.
    """
    cell_m = float(cell_m)
    if cell_m <= 0:
        raise ValueError(f"cell_m must be positive, got {cell_m}")
    run_dir = Path(run_dir)
    meta = ovf.load_frame_meta(run_dir)
    px_m = float(meta["pixel_size_m"])
    frame = ovf.frame_from_meta(meta)
    W = half_width_m if half_width_m is not None else ovf.half_width_for_run(run_dir)
    if W is None:
        raise ValueError(
            f"{run_dir} has no 03_sidescan/canal_trim.json and no half_width_m was "
            "given — the near-wall stratum is undefined without W, and omitting it "
            "would report the detector's blind spot as if it had been measured.")
    keep_lo, keep_hi = ovf.wall_zone_bounds(W, wall_margin_m)

    d = run_dir / "05_objects"
    scored = pd.read_csv(d / "windows_scored.csv")
    det_path = d / "detections.csv"
    dets = pd.read_csv(det_path) if det_path.exists() else pd.DataFrame()
    boxes = (ovf.detection_boxes(dets, scored, frame)
             if len(dets) and "window_idx" in dets.columns else [])

    s_w, n_w = frame.project(scored["centroid_lat"].to_numpy(float),
                             scored["centroid_lon"].to_numpy(float))
    p_w = scored["p_object"].to_numpy(float)

    # Imagery properties the MACHINE can measure, so the adjudicator only has to judge
    # interpretation. `data_coverage` finds dropouts; `rel_intensity` (mean brightness
    # over the mid-canal bed reference) finds cells swamped by the wall return. Both
    # live in the predictions file, not the blind cells file — they are not model
    # output, but keeping the cells file to nine fixed columns keeps blinding simple.
    mosaic = ovf.load_frame_mosaic(run_dir)
    n_ax = float(meta["n_min"]) + (np.arange(mosaic.shape[0]) + 0.5) * px_m
    s_ax = float(meta["s_min"]) + (np.arange(mosaic.shape[1]) + 0.5) * px_m
    M = np.where(mosaic > 0, mosaic, np.nan)
    bed_ref = np.nanmean(M[(np.abs(n_ax) > 2.0) & (np.abs(n_ax) < 5.0), :])

    s_lo_all = float(s_range[0]) if s_range else float(meta["s_min"])
    s_hi_all = float(s_range[1]) if s_range else float(meta["s_max"])
    edges = np.arange(s_lo_all, s_hi_all, cell_m)
    mids = np.array([min(e + cell_m, s_hi_all) * 0.5 + e * 0.5 for e in edges])
    _, n_track = ovf.track_n_profile(run_dir, frame, mids) if edges.size else (None, [])

    cells, preds = [], []
    for k, (s0, n_tr) in enumerate(zip(edges, np.atleast_1d(n_track))):
        s1 = min(s0 + cell_m, s_hi_all)
        if not np.isfinite(n_tr):
            # No ping coverage in this cell: the nadir edge is undefined, so fall back
            # to the centerline rather than silently inventing a track position.
            n_tr = 0.0
        bands = [
            ("port", keep_hi, W, "near-wall"),
            ("port", min(n_tr + min_ground_range_m, keep_hi), keep_hi, "mid-canal"),
            ("starboard", -keep_hi, max(n_tr - min_ground_range_m, -keep_hi),
             "mid-canal"),
            ("starboard", -W, -keep_hi, "near-wall"),
        ]
        for side, n_lo, n_hi, stratum in bands:
            if n_hi <= n_lo:
                continue        # track hugs this wall; no mid-canal band on this side
            cid = (f"{side[0].upper()}{k:04d}"
                   f"{'W' if stratum == 'near-wall' else 'M'}")
            in_cell = (s_w >= s0) & (s_w < s1) & (n_w >= n_lo) & (n_w < n_hi)
            hits = [b for b in boxes
                    if b["s_hi"] >= s0 and b["s_lo"] < s1
                    and b["n_hi"] >= n_lo and b["n_lo"] < n_hi]
            cells.append({"cell_id": cid, "side": side, "s_lo": float(s0),
                          "s_hi": float(s1), "n_lo": float(n_lo), "n_hi": float(n_hi),
                          "stratum": stratum, "truth": "", "notes": ""})
            tile = M[np.ix_((n_ax >= min(n_lo, n_hi)) & (n_ax < max(n_lo, n_hi)),
                            (s_ax >= s0) & (s_ax < s1))]
            has = np.isfinite(tile)
            preds.append({"cell_id": cid,
                          "n_windows": int(in_cell.sum()),
                          "n_scored": int((in_cell & np.isfinite(p_w)).sum()),
                          "n_det": len(hits),
                          "p_max": (max(b["p_max"] for b in hits) if hits
                                    else float("nan")),
                          "data_coverage": (float(has.mean()) if tile.size else 0.0),
                          "rel_intensity": (float(np.nanmean(tile) / bed_ref)
                                            if has.any() and np.isfinite(bed_ref)
                                            else float("nan"))})
    return (pd.DataFrame(cells, columns=CELL_COLUMNS),
            pd.DataFrame(preds, columns=PREDICTION_COLUMNS))


def predictions_for_cells(run_dir, cells_df, *, detections_dir=None):
    """Recompute the prediction columns for an EXISTING cell grid.

    ``build_grid`` writes cells and predictions together, so the predictions file is a
    snapshot of the detections at build time. Re-scoring a run with a different model
    therefore needs the predictions rebuilt — and rebuilding the whole grid is not an
    option, because cell geometry depends on ``wall_margin_m``: changing it moves the
    stratum boundary and orphans every adjudicated verdict.

    The adjudicated grid is the measurement instrument and must not move. This
    recomputes only what the model said, against the cells exactly as adjudicated.

    ``detections_dir`` reads ``windows_scored.csv``/``detections.csv`` from ANOTHER
    run tree (e.g. a rebuilt ``results/<run>``) while the canal frame stays
    ``run_dir``'s — the frame the grid was drawn in. Valid only when both trees hold
    the same windows; the grid files themselves are never copied or rebuilt.
    """
    run_dir = Path(run_dir)
    frame = ovf.frame_from_meta(ovf.load_frame_meta(run_dir))
    d = Path(detections_dir or run_dir) / "05_objects"
    scored = pd.read_csv(d / "windows_scored.csv")
    det_path = d / "detections.csv"
    dets = pd.read_csv(det_path) if det_path.exists() else pd.DataFrame()
    boxes = (ovf.detection_boxes(dets, scored, frame)
             if len(dets) and "window_idx" in dets.columns else [])
    s_w, n_w = frame.project(scored["centroid_lat"].to_numpy(float),
                             scored["centroid_lon"].to_numpy(float))
    p_w = scored["p_object"].to_numpy(float)

    out = []
    for _, c in cells_df.iterrows():
        n_lo, n_hi = min(c["n_lo"], c["n_hi"]), max(c["n_lo"], c["n_hi"])
        in_cell = ((s_w >= c["s_lo"]) & (s_w < c["s_hi"])
                   & (n_w >= n_lo) & (n_w < n_hi))
        hits = [b for b in boxes
                if b["s_hi"] >= c["s_lo"] and b["s_lo"] < c["s_hi"]
                and b["n_hi"] >= n_lo and b["n_lo"] < n_hi]
        out.append({"cell_id": c["cell_id"],
                    "n_windows": int(in_cell.sum()),
                    "n_scored": int((in_cell & np.isfinite(p_w)).sum()),
                    "n_det": len(hits),
                    "p_max": (max(b["p_max"] for b in hits) if hits else float("nan")),
                    "data_coverage": float("nan"), "rel_intensity": float("nan")})
    return pd.DataFrame(out, columns=PREDICTION_COLUMNS)


def shuffled(cells_df, *, seed=0, block_by_stratum=False):
    """Cells in a reproducible random order, so sheet position carries no hint.

    Adjudicating in along-track order lets the eye carry context from one cell to the
    next — a run of objects primes the next verdict. Shuffling breaks that; recording
    the seed keeps it reproducible.

    ``block_by_stratum`` puts every ``mid-canal`` cell before every ``near-wall`` one,
    still shuffled WITHIN each block. On a long reach that makes partial completion
    useful: stopping early leaves the stratum that measures the detector finished, and
    the near-wall stratum — reliably ~90% unassessable on two reaches already — as a
    random sample of whatever length was reached. It leaks nothing, because each panel's
    title already states its stratum.
    """
    rng = np.random.default_rng(int(seed))
    if not block_by_stratum:
        return cells_df.iloc[rng.permutation(len(cells_df))].reset_index(drop=True)
    order = []
    for stratum in STRATA:                       # mid-canal, then near-wall
        idx = np.where(cells_df["stratum"].to_numpy() == stratum)[0]
        order.append(idx[rng.permutation(len(idx))])
    rest = np.where(~cells_df["stratum"].isin(STRATA).to_numpy())[0]
    if rest.size:
        order.append(rest[rng.permutation(len(rest))])
    return cells_df.iloc[np.concatenate(order)].reset_index(drop=True)


def subset_for_second_adjudicator(cells_df, *, n, seed=0, stratum="mid-canal"):
    """A random, BLANKED sample of an already-adjudicated grid, for a second reader.

    Cohen's kappa needs the same cells judged twice, independently. The word that does the
    work is *independently*: ``truth`` AND ``notes`` are blanked, because a visible verdict
    turns kappa into a measure of obedience — which is worse than no measurement, since it
    still produces a number.

    ``notes`` is blanked for the same reason as ``truth``. It holds free text and the
    ``straddle`` marker, either of which tells the second reader what the first one saw.

    Only cells the first adjudicator ACTUALLY judged are eligible: a blank cell yields no
    pair, so sampling one spends a contact-sheet panel and returns nothing.

    Defaults to ``mid-canal``. ``near-wall`` runs ~90% ``unassessable`` on these reaches,
    so including it buys agreement for free and flatters kappa; pass ``stratum="all"`` to
    override deliberately.

    Geometry and ``cell_id`` are carried through untouched — the same id has to mean the
    same patch of canal, or ``confusion --kappa-cells`` joins two different measurements.
    Returned in shuffled order, for the reason in :func:`shuffled`.
    """
    n = int(n)
    if n <= 0:
        raise ValueError(f"n must be positive, got {n}")
    if stratum not in ("mid-canal", "near-wall", "all"):
        raise ValueError(f"stratum must be one of mid-canal/near-wall/all, got {stratum!r}")

    pool = cells_df.copy(deep=True)
    # Via normalise_truth, NOT ad-hoc string work: a blanked column round-trips through
    # CSV as float NaN, and `Series([nan]).astype(str)` PRESERVES the NaN rather than
    # yielding "nan", so a string test silently counts unjudged cells as judged.
    pool = pool.loc[pool["truth"].map(normalise_truth).notna()]
    if stratum != "all":
        pool = pool.loc[pool["stratum"] == stratum]
    if pool.empty:
        raise ValueError(
            f"no adjudicated {stratum!r} cells to sample — the grid is unadjudicated, "
            "or every verdict is blank")

    take = min(n, len(pool))
    rng = np.random.default_rng(int(seed))
    out = pool.iloc[rng.permutation(len(pool))[:take]].copy()
    out["truth"] = ""
    out["notes"] = ""
    return out.reset_index(drop=True)[list(CELL_COLUMNS)]


def build_sheets(run_dir, cells_df, out_dir, *, per_page=24, seed=0, context_m=1.5,
                 dpi=160):
    """Paginated contact sheets of raw mosaic crops, one panel per cell.

    Deliberately draws NO detection boxes and NO label polygons. ``cells_df`` must
    already be in the order it will be adjudicated in (pass :func:`shuffled`), because
    the CSV row order and the panel order have to correspond for the operator to fill
    the file by scanning a page.

    Three things make the panels judgeable rather than merely visible:

    * **Every panel is oriented with the boat track at the BOTTOM.** Starboard crops are
      flipped vertically to achieve it. The positive-class test is "bright return with
      an acoustic shadow extending AWAY from the track", and with port and starboard
      cells shuffled together the adjudicator cannot apply that test unless the
      direction is constant.
    * **The cell itself is outlined**, because the crop carries ``context_m`` of
      surrounding bed and without the outline the verdict is about the crop rather than
      about the cell.
    * **The title states the stratum and the cell's true size**, so a 5 x 1.25 m
      near-wall strip and a 5 x 5 m mid-canal block are not mistaken for the same view
      at the same scale.
    """
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle

    from zanjerobot.core.plotting import SONAR_CMAP

    run_dir, out_dir = Path(run_dir), Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    meta = ovf.load_frame_meta(run_dir)
    mosaic = ovf.load_frame_mosaic(run_dir)
    s_min, n_min = float(meta["s_min"]), float(meta["n_min"])
    px = float(meta["pixel_size_m"])
    nz = mosaic[mosaic > 0]
    vmin = float(np.percentile(nz, 5)) if nz.size else 0.0
    vmax = float(np.percentile(nz, 95)) if nz.size else 1.0

    paths, n_pages = [], max(int(np.ceil(len(cells_df) / per_page)), 1)
    for page in range(n_pages):
        chunk = cells_df.iloc[page * per_page:(page + 1) * per_page]
        ncol = 4
        nrow = max(int(np.ceil(len(chunk) / ncol)), 1)
        fig, axes = plt.subplots(nrow, ncol, figsize=(12, 2.9 * nrow), squeeze=False)
        for ax in axes.ravel():
            ax.axis("off")
        for k, (_, c) in enumerate(chunk.iterrows()):
            ax = axes[k // ncol][k % ncol]
            n_a, n_b = min(c["n_lo"], c["n_hi"]), max(c["n_lo"], c["n_hi"])
            c0 = max(int((c["s_lo"] - context_m - s_min) / px), 0)
            c1 = min(int((c["s_hi"] + context_m - s_min) / px), mosaic.shape[1])
            r0 = max(int((n_a - context_m - n_min) / px), 0)
            r1 = min(int((n_b + context_m - n_min) / px), mosaic.shape[0])
            if c1 <= c0 or r1 <= r0:
                ax.set_title(f"{c['cell_id']}  (no data)", fontsize=7)
                continue
            tile = mosaic[r0:r1, c0:c1]
            ext_s0, ext_s1 = s_min + c0 * px, s_min + c1 * px
            ext_n0, ext_n1 = n_min + r0 * px, n_min + r1 * px

            # Track at the bottom for EVERY panel. Port cells (n > 0) already have the
            # track below them; starboard cells are mirrored so the shadow-direction
            # test reads the same way on every panel of every page.
            if str(c["side"]) == "starboard":
                tile = tile[::-1, :]
                lo_plot, hi_plot = -ext_n1, -ext_n0
                cell_lo, cell_hi = -n_b, -n_a
            else:
                lo_plot, hi_plot = ext_n0, ext_n1
                cell_lo, cell_hi = n_a, n_b

            ax.imshow(tile, cmap=SONAR_CMAP, origin="lower",
                      extent=[ext_s0, ext_s1, lo_plot, hi_plot],
                      vmin=vmin, vmax=vmax, aspect="equal", interpolation="nearest")
            ax.add_patch(Rectangle((c["s_lo"], cell_lo), c["s_hi"] - c["s_lo"],
                                   cell_hi - cell_lo, fill=False, edgecolor="#00e5ff",
                                   lw=1.0, ls="--"))
            ax.set_xlim(ext_s0, ext_s1)
            ax.set_ylim(lo_plot, hi_plot)
            tag = "wall" if c["stratum"] == "near-wall" else "mid"
            ax.set_title(f"{c['cell_id']}  [{tag}]  "
                         f"{c['s_hi'] - c['s_lo']:.0f}x{n_b - n_a:.1f} m",
                         fontsize=7)
            ax.axis("off")
        fig.suptitle(
            f"{run_dir.name} — adjudication sheet {page + 1}/{n_pages}   "
            f"(seed {seed})\n"
            f"truth: O = object, B = background, X = not assessable (wall return / "
            f"dropout).  MAJORITY rule — mark O only if most of the object sits inside "
            f"the dashed box.\n"
            f"notes: S = straddle — ONLY if the object lies across the box edge and "
            f"your verdict would flip had the box moved half a metre.\n"
            f"Do NOT note canal-wall cells: the [wall] tag already records that.\n"
            f"BOAT TRACK IS AT THE BOTTOM of every panel — an object's shadow points "
            f"UP, away from it.",
            fontsize=9)
        p = out_dir / f"adjudication_sheet_p{page + 1:02d}.png"
        fig.savefig(p, dpi=dpi, bbox_inches="tight")
        plt.close(fig)
        paths.append(p)
    return paths
