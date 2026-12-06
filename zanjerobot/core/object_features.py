"""Subsystem 3 — sidescan OBJECT feature extraction (raw ping x sample frame).

See docs/superpowers/specs/2026-08-07-sidescan-object-feature-extraction-design.md.
Pure numpy + scipy.stats + skimage + matplotlib.path + CenterlineFrame.
"""
import csv
import json
from collections import namedtuple
from pathlib import Path

import numpy as np
from scipy.stats import kurtosis as _kurtosis, skew as _skew, rankdata as _rankdata

from zanjerobot.core.georef import col_ground_range, pixel_to_latlon

_EPS = 1e-6


def save_ping_geometry(out_dir, *, lat, lon, heading, depth, max_range, max_ground_range):
    """Persist the per-ping geometry sub-3 needs (single source of truth).

    ``heading`` MUST be the smoothed heading run_sidescan used to place returns.
    Written to ``<out_dir>/sidescan_pings.npz``. Returns the path.
    """
    out_dir = Path(out_dir)
    path = out_dir / "sidescan_pings.npz"
    np.savez(path,
             lat=np.asarray(lat, float), lon=np.asarray(lon, float),
             heading=np.asarray(heading, float), depth=np.asarray(depth, float),
             max_range=np.asarray(max_range, float),
             max_ground_range=np.float64(max_ground_range))
    return path


def load_ping_geometry(run_dir):
    """Load the per-ping geometry sidecar for a run. Raises FileNotFoundError if absent."""
    path = Path(run_dir) / "03_sidescan" / "sidescan_pings.npz"
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found — re-run run_sidescan to persist the ping geometry "
            "sidecar before extracting features.")
    z = np.load(path)
    return {"lat": z["lat"], "lon": z["lon"], "heading": z["heading"],
            "depth": z["depth"], "max_range": z["max_range"],
            "max_ground_range": float(z["max_ground_range"])}


def first_order_features(vals):
    """mean/std/skew/kurtosis of a flat set of backscatter samples."""
    v = np.asarray(vals, float).ravel()
    if v.size == 0:
        return {"mean": np.nan, "std": np.nan, "skew": np.nan, "kurtosis": np.nan}
    return {"mean": float(v.mean()), "std": float(v.std()),
            "skew": float(_skew(v)) if v.size > 2 else 0.0,
            "kurtosis": float(_kurtosis(v)) if v.size > 3 else 0.0}


def _longest_interior_below_run(row_vals, row_valid, thr):
    """Longest run of consecutive valid samples < thr that does NOT end at the row's
    outermost valid column (the trim boundary). Columns are nadir->outward."""
    vi = np.where(row_valid)[0]
    if vi.size == 0:
        return 0
    last_valid = int(vi[-1])
    best = run = 0
    end_c = -1
    for c in range(len(row_vals)):
        if row_valid[c] and row_vals[c] < thr:
            run += 1
            end_c = c
        else:
            if run > 0 and end_c != last_valid:
                best = max(best, run)
            run = 0
    if run > 0 and end_c != last_valid:      # trailing run, only if it didn't reach boundary
        best = max(best, run)
    return best


def shadow_highlight_features(win, valid, m_per_sample, k_shadow=0.5, order_k_m=0.5):
    """Primary object descriptors on one window (cols ordered nadir->outward).

    ``order_k_m`` is the directional-ordering reach in METRES, converted to samples
    via ``m_per_sample``. It used to be a bare sample count (5), which at this
    sonar's 1.064 cm/sample compared 5.3 cm either side of the peak against a
    highlight->shadow signature spanning 0.5-2 m. The score is the MEDIAN of
    per-row scores, not the score of the window's single brightest row: one bright
    row is a speckle, an object darkens the rows around it too.
    """
    win = np.asarray(win, float)
    valid = np.asarray(valid, bool)
    v = win[valid]
    nan = {k: np.nan for k in ("bg_median", "highlight_p95", "highlight_ratio",
                               "shadow_p05", "frac_below", "shadow_run_m", "order_score")}
    if v.size == 0:
        return nan
    bg = float(np.median(v))
    p95 = float(np.percentile(v, 95))
    p05 = float(np.percentile(v, 5))
    thr = k_shadow * bg
    frac_below = float(np.mean(v < thr))
    best_run = 0
    for r in range(win.shape[0]):
        best_run = max(best_run, _longest_interior_below_run(win[r], valid[r], thr))
    # order_score: median of per-row (after-peak / before-peak) brightness ratios.
    #
    # DEAD FEATURE. Measured 2026-08-13 at AUC 0.458 — marginally worse than chance,
    # against ~0.93 for the shadow features computed alongside it. Still computed and
    # still written to the CSV only because the 31-column feature schema is frozen
    # (dropping a column invalidates every features_*.csv and every model sidecar).
    # The directional highlight->shadow ordering it tries to capture is real; this
    # estimator of it is not. Retuning order_k_m below will not rescue it — that was
    # already done once (a bare 5-sample count became a metre-based reach) and the
    # feature stayed dead. Anything that replaces it needs a new pre-registered
    # hypothesis and a schema migration.
    # m_per_sample must be finite and positive before it can convert order_k_m to a
    # sample count: NaN defeats `max(m_per_sample, _EPS)` (every comparison against
    # NaN is False, so max keeps the NaN) and int(round(nan)) raises. A degenerate
    # measurement (NaN or 0 max_ground_range) has no usable metre scale, so treat it
    # as "undefined" -- NaN out -- rather than inventing an order_k from junk input;
    # that matches shadow_run_m's own behaviour on bad m_per_sample.
    if not np.isfinite(m_per_sample) or m_per_sample <= 0:
        order_score = float("nan")
    else:
        order_k = max(1, int(round(order_k_m / m_per_sample)))
        scores = []
        for r in range(win.shape[0]):
            row, rvalid = win[r], valid[r]
            if not rvalid.any():
                continue
            fc = int(np.argmax(np.where(rvalid, row, -np.inf)))
            down = row[fc + 1: fc + 1 + order_k]; downv = rvalid[fc + 1: fc + 1 + order_k]
            up = row[max(0, fc - order_k): fc]; upv = rvalid[max(0, fc - order_k): fc]
            down_mean = float(down[downv].mean()) if downv.any() else bg
            up_mean = float(up[upv].mean()) if upv.any() else bg
            scores.append(down_mean / (up_mean + _EPS))
        order_score = float(np.median(scores)) if scores else float("nan")
    return {"bg_median": bg, "highlight_p95": p95,
            "highlight_ratio": p95 / (bg + _EPS), "shadow_p05": p05,
            "frac_below": frac_below, "shadow_run_m": best_run * m_per_sample,
            "order_score": order_score}


_GLCM_NAN = {k: np.nan for k in ("glcm_entropy", "glcm_homogeneity", "glcm_variance",
                                 "glcm_contrast", "glcm_energy", "glcm_correlation")}


def glcm_features(win, valid=None, *, levels=64, distance=5, angle=0.0, clip_lo, clip_hi):
    """GLCM/Haralick texture (Hamill 2018-style: d=5, theta=0, entropy/homogeneity/variance
    emphasized). Supporting layer only. NaN-safe on tiny/degenerate windows.

    ``valid`` (optional bool mask, same shape): invalid cells — zero-fill from the
    geometric correction / trim, NOT real returns — are replaced with the valid
    samples' median before quantization, so no-data can't masquerade as dark texture
    (the same confound the raw-frame decision avoids for the shadow features)."""
    from skimage.feature import graycomatrix, graycoprops
    a = np.asarray(win, float)
    if a.ndim != 2 or min(a.shape) < distance + 1 or clip_hi <= clip_lo:
        return dict(_GLCM_NAN)
    if valid is not None:
        valid = np.asarray(valid, bool)
        if not valid.any():
            return dict(_GLCM_NAN)
        a = np.where(valid, a, np.median(a[valid]))
    q = np.clip((a - clip_lo) / (clip_hi - clip_lo), 0.0, 1.0)
    q = np.rint(q * (levels - 1)).astype(np.uint8)
    if q.max() == q.min():
        return dict(_GLCM_NAN)
    glcm = graycomatrix(q, distances=[distance], angles=[angle], levels=levels,
                        symmetric=True, normed=True)
    P = glcm[:, :, 0, 0]
    nz = P[P > 0]
    entropy = float(-(nz * np.log(nz)).sum())
    idx = np.arange(levels)
    mu = float((idx[:, None] * P).sum())
    variance = float(((idx[:, None] - mu) ** 2 * P).sum())
    return {"glcm_entropy": entropy, "glcm_homogeneity": float(graycoprops(glcm, "homogeneity")[0, 0]),
            "glcm_variance": variance, "glcm_contrast": float(graycoprops(glcm, "contrast")[0, 0]),
            "glcm_energy": float(graycoprops(glcm, "energy")[0, 0]),
            "glcm_correlation": float(graycoprops(glcm, "correlation")[0, 0])}


Window = namedtuple("Window", "ping_lo ping_hi side cols gr_center samp_start samp_end")

_M_PER_DEG_LAT = 111_320.0


def cumulative_along_track_m(lat, lon):
    lat = np.asarray(lat, float); lon = np.asarray(lon, float)
    if lat.size == 0:
        return np.zeros(0)
    mlat = _M_PER_DEG_LAT
    mlon = _M_PER_DEG_LAT * np.cos(np.radians(np.nanmean(lat)))
    dx = np.diff(lon) * mlon; dy = np.diff(lat) * mlat
    step = np.hypot(dx, dy)
    return np.concatenate([[0.0], np.cumsum(step)])


def iter_windows(cum_dist_m, cutoff_range_m, max_ground_range, n_samples, *,
                 window_m=2.0, range_m=2.0, stride_frac=0.5, nadir_blank_m=0.3,
                 min_pings=3):
    """Yield per-side metre-windows within the trim. Columns ordered nadir->outward."""
    cum = np.asarray(cum_dist_m, float)
    cutoff = np.asarray(cutoff_range_m, float)
    gr, side_sign = col_ground_range(n_samples, max_ground_range)
    sides = {"port": np.where(side_sign < 0)[0], "starboard": np.where(side_sign > 0)[0]}
    # order each side's columns nadir->outward (increasing ground range)
    for s in sides:
        sides[s] = sides[s][np.argsort(gr[sides[s]])]
    stride = max(window_m * stride_frac, 1e-3)
    total = float(cum[-1]) if cum.size else 0.0
    d0 = 0.0
    while d0 <= total:
        band = np.where((cum >= d0) & (cum < d0 + window_m))[0]
        if band.size >= min_pings:
            ping_lo, ping_hi = int(band.min()), int(band.max()) + 1
            for side, cols_side in sides.items():
                col_idx = 0 if side == "port" else 1
                # conservative in-canal extent = nearest ping's wall in the band
                side_cut = np.nanmin(cutoff[band, col_idx]) if np.isfinite(
                    cutoff[band, col_idx]).any() else max_ground_range
                r_stride = max(range_m * stride_frac, 1e-3)
                r0 = nadir_blank_m
                while r0 < side_cut - 1e-9:
                    r1 = min(r0 + range_m, side_cut)
                    cols = cols_side[(gr[cols_side] >= r0) & (gr[cols_side] < r1)]
                    if cols.size:
                        yield Window(ping_lo, ping_hi, side, cols,
                                     float((r0 + r1) / 2.0),
                                     int(cols.min()), int(cols.max()))
                    if r1 >= side_cut - 1e-9:
                        break
                    r0 += r_stride
        d0 += stride


def window_centroid_latlon(win, lat, lon, heading, gr):
    cp = (win.ping_lo + win.ping_hi) // 2
    cp = min(cp, len(lat) - 1)
    return pixel_to_latlon(float(lat[cp]), float(lon[cp]), float(heading[cp]),
                           float(gr), win.side)


def load_label_polys(labels_path):
    from matplotlib.path import Path as MplPath
    with open(labels_path) as f:
        gj = json.load(f)
    polys = []
    for feat in gj.get("features", []):
        geom = feat.get("geometry") or {}
        if geom.get("type") != "Polygon":
            continue
        ring = geom.get("coordinates", [[]])[0]
        if len(ring) < 3:
            continue
        props = feat.get("properties") or {}
        polys.append({"path": MplPath([(float(x), float(y)) for x, y in ring]),
                      "cls": props.get("class"), "group": props.get("group")})
    return polys


def label_index_for_centroid(lat, lon, label_polys):
    """Index into ``label_polys`` of the polygon owning this centroid, or None.

    Object polygons take precedence over background, so an object drawn inside a
    background region wins. This is the ONE implementation of that rule:
    :func:`label_for_centroid` delegates to it, and subsystem 4 reuses it to recover
    polygon ids without adding a column to the frozen feature schema.
    """
    pt = (float(lon), float(lat))                       # GeoJSON order
    for want in ("object", "background"):
        for i, p in enumerate(label_polys):
            if p["cls"] == want and p["path"].contains_point(pt):
                return i
    return None


def label_for_centroid(lat, lon, label_polys):
    i = label_index_for_centroid(lat, lon, label_polys)
    if i is None:
        return None
    return (label_polys[i]["cls"], label_polys[i]["group"])


_PROVENANCE = ["run", "side", "ping_start", "ping_end", "samp_start", "samp_end",
               "centroid_lat", "centroid_lon", "s_along"]
_CONTEXT = ["depth", "ground_range", "n_signed"]
_FIRST = ["mean", "std", "skew", "kurtosis"]
_SHADOW = ["bg_median", "highlight_p95", "highlight_ratio", "shadow_p05",
           "frac_below", "shadow_run_m", "order_score"]
_GLCM = ["glcm_entropy", "glcm_homogeneity", "glcm_variance", "glcm_contrast",
         "glcm_energy", "glcm_correlation"]
# Along-track background-subtracted extremes (see alongtrack_background).
_RESID = ["resid_min", "resid_max", "resid_contrast"]
FEATURE_COLUMNS = (_PROVENANCE + _CONTEXT + _FIRST + _SHADOW + _GLCM + _RESID
                   + ["class", "group"])


ALONGTRACK_SPAN_M = 30.0


def alongtrack_background(img, ping_lo, ping_hi, cols, half_span_pings):
    """Mean return per COLUMN over a +/-``half_span_pings`` window of pings.

    A canal-wall return is CONTINUOUS along track at a roughly fixed cross-range, so
    its per-column mean equals itself and subtracting this cancels it. A discrete
    object occupies a small fraction of the span, so its highlight and shadow survive.
    Every existing feature is computed inside one 2 m x 2 m window and therefore cannot
    see along-track continuity at all — which is why the detector cannot tell a wall
    band from an object (measured: its own p_max separates them at AUC 0.47, chance).

    Computed PER WINDOW rather than as a whole-image residual on purpose: the corrected
    sidescan is 0.8-1.7 GB per run, and materialising several float temporaries of that
    size is the memory blow-up ``canal_frame.project`` already had to be chunked to
    avoid.

    Samples of 0 are "no return", not a dark return, and are excluded — averaging them
    in would drag the background toward zero and turn every dropout into a spurious
    highlight. A column with no valid sample in the span yields NaN.
    """
    lo = max(int(ping_lo) - int(half_span_pings), 0)
    hi = min(int(ping_hi) + int(half_span_pings), img.shape[0])
    strip = img[lo:hi][:, cols]
    valid = strip > 0
    count = valid.sum(axis=0)
    total = np.where(valid, strip, 0.0).sum(axis=0)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(count > 0, total / np.maximum(count, 1), np.nan)


BACKGROUND_PING_SAMPLES = 60


def alongtrack_background_at_offset(img, gr, side_cols, n_track, ping_lo, ping_hi,
                                    cols, sgn, half_span_pings,
                                    max_samples=BACKGROUND_PING_SAMPLES):
    """Mean return at CONSTANT CENTERLINE OFFSET over +/-``half_span_pings`` of track.

    To average a structure away you must average along the axis on which it is
    CONSTANT. The canal wall is a physical thing at a fixed distance from the
    centerline, so it is constant in cross-canal offset ``n`` and moves in ground range
    as the boat wanders — measured at a median of 2.4 m within a 30 m span, against a
    band roughly 1 m wide. Averaging at a fixed sample COLUMN (the earlier
    :func:`alongtrack_background`) therefore smears wall across bed and cancels
    nothing; that mistake cost a full extract/train cycle.

    The features themselves stay in boat coordinates — the highlight-then-shadow
    signature IS sensor geometry and resampling it into the canal frame would blur it.
    Only the background being subtracted is canal-referenced.

    ``sgn`` is +1 when this side maps to increasing ``n`` and -1 otherwise; the caller
    derives it from the window's own projected offset rather than assuming a heading.
    Pings are subsampled to at most ``max_samples`` across the span — a 60-sample mean
    is ample and the full span can be ~900 pings.
    """
    n_track = np.asarray(n_track, float)
    centre = min((int(ping_lo) + int(ping_hi)) // 2, n_track.size - 1)
    n0 = n_track[centre] + float(sgn) * gr[cols]                       # (C,)
    lo = max(int(ping_lo) - int(half_span_pings), 0)
    hi = min(int(ping_hi) + int(half_span_pings), img.shape[0])
    step = max(1, (hi - lo) // int(max_samples))
    ps = np.arange(lo, hi, step)
    if ps.size == 0 or cols.size == 0:
        return np.full(np.shape(cols), np.nan, float)
    g_req = float(sgn) * (n0[None, :] - n_track[ps][:, None])          # (P, C)
    gs = gr[side_cols]                                                 # nadir -> outward
    # NEAREST column, not searchsorted's insertion point: the band occupies one column
    # and an off-by-one lands beside it, which showed up as the background recovering
    # only ~88% of the band's amplitude.
    j = np.searchsorted(gs, g_req)
    jl = np.clip(j - 1, 0, gs.size - 1)
    jr = np.clip(j, 0, gs.size - 1)
    j = np.where(np.abs(gs[jl] - g_req) <= np.abs(gs[jr] - g_req), jl, jr)
    half = (gs[1] - gs[0]) / 2.0 if gs.size > 1 else 0.0
    inside = np.isfinite(g_req) & (g_req >= gs[0] - half) & (g_req <= gs[-1] + half)
    vals = img[ps[:, None], side_cols[j]]
    ok = inside & (vals > 0)
    count = ok.sum(axis=0)
    total = np.where(ok, vals, 0.0).sum(axis=0)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(count > 0, total / np.maximum(count, 1), np.nan)


def residual_features(block, valid, bg):
    """Extremes of the background-subtracted window: shadow depth, highlight height.

    ``resid_min`` is the deepest residual (an object's acoustic shadow once the
    along-track band is removed) and is the strongest of the three — on the dirty1
    adjudication it separates true from false detections at AUC 0.74.
    """
    r = np.asarray(block, float) - np.asarray(bg, float)[None, :]
    v = r[valid & np.isfinite(r)]
    if v.size == 0:
        return {"resid_min": float("nan"), "resid_max": float("nan"),
                "resid_contrast": float("nan")}
    lo, hi = float(v.min()), float(v.max())
    return {"resid_min": lo, "resid_max": hi, "resid_contrast": hi - lo}


def extract_features(run_dir, labels_path, *, frame=None, window_m=2.0, range_m=2.0,
                     stride_frac=0.5, k_shadow=0.5, glcm_levels=64, glcm_distance=5,
                     nadir_blank_m=0.3, min_samples=16, all_windows=False):
    """Per-window object features for one run: one row per labeled window, or —
    with ``all_windows=True`` — one row per every window in the trim regardless of
    label (the scoring table; ``class``/``group`` are blank on the unlabeled rows).

    ``nadir_blank_m`` defaults to 0.3 to match ``zanjerobot_config.yaml`` /
    ``SideScanConfig`` — this used to default to 0.5 here and in the CLI while the
    config said 0.3, so the table on disk and a CLI re-extract were built on grids
    offset by ~18 samples (~0.19 m).

    ``all_windows=True`` also emits windows that match no label polygon, with
    ``class`` and ``group`` blank. Every other column and the window geometry come
    from the identical code path — the flag changes only whether the unlabeled
    branch drops the row — so a scored window and a trained window are the same
    window (locked decision 1).
    """
    run_dir = Path(run_dir)
    img = np.load(run_dir / "03_sidescan" / "sidescan_corrected.npy")
    cutoff = np.load(run_dir / "03_sidescan" / "cutoff_range.npy")
    geom = load_ping_geometry(run_dir)
    lat, lon, heading = geom["lat"], geom["lon"], geom["heading"]
    depth, mgr = geom["depth"], geom["max_ground_range"]
    n_pings, n_samples = img.shape
    gr, _ = col_ground_range(n_samples, mgr)
    m_per_sample = mgr / max(n_samples // 2, 1)
    cum = cumulative_along_track_m(lat, lon)
    label_polys = load_label_polys(labels_path)
    run_id = run_dir.name
    # global quantization range for GLCM (run-wide p1-p99 of in-trim positive backscatter)
    in_trim = img[img > 0]
    clip_lo = float(np.percentile(in_trim, 1)) if in_trim.size else 0.0
    clip_hi = float(np.percentile(in_trim, 99)) if in_trim.size else 1.0
    # Half-span in PINGS covering ALONGTRACK_SPAN_M of track, from this run's own
    # median ping spacing — spacing varies with speed, so a fixed ping count would
    # cover a different distance on every run.
    step = float(np.median(np.diff(cum))) if cum.size > 1 else 0.0
    half_span_pings = int(max(round(0.5 * ALONGTRACK_SPAN_M / step), 1)) if step > 0 else 1
    # The background is subtracted at a constant CENTERLINE offset, so it needs the
    # track's own cross-canal position per ping. Without a frame there is no such
    # axis and the residual features are left NaN rather than computed on the wrong
    # one — which is exactly the defect that cost an extract/train cycle.
    n_track = None
    if frame is not None:
        _, n_track = frame.project(lat, lon)
    side_cols_by_side = {}
    for _side, _sign in (("port", -1), ("starboard", 1)):
        _c = np.where(np.sign(col_ground_range(n_samples, mgr)[1]) == _sign)[0]
        side_cols_by_side[_side] = _c[np.argsort(gr[_c])]
    rows = []
    for w in iter_windows(cum, cutoff, mgr, n_samples, window_m=window_m,
                          range_m=range_m, stride_frac=stride_frac,
                          nadir_blank_m=nadir_blank_m):
        clat, clon = window_centroid_latlon(w, lat, lon, heading, w.gr_center)
        label = label_for_centroid(clat, clon, label_polys)
        if label is None:
            if not all_windows:
                continue
            cls, group = "", ""          # scoring row: no ground truth
        else:
            cls, group = label
        block = img[w.ping_lo:w.ping_hi][:, w.cols]                 # cols already nadir->outward
        side_col = 0 if w.side == "port" else 1
        pcut = cutoff[w.ping_lo:w.ping_hi, side_col][:, None]       # per-ping wall (m)
        grcols = gr[w.cols][None, :]
        valid = (block > 0) & (grcols >= nadir_blank_m) & (
            ~np.isfinite(pcut) | (grcols <= pcut))
        if int(valid.sum()) < min_samples:      # sliver window (wall/run end) -> noise stats
            continue
        sh = shadow_highlight_features(block, valid, m_per_sample, k_shadow=k_shadow)
        fo = first_order_features(block[valid])
        gl = glcm_features(block, valid, levels=glcm_levels, distance=glcm_distance,
                           clip_lo=clip_lo, clip_hi=clip_hi)
        s_along = n_signed = np.nan
        if frame is not None:
            s_arr, n_arr = frame.project(np.array([clat]), np.array([clon]))
            s_along, n_signed = float(s_arr[0]), float(n_arr[0])
        if n_track is None or not np.isfinite(n_signed):
            rf = {"resid_min": np.nan, "resid_max": np.nan, "resid_contrast": np.nan}
        else:
            centre = min((w.ping_lo + w.ping_hi) // 2, n_track.size - 1)
            # Which way this side maps to n, taken from the window's OWN projected
            # offset rather than assumed from a heading: a run driven down decreasing
            # s flips the mapping, and assuming it would silently mirror the lookup.
            delta = n_signed - float(n_track[centre])
            sgn = 1.0 if delta >= 0 else -1.0
            bg_cols = alongtrack_background_at_offset(
                img, gr, side_cols_by_side[w.side], n_track,
                w.ping_lo, w.ping_hi, w.cols, sgn, half_span_pings)
            rf = residual_features(block, valid, bg_cols)
        row = {"run": run_id, "side": w.side, "ping_start": w.ping_lo,
               "ping_end": w.ping_hi, "samp_start": w.samp_start, "samp_end": w.samp_end,
               "centroid_lat": clat, "centroid_lon": clon, "s_along": s_along,
               "depth": float(np.nanmean(depth[w.ping_lo:w.ping_hi])),
               "ground_range": w.gr_center, "n_signed": n_signed,
               **fo, **sh, **gl, **rf,
               "class": cls, "group": group}
        rows.append(row)
    return rows


PREVIEW_COLUMNS = ["side", "class", "centroid_lat", "centroid_lon", "ground_range",
                   "highlight_ratio", "order_score", "shadow_run_m", "frac_below",
                   "glcm_entropy"]


def feature_table_preview(csv_path, group=None, n=10):
    """First ``n`` rows of ``csv_path`` (optionally scoped to one ``group``), as
    a list of dicts over :data:`PREVIEW_COLUMNS` — raw CSV strings (not parsed),
    for a quick-look report table. ``[]`` if the file doesn't exist."""
    csv_path = Path(csv_path)
    if not csv_path.exists():
        return []
    rows = []
    with open(csv_path, newline="") as f:
        for row in csv.DictReader(f):
            if group is not None and row.get("group") != group:
                continue
            rows.append({k: row.get(k, "") for k in PREVIEW_COLUMNS})
            if len(rows) >= n:
                break
    return rows


#: Columns the object-vs-background signal check reports on. ``order_score`` is
#: retained here on purpose: it is a DEAD feature (AUC 0.458, see
#: shadow_highlight_features) and keeping it in the check is what keeps that visible
#: on every new corpus, rather than a claim that it should separate.
SIGNAL_CHECK_COLUMNS = ("highlight_ratio", "order_score", "shadow_run_m", "frac_below")


def _univariate_auc(pos, neg):
    """Rank-based (Mann-Whitney) separability AUC between two 1-D samples.

    AUC = P(a random ``pos`` value ranks above a random ``neg`` value), ties
    averaged; folded to ``max(auc, 1-auc)`` so it measures *separability*
    regardless of which class is larger (0.5 = none, 1.0 = perfect). NaN if
    either side is empty. Threshold-free and robust to the 10:1 class imbalance,
    which comparing means is not."""
    pos = np.asarray(pos, float); pos = pos[np.isfinite(pos)]
    neg = np.asarray(neg, float); neg = neg[np.isfinite(neg)]
    if pos.size == 0 or neg.size == 0:
        return float("nan")
    r = _rankdata(np.concatenate([pos, neg]))
    auc = (r[:pos.size].sum() - pos.size * (pos.size + 1) / 2.0) / (pos.size * neg.size)
    return float(max(auc, 1.0 - auc))


def feature_signal_check(csv_path, group=None, features=SIGNAL_CHECK_COLUMNS):
    """Object-vs-background separation per feature, **sorted most-discriminative
    first**. Each entry: ``{"feature", "object", "background", "auc"}`` where
    object/background are the class means and ``auc`` is the univariate rank
    separability (:func:`_univariate_auc`; 0.5 = none, 0.7 useful, 0.9+ strong).
    ``[]`` when the file is missing or either class is absent.

    Sorting by AUC (not the design order) surfaces which features actually
    separate — means alone hide it, because a large mean gap on a high-variance
    feature can separate worse than a small gap on a tight one."""
    csv_path = Path(csv_path)
    if not csv_path.exists():
        return []
    by = {"object": {f: [] for f in features}, "background": {f: [] for f in features}}
    with open(csv_path, newline="") as fh:
        for row in csv.DictReader(fh):
            if group is not None and row.get("group") != group:
                continue
            cls = row.get("class")
            if cls not in by:
                continue
            for f in features:
                try:
                    v = float(row.get(f, ""))
                except (TypeError, ValueError):
                    continue
                if np.isfinite(v):
                    by[cls][f].append(v)
    out = []
    for f in features:
        obj = np.asarray(by["object"][f], float)
        bg = np.asarray(by["background"][f], float)
        if obj.size == 0 or bg.size == 0:
            continue
        out.append({"feature": f, "object": float(obj.mean()),
                    "background": float(bg.mean()), "auc": _univariate_auc(obj, bg)})
    out.sort(key=lambda r: (r["auc"] if np.isfinite(r["auc"]) else -1.0), reverse=True)
    return out


def feature_class_means(csv_path, group=None, columns=SIGNAL_CHECK_COLUMNS):
    """Mean of ``columns`` by class (optionally scoped to ``group``) — the
    object-vs-background signal check: object should show HIGHER
    highlight_ratio and LARGER shadow_run_m. It should NOT be expected to show a
    lower order_score: that feature measures dead (AUC 0.458) and its class means
    are reported to document that, not as a criterion to pass. Returns
    ``{class: {col: mean}}`` for classes present; blank/non-numeric cells are
    excluded from their column's mean rather than crashing it. ``{}`` if the
    file doesn't exist."""
    csv_path = Path(csv_path)
    if not csv_path.exists():
        return {}
    sums = {}
    counts = {}
    with open(csv_path, newline="") as f:
        for row in csv.DictReader(f):
            if group is not None and row.get("group") != group:
                continue
            cls = row.get("class")
            if cls is None:
                continue
            for col in columns:
                try:
                    v = float(row.get(col, ""))
                except (TypeError, ValueError):
                    continue
                sums.setdefault(cls, {}).setdefault(col, 0.0)
                counts.setdefault(cls, {}).setdefault(col, 0)
                sums[cls][col] += v
                counts[cls][col] += 1
    return {cls: {col: sums[cls][col] / counts[cls][col] for col in sums[cls]}
            for cls in sums}


def feature_class_counts(csv_path, group=None):
    """``{"object": n, "background": n}`` over ``csv_path`` rows, optionally scoped
    to one ``group``. ``{"object": 0, "background": 0}`` if the file doesn't exist."""
    csv_path = Path(csv_path)
    counts = {"object": 0, "background": 0}
    if not csv_path.exists():
        return counts
    with open(csv_path, newline="") as f:
        for row in csv.DictReader(f):
            if group is not None and row.get("group") != group:
                continue
            cls = row.get("class")
            if cls in counts:
                counts[cls] += 1
    return counts


WINDOWING_PARAMS = ("window_m", "range_m", "stride_frac", "nadir_blank_m",
                    "k_shadow", "glcm_levels", "glcm_distance")


def write_windowing_meta(out_csv, **params):
    """Write ``<out_csv's dir>/windows_meta.json``: the windowing geometry this
    extraction used (only the keys in :data:`WINDOWING_PARAMS`; anything else in
    ``params`` is ignored).

    This is the provenance record ``zanjerobot.ml.detect.score_run`` compares against
    the ``windowing`` block ``train-detector`` copies into the model sidecar, so a
    windows table extracted at a different ``--window-m``/``--range-m``/
    ``--stride-frac``/``--nadir-blank-m``/``--k-shadow``/``--glcm-levels``/
    ``--glcm-distance`` than the model was trained on can be caught before it
    scores silently against mis-scaled features. Written unconditionally by
    ``extract-features`` (labeled-corpus and ``--all-windows`` runs alike), and
    overwritten on each call — extractions feeding one accumulating table are
    assumed to share one windowing geometry (decision 1: a scored window and a
    trained window are the same window).
    """
    meta = {k: params[k] for k in WINDOWING_PARAMS if k in params}
    path = Path(out_csv).parent / "windows_meta.json"
    path.write_text(json.dumps(meta, indent=2))
    return path


def write_feature_rows(rows, out_csv, run_id):
    out_csv = Path(out_csv)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    existing = []
    if out_csv.exists():
        with open(out_csv, newline="") as f:
            existing = [r for r in csv.DictReader(f) if r.get("run") != run_id]
    with open(out_csv, "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=FEATURE_COLUMNS)
        wr.writeheader()
        for r in existing:
            wr.writerow({k: r.get(k, "") for k in FEATURE_COLUMNS})
        for r in rows:
            wr.writerow({k: r.get(k, "") for k in FEATURE_COLUMNS})
    return len(rows)
