"""Canal-centerline-referenced sidescan frame.

Re-references sidescan returns into canal-following coordinates: along-canal
distance ``s`` vs signed cross-canal offset ``n`` (n=0 = canal centerline,
n>0 = left of the increasing-s travel direction). See
docs/superpowers/specs/2026-08-04-canal-centerline-sidescan-figure-design.md.
"""

import json
import logging
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from zanjerobot.core.geometry import to_local_enu, from_local_enu
from zanjerobot.core.georef import iter_sidescan_returns
from zanjerobot.core.plotting import SONAR_CMAP, save_figure

logger = logging.getLogger(__name__)

#: Points per :meth:`CenterlineFrame.project` chunk. At 2^22 the per-segment
#: ``(chunk, 2)`` float64 temporaries are ~67 MB each — small enough to stay
#: resident for a 141.7M-return mosaic, large enough that the Python-level loop
#: overhead stays negligible against the numpy work.
PROJECT_CHUNK = 1 << 22

#: Pings per :func:`bin_canal_mosaic_streaming` block. 4096 pings x ~2.8k samples
#: is ~11M returns per block — a few hundred MB of working set, against ~13 GB if
#: the whole cloud is materialised at once.
PING_CHUNK = 4096


class CenterlineFrame:
    """Project ground points onto a polyline centerline to canal coords (s, n).

    The centerline is an ordered polyline of lat/lon vertices. ``s`` is the
    cumulative arc length to the foot of the nearest-segment perpendicular;
    ``n`` is the signed perpendicular distance to that segment, positive to the
    LEFT of the increasing-s direction. A straight reach is simply a 2-vertex
    polyline (single segment). Signed n is well-defined for straight and gently
    curved centerlines; on the inside of sharp bends it is ambiguous.
    """

    def __init__(self, poly_lat, poly_lon, lat0, lon0):
        self.lat0 = float(lat0)
        self.lon0 = float(lon0)
        e, nn = to_local_enu(np.asarray(poly_lat, float),
                            np.asarray(poly_lon, float), self.lat0, self.lon0)
        self.V = np.column_stack([np.atleast_1d(e), np.atleast_1d(nn)])  # (m, 2)
        if len(self.V) < 2:
            raise ValueError("centerline polyline needs at least 2 vertices")
        self.seg_start = self.V[:-1]                       # (S, 2)
        self.seg_vec = self.V[1:] - self.V[:-1]            # (S, 2)
        seg_len2 = (self.seg_vec ** 2).sum(axis=1)         # (S,)
        self.seg_len2 = np.where(seg_len2 == 0, 1e-12, seg_len2)
        self.seg_len = np.sqrt(self.seg_len2)
        self.cum_len = np.concatenate([[0.0], np.cumsum(self.seg_len)])  # (m,)
        seg_dir = self.seg_vec / self.seg_len[:, None]
        self.seg_leftnorm = np.column_stack([-seg_dir[:, 1], seg_dir[:, 0]])  # (S,2)

    def project(self, lat, lon, return_dist=False, chunk_size=PROJECT_CHUNK):
        """Return (s, n) arrays for the given lat/lon points.

        With ``return_dist=True`` also returns the true nearest-segment Euclidean
        distance as a third array. ``dist == |n|`` for points whose foot is on a
        segment interior, but ``dist > |n|`` for points past the polyline ends
        (where the signed perpendicular ``n`` collapses) — use ``dist`` for a
        capsule-shaped "inside the canal" test that doesn't leak past the ends.

        Points are processed in chunks of ``chunk_size``, and the segment loop runs
        inside each chunk. It used to run over the whole cloud at once: every
        iteration then allocated full-length ``(P, 2)`` temporaries (``diff``,
        ``foot``, ``dvec``), which is fine for a handful of points and fatal for a
        full-resolution mosaic. ``newsite_reach2_tile3_0707`` is 50,403 pings x 2,812
        samples = 141.7M returns, i.e. 2.27 GB per temporary and ~13 GB of churn
        per segment; on a 24 GB machine it exhausted swap and never finished.
        Chunking caps the temporaries at a few tens of MB regardless of cloud size.

        Each point's result depends only on that point, so the chunk size is a
        memory knob with no numerical effect — results are bit-identical to a
        single-pass run.
        """
        lat = np.atleast_1d(np.asarray(lat, float))
        lon = np.atleast_1d(np.asarray(lon, float))
        total = lat.size
        best_dist = np.empty(total)
        best_s = np.empty(total)
        best_n = np.empty(total)
        step = max(1, int(chunk_size))
        for start in range(0, total, step):
            stop = min(start + step, total)
            e, nn = to_local_enu(lat[start:stop], lon[start:stop],
                                 self.lat0, self.lon0)
            P = np.column_stack([e, nn])                    # (chunk, 2)
            c_dist = np.full(len(P), np.inf)
            c_s = np.zeros(len(P))
            c_n = np.zeros(len(P))
            for j in range(len(self.seg_vec)):
                A = self.seg_start[j]
                v = self.seg_vec[j]
                diff = P - A                                # (chunk, 2)
                u = np.clip((diff @ v) / self.seg_len2[j], 0.0, 1.0)
                foot = A + u[:, None] * v                   # (chunk, 2)
                dvec = P - foot                             # (chunk, 2)
                dist = np.sqrt((dvec ** 2).sum(axis=1))
                s_j = self.cum_len[j] + u * self.seg_len[j]
                n_j = dvec @ self.seg_leftnorm[j]
                upd = dist < c_dist
                c_dist[upd] = dist[upd]
                c_s[upd] = s_j[upd]
                c_n[upd] = n_j[upd]
            best_dist[start:stop] = c_dist
            best_s[start:stop] = c_s
            best_n[start:stop] = c_n
        if return_dist:
            return best_s, best_n, best_dist
        return best_s, best_n

    def unproject(self, s, n):
        """Inverse of project: canal (s, n) -> (lat, lon).

        ``s`` is clamped to the polyline's arc-length span. The segment is found
        by arc length; the foot at ``s`` is offset by ``n`` along that segment's
        left-normal, then mapped back to lat/lon. Accepts scalars or arrays.
        """
        s = np.atleast_1d(np.asarray(s, float))
        n = np.atleast_1d(np.asarray(n, float))
        s, n = np.broadcast_arrays(s, n)   # allow scalar s + array n (and vice versa)
        s_cl = np.clip(s, 0.0, self.cum_len[-1])
        j = np.searchsorted(self.cum_len, s_cl, side="right") - 1
        j = np.clip(j, 0, len(self.seg_vec) - 1)
        frac = (s_cl - self.cum_len[j]) / self.seg_len[j]
        foot = self.seg_start[j] + frac[:, None] * self.seg_vec[j]     # (P, 2)
        pt = foot + n[:, None] * self.seg_leftnorm[j]                  # (P, 2)
        return from_local_enu(pt[:, 0], pt[:, 1], self.lat0, self.lon0)


def load_centerline_geojson(path):
    """Load the first LineString from a GeoJSON as a (poly_lat, poly_lon) pair.

    GeoJSON coordinates are [lon, lat]. Returns None for a falsy/missing/unreadable
    path or a file with no LineString feature.
    """
    if not path or not Path(path).exists():
        return None
    try:
        with open(path) as f:
            gj = json.load(f)
    except (OSError, json.JSONDecodeError) as exc:
        logger.warning("  Could not load centerline GeoJSON: %s", exc)
        return None
    for feat in gj.get("features", []):
        geom = feat.get("geometry", {})
        if geom.get("type") == "LineString" and len(geom.get("coordinates", [])) >= 2:
            coords = np.asarray(geom["coordinates"], float)   # (m, 2) = [lon, lat]
            return coords[:, 1], coords[:, 0]
    return None


def bin_canal_mosaic(lats, lons, vals, frame, n_max, pixel_size_m):
    """Mean-bin georeferenced returns into an (s, n) canal raster.

    Row 0 = n = -n_max (use origin="lower" when rendering, so +n/left is at top).
    Returns (mosaic, (s_min, s_max), (-n_max, n_max)); drops |n|>n_max returns.
    """
    lats = np.asarray(lats, float)
    lons = np.asarray(lons, float)
    vals = np.asarray(vals, dtype=np.float32)
    if lats.size == 0:
        return np.zeros((1, 1), dtype=np.float32), (0.0, 0.0), (-n_max, n_max)

    s, n = frame.project(lats, lons)
    keep = np.abs(n) <= n_max
    s, n, vals = s[keep], n[keep], vals[keep]
    if s.size == 0:
        return np.zeros((1, 1), dtype=np.float32), (0.0, 0.0), (-n_max, n_max)

    s_min, s_max = float(s.min()), float(s.max())
    n_cols = max(1, int((s_max - s_min) / pixel_size_m) + 1)
    n_rows = max(1, int((2 * n_max) / pixel_size_m) + 1)

    col = np.clip(((s - s_min) / pixel_size_m).astype(int), 0, n_cols - 1)
    row = np.clip(((n + n_max) / pixel_size_m).astype(int), 0, n_rows - 1)  # +n → top

    mosaic = np.zeros((n_rows, n_cols), dtype=np.float32)
    counts = np.zeros((n_rows, n_cols), dtype=np.int32)
    np.add.at(mosaic, (row, col), vals)
    np.add.at(counts, (row, col), 1)
    nz = counts > 0
    mosaic[nz] /= counts[nz]
    return mosaic, (s_min, s_max), (-n_max, n_max)


def bin_canal_mosaic_streaming(ss_img, ping_lat, ping_lon, ping_heading,
                               max_ground_range, frame, n_max, pixel_size_m,
                               ping_chunk=PING_CHUNK):
    """:func:`bin_canal_mosaic` without ever holding the whole return cloud.

    Walks the image in blocks of ``ping_chunk`` pings, georeferencing, projecting
    and binning each block, so peak memory scales with the BLOCK rather than the
    run. The array-input version needs the full cloud as three parallel arrays —
    for ``newsite_reach2_tile3_0707`` (50,403 pings x 2,812 samples = 141.7M returns)
    that is ~13 GB with the projection outputs, which is swap territory on a 24 GB
    machine. Blocked, the same run peaks in the hundreds of MB.

    Two passes, because the ``s`` origin of the grid is only known once every kept
    return has been seen. That costs a second projection; memory is the binding
    constraint here, not arithmetic.

    Returns exactly what :func:`bin_canal_mosaic` returns for the same inputs, and
    bit-identically: blocks are walked in ping order and ``iter_sidescan_returns``
    emits ping-major, so the accumulation order into ``np.add.at`` is unchanged.
    """
    ping_lat = np.asarray(ping_lat, float)
    ping_lon = np.asarray(ping_lon, float)
    ping_heading = np.asarray(ping_heading, float)
    n_pings = len(ping_lat)
    step = max(1, int(ping_chunk))

    def _blocks():
        for lo in range(0, n_pings, step):
            hi = min(lo + step, n_pings)
            lats, lons, vals = iter_sidescan_returns(
                np.asarray(ss_img[lo:hi]), ping_lat[lo:hi], ping_lon[lo:hi],
                ping_heading[lo:hi], max_ground_range)
            if lats.size:
                yield lats, lons, vals

    empty = (np.zeros((1, 1), dtype=np.float32), (0.0, 0.0), (-n_max, n_max))

    # --- pass 1: the s extent of the returns that survive the |n| <= n_max cut ---
    s_min, s_max = np.inf, -np.inf
    for lats, lons, _ in _blocks():
        s, n = frame.project(lats, lons)
        keep = np.abs(n) <= n_max
        if keep.any():
            s_kept = s[keep]
            s_min = min(s_min, float(s_kept.min()))
            s_max = max(s_max, float(s_kept.max()))
    if not np.isfinite(s_min):
        return empty

    n_cols = max(1, int((s_max - s_min) / pixel_size_m) + 1)
    n_rows = max(1, int((2 * n_max) / pixel_size_m) + 1)
    mosaic = np.zeros((n_rows, n_cols), dtype=np.float32)
    counts = np.zeros((n_rows, n_cols), dtype=np.int32)

    # --- pass 2: accumulate ---
    for lats, lons, vals in _blocks():
        s, n = frame.project(lats, lons)
        keep = np.abs(n) <= n_max
        s, n, vals = s[keep], n[keep], np.asarray(vals, dtype=np.float32)[keep]
        if s.size == 0:
            continue
        col = np.clip(((s - s_min) / pixel_size_m).astype(np.int32), 0, n_cols - 1)
        row = np.clip(((n + n_max) / pixel_size_m).astype(np.int32), 0, n_rows - 1)
        np.add.at(mosaic, (row, col), vals)
        np.add.at(counts, (row, col), 1)

    nz = counts > 0
    mosaic[nz] /= counts[nz]
    return mosaic, (s_min, s_max), (-n_max, n_max)


def smooth_mosaic(mosaic, smooth_m, pixel_size_m):
    """Coverage-weighted Gaussian smoothing of a sidescan mosaic (Shepard fill).

    A sidescan mosaic is a scatter of returns on a fine grid; filling gaps by
    nearest-neighbour stamps hard blocky (Voronoi) patches — grainy, unlike a
    ReefMaster-style mosaic. This instead does a mask-aware Gaussian blur:
    ``num = G(data·mask)``, ``den = G(mask)``, ``out = num/den`` — which
    interpolates and *smooths* between returns while leaving genuinely-empty
    regions (``den`` ≈ 0) as no-data (0). ``smooth_m`` is the Gaussian sigma in
    metres. Returns a copy; the raw input is unchanged. ``smooth_m <= 0`` is a
    no-op (returns the input).
    """
    if not smooth_m or smooth_m <= 0:
        return mosaic
    from scipy.ndimage import gaussian_filter
    m = np.asarray(mosaic, dtype=float)
    mask = (m > 0).astype(float)
    if not mask.any():
        return mosaic
    sigma = max(smooth_m / pixel_size_m, 1e-3)
    num = gaussian_filter(m * mask, sigma)
    den = gaussian_filter(mask, sigma)
    out = np.zeros_like(m)
    good = den > 1e-3
    out[good] = num[good] / den[good]
    out[den < 0.05] = 0.0            # beyond real coverage -> no-data
    return out.astype(np.float32)


def render_canal_mosaic(mosaic, s_edges, n_edges, out_path, dpi, title,
                        stretch=False, caption=None):
    """Render an (s, n) canal mosaic. origin='lower' so +n (left) is at the top.

    Uses nearest-neighbour sampling (crisp, no blur) and raises the save DPI so
    the raster keeps at least one output pixel per mosaic column — a wide run is
    no longer downsampled into a fuzzy strip. The float mosaic (.npy) remains the
    full-resolution substrate; for interactive crisp zoom/scroll use
    ``zanjerobot.analysis.canal_view.show_canal_interactive``.
    """
    nz = mosaic[mosaic > 0]
    vmin = float(np.percentile(nz, 5)) if nz.size else 0.0
    vmax = float(np.percentile(nz, 95)) if nz.size else 1.0

    fig_w = 14.0
    n_cols = mosaic.shape[1]
    # >= 1 output pixel per mosaic column after tight-bbox trims labels/colorbar
    # (the plotted axes span ~75-80% of the figure width); headroom guarantees native res.
    save_dpi = int(max(dpi or 150, np.ceil(n_cols / (fig_w * 0.78)) + 1))

    fig, ax = plt.subplots(figsize=(fig_w, 4))
    ax.imshow(mosaic, cmap=SONAR_CMAP, origin="lower",
              extent=[s_edges[0], s_edges[1], n_edges[0], n_edges[1]],
              vmin=vmin, vmax=vmax,
              aspect=("auto" if stretch else "equal"),
              interpolation="nearest")
    ax.axhline(0.0, color="cyan", ls="--", lw=1.0)
    ax.set_xlabel("Along-canal distance (m)")
    ax.set_ylabel("Cross-canal offset (m), + = left")
    ax.set_title(title)
    if caption:
        ax.text(0.01, 0.98, caption, transform=ax.transAxes, va="top",
                fontsize=8, color="red")
    save_figure(fig, out_path, save_dpi)


def build_canal_figure(ss_img, ping_lat, ping_lon, ping_heading, ping_speed,
                       max_ground_range, out_path, *, pixel_size_m, min_speed_mps,
                       dpi, centerline_geojson=None, centerline=None, smooth_m=0.0):
    """QC → user centerline → frame → bin → render. Returns active centerline.

    Centerline source (user-defined only): explicit ``centerline`` (in-memory
    (lat, lon) polyline, e.g. the notebook picker) → ``centerline_geojson`` (a
    traced LineString). If neither is available the figure is skipped — there is
    no automatic (PCA) centerline. Returns (poly_lat, poly_lon) or None.
    """
    ping_lat = np.asarray(ping_lat, float)
    ping_lon = np.asarray(ping_lon, float)
    ping_heading = np.asarray(ping_heading, float)
    ping_speed = np.asarray(ping_speed, float)

    moving = ping_speed >= min_speed_mps
    if moving.sum() < 10:
        logger.info("  Canal frame: <10 moving pings; skipping")
        return None

    if centerline is not None:
        poly_lat, poly_lon = centerline
    else:
        trace = load_centerline_geojson(centerline_geojson)
        if trace is None:
            logger.info("  Canal frame: no user-drawn/traced centerline; skipping "
                        "(draw one in the picker or set canal_centerline_geojson)")
            return None
        poly_lat, poly_lon = trace
    seg_mask = moving

    lat0 = float(ping_lat[seg_mask].mean())
    lon0 = float(ping_lon[seg_mask].mean())
    frame = CenterlineFrame(poly_lat, poly_lon, lat0, lon0)

    # Streamed in ping blocks: materialising all 141.7M returns of a full run at
    # once peaked ~13 GB and drove a 24 GB machine into swap.
    mosaic, s_edges, n_edges = bin_canal_mosaic_streaming(
        ss_img[seg_mask], ping_lat[seg_mask], ping_lon[seg_mask],
        ping_heading[seg_mask], max_ground_range, frame,
        n_max=max_ground_range, pixel_size_m=pixel_size_m)

    caption = None
    if max_ground_range < 1.5:
        caption = "near-nadir-only swath — not a real cross-canal view"
    # Display is smoothed (coverage-weighted) for readability; the persisted .npy
    # substrate stays RAW (no-data = 0) so the labeler/ML sees only real returns.
    display_mosaic = smooth_mosaic(mosaic, smooth_m, pixel_size_m)
    render_canal_mosaic(display_mosaic, s_edges, n_edges, out_path, dpi,
                        "Canal-centerline SideScan", caption=caption)

    op = str(out_path)
    base = str(Path(op).with_suffix(""))   # strip the extension (any), avoid canal_frame.tif.npy
    np.save(base + ".npy", mosaic)         # RAW mosaic (not gap-filled)
    meta = {
        "s_min": float(s_edges[0]), "s_max": float(s_edges[1]),
        "n_min": float(n_edges[0]), "n_max": float(n_edges[1]),
        "pixel_size_m": float(pixel_size_m),
        "n_rows": int(mosaic.shape[0]), "n_cols": int(mosaic.shape[1]),
        "centerline_lat": [float(x) for x in np.asarray(poly_lat, float)],
        "centerline_lon": [float(x) for x in np.asarray(poly_lon, float)],
        "origin_lat": lat0, "origin_lon": lon0,
    }
    with open(base + "_meta.json", "w") as f:
        json.dump(meta, f, indent=2)
    return poly_lat, poly_lon
