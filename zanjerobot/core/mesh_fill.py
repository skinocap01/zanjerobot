"""Mesh-fill tiled sidescan overlay: smooth the boat track, fill between ping
rays by along-track supersampling, bin into Web-Mercator tile accumulators.

Scope: the folium map overlay only. See
docs/superpowers/specs/2026-08-05-meshfill-tiled-sidescan-overlay-design.md.
"""

import math

import numpy as np
from scipy.signal import savgol_filter

from zanjerobot.core.geometry import to_local_enu, from_local_enu
from zanjerobot.core.tiles import lonlat_to_global_pixel, TILE_PX
from zanjerobot.core.tiles import write_xyz_tiles
from zanjerobot.core.georef import col_ground_range
from zanjerobot.core.plotting import SONAR_CMAP

_M_PER_DEG_LAT = 111_320.0
_MERCATOR_C = 156543.03392   # m/px at the equator, zoom 0, 256-px tiles


def _smooth_1d(a, window, order):
    """Savitzky-Golay smoothing, clamped to a valid odd window for short inputs."""
    a = np.asarray(a, float)
    w = min(window, len(a) if len(a) % 2 == 1 else len(a) - 1)
    if w < order + 2:
        return a
    if w % 2 == 0:
        w -= 1
    return savgol_filter(a, w, order)


def smooth_track(lat, lon, gps_heading_deg, speed, window, order, min_speed):
    """Smooth the boat track and derive a per-ping heading.

    Returns (slat, slon, sheading_deg). Heading is the smoothed path tangent
    (compass bearing, 0=N, 90=E) where speed >= min_speed, else the smoothed
    gps_heading (unwrap -> savgol -> rewrap).
    """
    lat = np.asarray(lat, float)
    lon = np.asarray(lon, float)
    lat0, lon0 = float(lat[0]), float(lon[0])
    e, n = to_local_enu(lat, lon, lat0, lon0)
    es = _smooth_1d(e, window, order)
    ns = _smooth_1d(n, window, order)
    slat, slon = from_local_enu(es, ns, lat0, lon0)

    # tangent heading from the smoothed path (central differences)
    de = np.gradient(es)
    dn = np.gradient(ns)
    tangent = np.degrees(np.arctan2(de, dn)) % 360.0   # compass bearing

    # smoothed gps_heading fallback for slow/stationary pings
    gps_unwrapped = np.degrees(np.unwrap(np.radians(np.asarray(gps_heading_deg, float))))
    gps_smoothed = _smooth_1d(gps_unwrapped, window, order) % 360.0

    slow = np.asarray(speed, float) < min_speed
    sheading = np.where(slow, gps_smoothed, tangent)
    return np.asarray(slat), np.asarray(slon), sheading


def _accumulate(tiles_sumcnt, gx, gy, vals):
    """Bin float global-pixel coords + values into per-tile (sum, cnt) 256-arrays."""
    tx = np.floor(gx / TILE_PX).astype(np.int64)
    ty = np.floor(gy / TILE_PX).astype(np.int64)
    px = np.floor(gx).astype(np.int64) - tx * TILE_PX
    py = np.floor(gy).astype(np.int64) - ty * TILE_PX
    # group by tile
    order = np.lexsort((ty, tx))
    tx, ty, px, py, vals = tx[order], ty[order], px[order], py[order], vals[order]
    uniq, starts = np.unique(np.stack([tx, ty], axis=1), axis=0, return_index=True)
    starts = list(starts) + [len(tx)]
    for i, (utx, uty) in enumerate(uniq):
        sl = slice(starts[i], starts[i + 1])
        s, c = tiles_sumcnt.setdefault((int(utx), int(uty)),
                                       [np.zeros((TILE_PX, TILE_PX), np.float32),
                                        np.zeros((TILE_PX, TILE_PX), np.float32)])
        np.add.at(s, (py[sl], px[sl]), vals[sl])
        np.add.at(c, (py[sl], px[sl]), 1.0)


def supersample_and_bin(slat, slon, sheading_deg, ss_rows, max_ground_range,
                        max_zoom, along_target_m, gap_max_m, chunk_pings=500,
                        frame=None, half_width_m=None, keep=None):
    """Fill between consecutive ping rays and bin into Web-Mercator tile accumulators.

    Between each ping pair, interpolate position, heading and the across-track
    sample row by a factor that keeps the along-track step <= along_target_m
    (skipping pairs farther apart than gap_max_m). Returns (tiles_sumcnt, bounds).

    ``keep`` is an optional per-ping boolean mask (see ``georef.ping_keep_mask``).
    A segment renders only when BOTH its endpoints survive: this loop interpolates
    ``row_k`` between ss[i] and ss[i+1], so pairing a kept ping with a dropped one
    would fade the swath toward zero instead of ending it cleanly.
    """
    slat = np.asarray(slat, float); slon = np.asarray(slon, float)
    shead = np.asarray(sheading_deg, float); ss = np.asarray(ss_rows, float)
    n_pings, n_samples = ss.shape
    gr, side_sign = col_ground_range(n_samples, max_ground_range)
    mlat = float(np.mean(slat))
    m_per_deg_lon = _M_PER_DEG_LAT * math.cos(math.radians(mlat))

    keep = None if keep is None else np.asarray(keep, bool)

    tiles_sumcnt = {}
    for c0 in range(0, n_pings - 1, chunk_pings):
        c1 = min(c0 + chunk_pings, n_pings - 1)
        for i in range(c0, c1):
            if keep is not None and not (keep[i] and keep[i + 1]):
                continue
            # along-track segment length (m)
            de = (slon[i + 1] - slon[i]) * m_per_deg_lon
            dn = (slat[i + 1] - slat[i]) * _M_PER_DEG_LAT
            seg = math.hypot(de, dn)
            if seg > gap_max_m:
                continue
            factor = max(1, int(math.ceil(seg / max(along_target_m, 1e-6))))
            factor = min(factor, 64)
            ts = np.linspace(0.0, 1.0, factor, endpoint=False)
            for t in ts:
                lat_k = slat[i] + t * (slat[i + 1] - slat[i])
                lon_k = slon[i] + t * (slon[i + 1] - slon[i])
                hdg_k = shead[i] + t * (((shead[i + 1] - shead[i] + 180) % 360) - 180)
                row_k = (1 - t) * ss[i] + t * ss[i + 1]
                mask = row_k > 0
                if not mask.any():
                    continue
                br = np.radians(hdg_k + side_sign[mask])
                lat_s = lat_k + gr[mask] * np.cos(br) / _M_PER_DEG_LAT
                lon_s = lon_k + gr[mask] * np.sin(br) / m_per_deg_lon
                vals = row_k[mask]
                if frame is not None and half_width_m is not None:
                    # geographic canal trim: drop returns whose |n| from the
                    # centerline exceeds W, at the exact positions they render —
                    # this is the only place the mesh-fill display can be clipped
                    # to the walls (per-ping sample trimming can't, since rows are
                    # interpolated between differently-headed pings).
                    _, _, d_off = frame.project(lat_s, lon_s, return_dist=True)
                    inside = d_off <= half_width_m   # capsule test: no end-overshoot leak
                    if not inside.any():
                        continue
                    lat_s = lat_s[inside]; lon_s = lon_s[inside]; vals = vals[inside]
                gx, gy = lonlat_to_global_pixel(lon_s, lat_s, max_zoom)
                _accumulate(tiles_sumcnt, gx, gy, vals.astype(np.float32))

    if not tiles_sumcnt:
        return {}, None
    # data bounds from all touched pixels
    all_lat = [slat.min(), slat.max()]
    all_lon = [slon.min(), slon.max()]
    pad = max_ground_range / _M_PER_DEG_LAT
    bounds = [[min(all_lat) - pad, min(all_lon) - pad],
              [max(all_lat) + pad, max(all_lon) + pad]]
    return tiles_sumcnt, bounds


def _auto_min_zoom(tiles_sumcnt, max_zoom):
    """Coarsest zoom so the touched extent fits in ~one tile."""
    txs = [tx for (tx, _ty) in tiles_sumcnt]
    tys = [ty for (_tx, ty) in tiles_sumcnt]
    span = max(max(txs) - min(txs) + 1, max(tys) - min(tys) + 1)
    levels = int(math.ceil(math.log2(max(span, 1)))) if span > 1 else 0
    return max(0, max_zoom - max(levels, 1))


def build_sidescan_tiles(lat, lon, gps_heading_deg, speed, ss_rows,
                         max_ground_range, out_dir, config,
                         frame=None, half_width_m=None, keep=None, stretch=None,
                         heading=None):
    """Full overlay pipeline: smooth track -> supersample+bin -> write XYZ tiles.

    When ``frame`` (a CenterlineFrame) and ``half_width_m`` are given, returns
    rendered outside the canal (|n| > W from the centerline) are dropped at their
    exact render positions (geographic canal trim).

    ``keep`` is an optional per-ping render mask (see ``georef.ping_keep_mask``).
    It is applied AFTER ``smooth_track``, so the track is still smoothed over the
    full contiguous ping series and excluding pings cannot shift the heading of
    the pings that remain.

    ``heading`` is the pipeline's single per-ping heading. Pass it: without it this
    re-derives its OWN heading (the smoothed-track tangent), which disagrees with the
    one ``run_sidescan`` persists to ``sidescan_pings.npz`` by more than 10 degrees on
    7-15% of moving pings — so the overlay and the ML substrate would place the same
    return in two different spots. The track POSITIONS are still smoothed either way;
    only the bearing comes from the caller.

    ``stretch`` is an optional ``(vmin, vmax)`` contrast window. Pass the PRE-TRIM
    window: derived from the survivors it is trim-dependent, because dropping the
    dark out-of-canal returns lifts the 5th percentile into the bed's own range
    and clips object shadows — the strongest object cue — to solid black. Measured
    on newsite_reach2_tile1_0707, that cost 8.37% of object-region pixels vs 0.00%
    untrimmed. Supplying it also decouples brightness from W, so re-trimming at a
    different half-width no longer re-renders the mosaic at a different tone.

    Returns {"dir", "min_zoom", "max_zoom", "bounds", "vmin", "vmax"} or None if
    degenerate.
    """
    cfg = config.sidescan
    max_zoom = int(cfg.overlay_tile_max_zoom)

    slat, slon, shead = smooth_track(
        lat, lon, gps_heading_deg, speed,
        window=cfg.overlay_track_smooth_window,
        order=cfg.overlay_track_smooth_order,
        min_speed=cfg.overlay_min_speed_mps,
    )
    if heading is not None:
        shead = np.asarray(heading, float)      # one heading for the whole pipeline
    mlat = float(np.mean(slat))
    res_m = _MERCATOR_C * math.cos(math.radians(mlat)) / (2 ** max_zoom)
    along_target = 0.5 * res_m

    tiles_sumcnt, bounds = supersample_and_bin(
        slat, slon, shead, ss_rows, max_ground_range, max_zoom,
        along_target_m=along_target, gap_max_m=cfg.overlay_gap_max_m,
        frame=frame, half_width_m=half_width_m, keep=keep,
    )
    if not tiles_sumcnt:
        return None

    if stretch is not None:
        vmin, vmax = float(stretch[0]), float(stretch[1])
    else:
        # Fallback: global percentile stretch over all covered pixel means (5/95,
        # matching the rest of the pipeline's sonar renders). Trim-dependent — see
        # the ``stretch`` note in the docstring; callers that trim should pass the
        # pre-trim window instead of relying on this.
        means = []
        for _k, (s, c) in tiles_sumcnt.items():
            m = c > 0
            if m.any():
                means.append(s[m] / c[m])
        allm = np.concatenate(means)
        vmin = float(np.percentile(allm, 5))
        vmax = float(np.percentile(allm, 95))

    min_zoom = (int(cfg.overlay_tile_min_zoom)
                if cfg.overlay_tile_min_zoom is not None
                else _auto_min_zoom(tiles_sumcnt, max_zoom))

    info = write_xyz_tiles(tiles_sumcnt, max_zoom, min_zoom, out_dir,
                           SONAR_CMAP, vmin, vmax)
    info["bounds"] = bounds
    info["vmin"], info["vmax"] = vmin, vmax
    return info
