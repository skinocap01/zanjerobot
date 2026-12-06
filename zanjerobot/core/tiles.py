"""Web-Mercator (EPSG:3857) XYZ tiling for the sidescan map overlay.

Standard slippy-map convention: 256-px tiles, y increases southward, zoom z has
2**z tiles per axis. Pure numpy + PIL — no GDAL.
"""

import matplotlib
import numpy as np

TILE_PX = 256
_MAX_LAT = 85.05112878   # mercator latitude limit


def lonlat_to_global_pixel(lon, lat, zoom):
    """Longitude/latitude -> global pixel coordinates at ``zoom`` (256-px tiles)."""
    lat = np.clip(lat, -_MAX_LAT, _MAX_LAT)
    n = (2.0 ** zoom) * TILE_PX
    x = (np.asarray(lon, float) + 180.0) / 360.0 * n
    lat_rad = np.radians(lat)
    y = (1.0 - np.arcsinh(np.tan(lat_rad)) / np.pi) / 2.0 * n
    return x, y


def global_pixel_to_lonlat(x, y, zoom):
    """Inverse of :func:`lonlat_to_global_pixel`."""
    n = (2.0 ** zoom) * TILE_PX
    lon = np.asarray(x, float) / n * 360.0 - 180.0
    y_norm = 1.0 - 2.0 * np.asarray(y, float) / n
    lat = np.degrees(np.arctan(np.sinh(y_norm * np.pi)))
    return lon, lat


def tile_lonlat_bounds(tx, ty, zoom):
    """(west, south, east, north) lon/lat bounds of tile ``(tx, ty)`` at ``zoom``."""
    west, north = global_pixel_to_lonlat(tx * TILE_PX, ty * TILE_PX, zoom)
    east, south = global_pixel_to_lonlat((tx + 1) * TILE_PX, (ty + 1) * TILE_PX, zoom)
    return float(west), float(south), float(east), float(north)


def _render_tile(sum_arr, cnt_arr, cmap, vmin, vmax):
    """(sum, cnt) 256-arrays -> uint8 RGBA tile, transparent where cnt == 0."""
    out = np.zeros((TILE_PX, TILE_PX, 4), np.uint8)
    filled = cnt_arr > 0
    if filled.any():
        mean = np.zeros_like(sum_arr)
        mean[filled] = sum_arr[filled] / cnt_arr[filled]
        norm = np.clip((mean - vmin) / max(vmax - vmin, 1e-9), 0.0, 1.0)
        rgba = matplotlib.colormaps[cmap](norm, bytes=True)
        rgba[..., 3] = (filled * 255).astype(np.uint8)
        out = rgba
    return out


def _downsample_2x2(arr):
    """Sum each 2x2 block -> (128,128). Works for both sum and cnt arrays."""
    return arr.reshape(TILE_PX // 2, 2, TILE_PX // 2, 2).sum(axis=(1, 3))


def write_xyz_tiles(tiles_sumcnt, max_zoom, min_zoom, out_dir, cmap, vmin, vmax):
    """Write an XYZ pyramid from max-zoom (sum, cnt) accumulators.

    Coarser levels are built by coverage-aware 2x2 averaging: a parent pixel is
    sum(children)/cnt(children). Returns {"dir", "min_zoom", "max_zoom"}.
    """
    from pathlib import Path
    import shutil
    out_dir = Path(out_dir)
    # Clear any tiles from a previous run first. Tiles are only written where the
    # current run has data, so stale tiles (e.g. from an untrimmed earlier run) would
    # otherwise persist on disk and keep being served at zoom levels the new run
    # doesn't touch — appearing as artifacts that survive re-runs.
    if out_dir.exists():
        shutil.rmtree(out_dir)
    level = {k: [v[0].copy(), v[1].copy()] for k, v in tiles_sumcnt.items()}

    for z in range(max_zoom, min_zoom - 1, -1):
        for (tx, ty), (s, c) in level.items():
            tile = _render_tile(s, c, cmap, vmin, vmax)
            p = out_dir / str(z) / str(tx) / f"{ty}.png"
            p.parent.mkdir(parents=True, exist_ok=True)
            from PIL import Image
            Image.fromarray(tile, "RGBA").save(p)
        if z == min_zoom:
            break
        # build parent level: quadrant-place each child's 2x2-summed block
        parent = {}
        for (tx, ty), (s, c) in level.items():
            ptx, pty = tx // 2, ty // 2
            ps, pc = parent.setdefault((ptx, pty),
                                       [np.zeros((TILE_PX, TILE_PX), np.float32),
                                        np.zeros((TILE_PX, TILE_PX), np.float32)])
            qx = (tx % 2) * (TILE_PX // 2)
            qy = (ty % 2) * (TILE_PX // 2)
            ps[qy:qy + TILE_PX // 2, qx:qx + TILE_PX // 2] = _downsample_2x2(s)
            pc[qy:qy + TILE_PX // 2, qx:qx + TILE_PX // 2] = _downsample_2x2(c)
        level = parent

    return {"dir": str(out_dir), "min_zoom": int(min_zoom), "max_zoom": int(max_zoom)}
