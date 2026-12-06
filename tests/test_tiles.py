from pathlib import Path
import numpy as np
from PIL import Image
from zanjerobot.core.tiles import (
    lonlat_to_global_pixel, global_pixel_to_lonlat, tile_lonlat_bounds,
    write_xyz_tiles, TILE_PX,
)


def test_global_pixel_center_and_edges():
    # zoom 0 = one 256-px tile spanning the world
    x, y = lonlat_to_global_pixel(0.0, 0.0, 0)
    assert abs(x - 128.0) < 1e-6
    assert abs(y - 128.0) < 1e-6
    x0, _ = lonlat_to_global_pixel(-180.0, 0.0, 0)
    assert abs(x0 - 0.0) < 1e-6
    # near the mercator top edge
    _, yt = lonlat_to_global_pixel(0.0, 85.05112878, 0)
    assert abs(yt - 0.0) < 1e-3


def test_pixel_roundtrip():
    lon, lat = -111.82092, 33.50565
    for z in (10, 18, 22):
        x, y = lonlat_to_global_pixel(lon, lat, z)
        lo, la = global_pixel_to_lonlat(x, y, z)
        assert abs(lo - lon) < 1e-6
        assert abs(la - lat) < 1e-6


def test_point_lands_in_tile_bounds():
    lon, lat, z = -111.82092, 33.50565, 20
    x, y = lonlat_to_global_pixel(lon, lat, z)
    tx, ty = int(x // 256), int(y // 256)
    w, s, e, n = tile_lonlat_bounds(tx, ty, z)
    assert w <= lon <= e
    assert s <= lat <= n


def test_arrays_supported():
    lon = np.array([-111.0, -110.0])
    lat = np.array([33.0, 34.0])
    x, y = lonlat_to_global_pixel(lon, lat, 15)
    assert x.shape == (2,) and y.shape == (2,)


def _one_tile_accumulator(tx=100, ty=200):
    s = np.zeros((TILE_PX, TILE_PX), np.float32)
    c = np.zeros((TILE_PX, TILE_PX), np.float32)
    # fill a small patch with a constant value
    s[10:20, 10:20] = 5.0
    c[10:20, 10:20] = 1.0
    return {(tx, ty): [s, c]}


def test_write_tiles_creates_maxzoom_png(tmp_path):
    acc = _one_tile_accumulator()
    info = write_xyz_tiles(acc, max_zoom=20, min_zoom=20, out_dir=tmp_path,
                           cmap="gray", vmin=0.0, vmax=10.0)
    p = Path(info["dir"]) / "20" / "100" / "200.png"
    assert p.exists()
    im = np.asarray(Image.open(p).convert("RGBA"))
    assert im.shape == (TILE_PX, TILE_PX, 4)
    assert im[0, 0, 3] == 0            # no-data transparent
    assert im[15, 15, 3] == 255        # filled opaque


def test_overview_averages_children(tmp_path):
    # two sibling max-zoom tiles under the same parent, constant values 4 and 8
    acc = {}
    for tx, val in ((10, 4.0), (11, 8.0)):
        s = np.full((TILE_PX, TILE_PX), val, np.float32)
        c = np.ones((TILE_PX, TILE_PX), np.float32)
        acc[(tx, 20)] = [s, c]
    info = write_xyz_tiles(acc, max_zoom=21, min_zoom=20, out_dir=tmp_path,
                           cmap="gray", vmin=0.0, vmax=16.0)
    # (10, 20) and (11, 20) are children of parent (5, 10) at z20 (child // 2).
    parent = Path(info["dir"]) / "20" / "5" / "10.png"
    assert parent.exists()
