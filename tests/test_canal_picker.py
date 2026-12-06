import numpy as np
import pytest

pytest.importorskip("ipyleaflet")   # skip whole module if the notebook extra isn't installed

from zanjerobot.analysis.canal_picker import canal_centerline_picker


def test_picker_builds_expected_layers():
    from ipyleaflet import TileLayer, Polyline
    lat = np.full(50, 33.50)
    lon = np.linspace(-111.805, -111.795, 50)
    p = canal_centerline_picker(lat, lon)   # user-drawn centerline only, no PCA guide
    layers = list(p.map.layers)
    assert any(isinstance(l, TileLayer) for l in layers), "satellite tile layer present"
    assert sum(isinstance(l, Polyline) for l in layers) >= 1, "boat track present"
    assert p.polyline is None, "nothing drawn yet"


def test_picker_captures_draw_and_saves(tmp_path):
    from zanjerobot.core.canal_frame import load_centerline_geojson
    lat = np.full(10, 33.50)
    lon = np.linspace(-111.805, -111.795, 10)
    p = canal_centerline_picker(lat, lon)
    p._on_draw(None, "created", {"geometry": {"type": "LineString",
        "coordinates": [[-111.805, 33.50], [-111.795, 33.5005]]}})
    plat, plon = p.polyline
    assert np.allclose(plat, [33.50, 33.5005])
    assert np.allclose(plon, [-111.805, -111.795])
    out = p.save_geojson(tmp_path / "cl.geojson")
    rlat, rlon = load_centerline_geojson(str(out))
    assert np.allclose(rlat, plat) and np.allclose(rlon, plon)


def test_picker_single_point_is_none():
    lat = np.full(5, 33.50); lon = np.linspace(-111.805, -111.795, 5)
    p = canal_centerline_picker(lat, lon)
    p._on_draw(None, "created", {"geometry": {"type": "LineString",
        "coordinates": [[-111.80, 33.50]]}})   # only one vertex
    assert p.polyline is None


def test_picker_delete_clears_polyline():
    lat = np.full(10, 33.50); lon = np.linspace(-111.805, -111.795, 10)
    p = canal_centerline_picker(lat, lon)
    p._on_draw(None, "created", {"geometry": {"type": "LineString",
        "coordinates": [[-111.805, 33.50], [-111.795, 33.5005]]}})
    assert p.polyline is not None
    p._on_draw(None, "deleted", {"geometry": {"type": "LineString",
        "coordinates": [[-111.805, 33.50], [-111.795, 33.5005]]}})
    assert p.polyline is None, "a deleted line must not linger (no centerline)"


def test_picker_adds_sidescan_layer(tmp_path):
    from ipyleaflet import LocalTileLayer, LayersControl
    lat = np.full(10, 33.50); lon = np.linspace(-111.805, -111.795, 10)
    overlay = {"tiles_dir": str(tmp_path / "sidescan_tiles"), "min_zoom": 15, "max_zoom": 20}
    p = canal_centerline_picker(lat, lon, sidescan_overlay=overlay)
    assert any(isinstance(l, LocalTileLayer) for l in p.map.layers), "sidescan tile layer present"
    assert any(isinstance(c, LayersControl) for c in p.map.controls), "layer control present"
    assert p._sidescan_path.endswith("/{z}/{x}/{y}.png")


def test_picker_sidescan_path_override():
    lat = np.full(10, 33.50); lon = np.linspace(-111.805, -111.795, 10)
    overlay = {"tiles_dir": "/whatever", "tiles_path": "files/foo/{z}/{x}/{y}.png",
               "min_zoom": 15, "max_zoom": 20}
    p = canal_centerline_picker(lat, lon, sidescan_overlay=overlay)
    assert p._sidescan_path == "files/foo/{z}/{x}/{y}.png"


def test_picker_no_sidescan_has_no_local_layer():
    from ipyleaflet import LocalTileLayer
    lat = np.full(10, 33.50); lon = np.linspace(-111.805, -111.795, 10)
    p = canal_centerline_picker(lat, lon)   # no sidescan_overlay -> unchanged
    assert not any(isinstance(l, LocalTileLayer) for l in p.map.layers)


# ---------------------------------------------------------------------------
# Excluded-band layer: the stretches EXCLUDE dropped, shaded so you don't trace
# or label across them without knowing.
# ---------------------------------------------------------------------------

def _bands(lat, lon, lo, hi):
    """Flag pings [lo, hi) by time, the way run_sidescan does."""
    import pandas as pd
    from zanjerobot.core.excluded_bands import ExcludedBands
    times = pd.date_range("2026-07-07T20:00:00Z", periods=len(lat), freq="s")
    epoch = pd.DatetimeIndex(times).astype("int64").to_numpy() / 1e9
    return ExcludedBands.from_times(epoch, [(str(times[lo]), str(times[hi - 1]))],
                                    lat, lon)


def test_picker_draws_an_excluded_layer_when_bands_are_given():
    from ipyleaflet import Polyline
    lat = np.full(200, 33.50)
    lon = np.linspace(-111.805, -111.795, 200)
    eb = _bands(lat, lon, 0, 40)
    p = canal_centerline_picker(lat, lon, excluded_bands=eb)
    named = [l for l in p.map.layers
             if isinstance(l, Polyline) and "xclud" in (l.name or "")]
    assert len(named) == 1, "one excluded-stretch layer, toggleable by name"


def test_picker_excluded_layer_covers_only_the_banded_stretch():
    from ipyleaflet import Polyline
    lat = np.full(200, 33.50)
    lon = np.linspace(-111.805, -111.795, 200)   # ~930 m of track
    eb = _bands(lat, lon, 0, 40)
    p = canal_centerline_picker(lat, lon, excluded_bands=eb)
    layer = [l for l in p.map.layers
             if isinstance(l, Polyline) and "xclud" in (l.name or "")][0]
    drawn = [pt for seg in layer.locations for pt in (seg if isinstance(seg[0], list) else [seg])]
    lons = [pt[1] for pt in drawn]
    assert min(lons) == pytest.approx(lon[0], abs=1e-6)     # starts at the track start
    assert max(lons) < lon[-1]                              # stops well before the end


def test_picker_without_bands_has_no_excluded_layer():
    from ipyleaflet import Polyline
    lat = np.full(50, 33.50)
    lon = np.linspace(-111.805, -111.795, 50)
    p = canal_centerline_picker(lat, lon)
    assert not [l for l in p.map.layers
                if isinstance(l, Polyline) and "xclud" in (l.name or "")]
