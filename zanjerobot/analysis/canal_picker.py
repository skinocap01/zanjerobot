"""In-notebook interactive canal-centerline picker (ipyleaflet).

Draw the canal centerline on satellite imagery and read it back as a lat/lon
polyline for the canal-frame figure. Requires the 'notebook' extra
(ipyleaflet, ipywidgets): ``pip install 'zanjerobot[notebook]'``.

    from zanjerobot.analysis.canal_picker import canal_centerline_picker
    picker = canal_centerline_picker(ping_lat, ping_lon, sidescan_overlay=ss_overlay)
    picker                      # draw in the cell output
    poly = picker.polyline      # (lat, lon) or None
"""

import json
from pathlib import Path

import numpy as np

ESRI_WORLD_IMAGERY = (
    "https://server.arcgisonline.com/ArcGIS/rest/services/"
    "World_Imagery/MapServer/tile/{z}/{y}/{x}"
)


def _require_ipyleaflet():
    try:
        import ipyleaflet
        import ipywidgets  # noqa: F401  (required by ipyleaflet widgets)
        return ipyleaflet
    except ImportError as exc:
        raise ImportError(
            "canal_centerline_picker needs the 'notebook' extra: "
            "pip install 'zanjerobot[notebook]'  (ipyleaflet, ipywidgets)"
        ) from exc


class CanalCenterlinePicker:
    """An ipyleaflet map (satellite + boat track + sidescan overlay + polyline draw).

    Draw the centerline (click points down the canal, double-click to finish);
    read it back via ``.polyline``. The latest drawn polyline wins. The centerline
    is entirely user-defined — there is no automatic (PCA) guide.
    """

    def __init__(self, ping_lat, ping_lon, zoom=16, sidescan_overlay=None,
                 excluded_bands=None):
        _require_ipyleaflet()
        from ipyleaflet import Map, TileLayer, Polyline, DrawControl

        lat = np.asarray(ping_lat, float)
        lon = np.asarray(ping_lon, float)
        self._last = None
        self._sidescan_path = None

        # Pass our own TileLayer as the `basemap` (rather than adding it via
        # m.add() after construction) so ipyleaflet doesn't also instantiate
        # its default OpenStreetMap base layer underneath it -- with 0.20.0,
        # Map() always populates `layers` with a basemap tile layer on
        # creation, and `m.add(TileLayer(...))` would stack Esri on top of
        # that unwanted OSM layer instead of replacing it.
        esri = TileLayer(url=ESRI_WORLD_IMAGERY, name="Satellite (Esri)")
        m = Map(center=(float(np.median(lat)), float(np.median(lon))),
                zoom=zoom, basemap=esri, scroll_wheel_zoom=True)

        # Optional sidescan overlay (local XYZ tiles), added UNDER the track/guide so you
        # can trace the centerline along the walls AS THEY APPEAR IN THE SIDESCAN (GPS
        # frame) rather than the satellite (which carries a few-metre offset). Toggle it
        # against the satellite with the layer control (added below).
        if sidescan_overlay is not None:
            self._add_sidescan_layer(m, sidescan_overlay)

        step = max(1, len(lat) // 1000)
        track = [(float(a), float(o)) for a, o in zip(lat[::step], lon[::step])]
        m.add(Polyline(locations=track, color="#888888", weight=2, fill=False,
                       name="Boat track"))

        # Stretches EXCLUDEd from sediment detection, drawn ON TOP of the track as a
        # fat translucent line. The sidescan under them is untouched (they are dropped
        # from the DEPTH analysis, not from the imagery) -- this is the visual half of
        # the flag, so a label drawn there is a decision rather than an accident.
        self._excluded_layer = None
        if excluded_bands is not None and excluded_bands:
            self._excluded_layer = self._add_excluded_layer(m, excluded_bands, step)

        # DrawControl: an empty {} disables a shape, a populated dict enables
        # it. Verified against the installed ipyleaflet==0.20.0: `polyline`,
        # `polygon`, `circlemarker` default to {'shapeOptions': {}} (enabled)
        # on DrawControl itself, while `circle`, `rectangle`, `marker` default
        # to {} (disabled) on its DrawControlBase parent. Passing {} for
        # everything but polyline yields a control where only polyline
        # drawing is available -- confirmed by inspecting the constructed
        # widget's trait values.
        dc = DrawControl(
            polyline={"shapeOptions": {"color": "#ff3333", "weight": 3}},
            polygon={}, rectangle={}, circle={}, marker={}, circlemarker={},
        )
        dc.on_draw(self._on_draw)
        m.add(dc)

        if sidescan_overlay is not None or self._excluded_layer is not None:
            from ipyleaflet import LayersControl
            m.add(LayersControl(position="topright"))

        self.map = m
        self._draw_control = dc

    def _add_excluded_layer(self, m, excluded_bands, step=1):
        """Add one multi-segment Polyline covering the excluded stretches."""
        from ipyleaflet import Polyline
        locs = []
        for seg_lat, seg_lon in excluded_bands.segments():
            pts = [[float(a), float(o)]
                   for a, o in zip(seg_lat[::step], seg_lon[::step])]
            end = [float(seg_lat[-1]), float(seg_lon[-1])]
            if not pts or pts[-1] != end:       # subsampling must not clip the tail
                pts.append(end)
            if len(pts) > 1:
                locs.append(pts)
        if not locs:
            return None
        layer = Polyline(locations=locs, color="#d62728", weight=9, opacity=0.35,
                         fill=False, name="Excluded from sediment analysis")
        m.add(layer)
        return layer

    def _add_sidescan_layer(self, m, overlay):
        """Add the georectified sidescan as a LocalTileLayer under the vector layers.

        `overlay` is run_sidescan's `sidescan_overlay` dict: {tiles_dir, min_zoom,
        max_zoom, ...}. LocalTileLayer's `path` is relative to the notebook (classic
        Jupyter) or the server root prefixed "files/" (JupyterLab); relative-to-CWD
        covers the common classic-Notebook case. Pass `overlay["tiles_path"]` (a full
        `.../{z}/{x}/{y}.png` template) to override if the tiles don't load.
        """
        import os
        from ipyleaflet import LocalTileLayer
        path = overlay.get("tiles_path")
        if path is None:
            rel = os.path.relpath(str(overlay["tiles_dir"]), os.getcwd()).replace(os.sep, "/")
            path = rel + "/{z}/{x}/{y}.png"
        layer = LocalTileLayer(path=path, name="Sidescan imagery")
        layer.min_zoom = int(overlay.get("min_zoom", 0))
        layer.max_zoom = int(overlay.get("max_zoom", 22))
        layer.opacity = 0.9
        m.add(layer)
        self._sidescan_path = path

    def _on_draw(self, target, action, geo_json):
        if action == "deleted":
            self._last = None                       # drawn line removed -> no centerline
            return
        geom = (geo_json or {}).get("geometry", {})
        if geom.get("type") == "LineString":
            self._last = geom.get("coordinates")   # [[lon, lat], ...]

    @property
    def polyline(self):
        """The last drawn centerline as (lat, lon) arrays, or None (<2 vertices)."""
        if not self._last or len(self._last) < 2:
            return None
        coords = np.asarray(self._last, float)     # columns: [lon, lat]
        return coords[:, 1], coords[:, 0]

    def save_geojson(self, path):
        """Write the drawn line as a LineString GeoJSON (load_centerline_geojson-compatible)."""
        pl = self.polyline
        if pl is None:
            raise ValueError("no polyline drawn yet")
        lat, lon = pl
        gj = {"type": "FeatureCollection", "features": [{
            "type": "Feature", "properties": {},
            "geometry": {"type": "LineString",
                         "coordinates": [[float(o), float(a)] for a, o in zip(lat, lon)]}}]}
        Path(path).write_text(json.dumps(gj, indent=2))
        return Path(path)

    def _ipython_display_(self):
        from IPython.display import display
        display(self.map)


def canal_centerline_picker(ping_lat, ping_lon, zoom=16, sidescan_overlay=None,
                            excluded_bands=None):
    """Return an interactive centerline picker (see CanalCenterlinePicker).

    Pass ``sidescan_overlay`` (run_sidescan's ``ss['sidescan_overlay']`` dict) to draw
    the georectified sidescan as a toggleable layer, so you can trace the centerline
    along the walls in the sidescan/GPS frame instead of on the satellite.

    Pass ``excluded_bands`` (an :class:`~zanjerobot.core.excluded_bands.ExcludedBands`) to
    shade the stretches ``EXCLUDE`` dropped from sediment detection — the imagery there
    is real and still drawn, the layer just tells you which stretch you are on.
    """
    return CanalCenterlinePicker(ping_lat, ping_lon, zoom=zoom,
                                 sidescan_overlay=sidescan_overlay,
                                 excluded_bands=excluded_bands)
