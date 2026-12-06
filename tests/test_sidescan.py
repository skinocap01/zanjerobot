import numpy as np
import pytest
from zanjerobot.core.georef import pixel_to_latlon
from zanjerobot.stages.sidescan import _geometric_correct, _detect_boundary_per_ping
from zanjerobot.config import PipelineConfig


# ---------------------------------------------------------------------------
# pixel_to_latlon
# ---------------------------------------------------------------------------

def test_pixel_to_latlon_heading_north_starboard():
    """Heading = 0° (north), starboard is due east — offset should be purely east."""
    lat, lon = pixel_to_latlon(
        ping_lat=33.506, ping_lon=-111.822,
        heading_deg=0.0, ground_range_m=10.0, side="starboard",
    )
    # Starboard of north-heading vessel = east → longitude increases, latitude unchanged
    assert lon > -111.822, "Starboard of north heading should be east (lon increases)"
    assert abs(lat - 33.506) < 1e-4, "Latitude should be nearly unchanged"


def test_pixel_to_latlon_heading_north_port():
    """Heading = 0° (north), port is due west — offset should be purely west."""
    lat, lon = pixel_to_latlon(
        ping_lat=33.506, ping_lon=-111.822,
        heading_deg=0.0, ground_range_m=10.0, side="port",
    )
    assert lon < -111.822, "Port of north heading should be west (lon decreases)"
    assert abs(lat - 33.506) < 1e-4, "Latitude should be nearly unchanged"


def test_pixel_to_latlon_zero_range():
    """Zero ground range returns the vessel position."""
    lat, lon = pixel_to_latlon(33.506, -111.822, 90.0, 0.0, "starboard")
    assert lat == pytest.approx(33.506, abs=1e-9)
    assert lon == pytest.approx(-111.822, abs=1e-9)


def test_pixel_to_latlon_distance_consistent():
    """Reported ground_range_m should match the haversine distance of the result."""
    import math
    gr = 20.0
    lat0, lon0 = 33.506, -111.822
    lat1, lon1 = pixel_to_latlon(lat0, lon0, 45.0, gr, "starboard")

    # Equirectangular approximation for small offsets
    m_per_deg_lat = 111_320.0
    m_per_deg_lon = 111_320.0 * math.cos(math.radians(lat0))
    dist = math.sqrt(((lat1 - lat0) * m_per_deg_lat) ** 2
                     + ((lon1 - lon0) * m_per_deg_lon) ** 2)
    assert dist == pytest.approx(gr, rel=1e-3)


# ---------------------------------------------------------------------------
# _geometric_correct
# ---------------------------------------------------------------------------

def _make_config(**overrides):
    cfg = PipelineConfig()
    for k, v in overrides.items():
        setattr(cfg.sidescan, k, v)
    return cfg


def test_geometric_correct_output_shape():
    """Output has the same shape as the input."""
    n_pings, n_samples = 20, 200
    img = (np.random.default_rng(0).integers(0, 200, (n_pings, n_samples))
           .astype(np.uint8))
    depths     = np.full(n_pings, 0.5)
    max_ranges = np.full(n_pings, 5.0)
    cfg        = _make_config(nadir_blank_m=0.3)

    corrected, max_gr = _geometric_correct(img, depths, max_ranges, cfg)

    assert corrected.shape == img.shape
    assert corrected.dtype == np.float32


def test_geometric_correct_max_ground_range_lt_slant():
    """max_ground_range must be strictly less than median slant max_range."""
    n_pings = 10
    img        = np.ones((n_pings, 100), dtype=np.uint8)
    depths     = np.full(n_pings, 0.6)
    max_ranges = np.full(n_pings, 5.0)
    cfg        = _make_config(nadir_blank_m=0.2)

    _, max_gr = _geometric_correct(img, depths, max_ranges, cfg)

    expected_max_gr = np.sqrt(5.0 ** 2 - 0.6 ** 2)
    assert max_gr == pytest.approx(expected_max_gr, rel=1e-6), (
        "max_ground_range should be sqrt(slant² − depth²), not the raw slant range"
    )


def test_geometric_correct_nadir_blanked():
    """Center columns should be zero after nadir blanking."""
    n_pings, n_samples = 10, 200
    img        = np.full((n_pings, n_samples), 100, dtype=np.uint8)
    depths     = np.full(n_pings, 0.5)
    max_ranges = np.full(n_pings, 5.0)
    cfg        = _make_config(nadir_blank_m=0.3)

    corrected, max_gr = _geometric_correct(img, depths, max_ranges, cfg)

    center = n_samples // 2
    blank_pixels = int(0.3 / max_gr * (n_samples // 2))
    nadir_region = corrected[:, center - blank_pixels: center + blank_pixels]
    assert np.all(nadir_region == 0), "Nadir columns should be zeroed after blanking"


# ---------------------------------------------------------------------------
# _detect_boundary_per_ping
# ---------------------------------------------------------------------------

def test_boundary_detection_step_edge():
    """A single step transition in the row should be found on the correct side."""
    n = 200
    center = n // 2

    # Create a row with a clear step on starboard at index center+30
    row = np.ones(n, dtype=float) * 0.5
    row[center + 30:] = 1.5   # strong backscatter beyond position 30

    nadir_blank = 5
    port_k, stbd_k = _detect_boundary_per_ping(row, nadir_blank)

    # Starboard step should be detected near index 30 in nadir-first coords
    assert stbd_k is not None, "Starboard boundary should be detected"
    assert 25 <= stbd_k <= 35, f"Expected stbd_k ≈ 30, got {stbd_k}"


def test_boundary_detection_uniform_row():
    """Uniform (flat) row has no gradient; should return None on both sides."""
    row = np.ones(200, dtype=float)
    port_k, stbd_k = _detect_boundary_per_ping(row, nadir_blank_bins=5)
    assert port_k is None
    assert stbd_k is None


# ---------------------------------------------------------------------------
# _plot_canal_frame
# ---------------------------------------------------------------------------

def test_plot_canal_frame_writes_figure(tmp_path):
    from zanjerobot.stages.sidescan import _plot_canal_frame
    n_pings, n_samples = 300, 200
    rng = np.random.default_rng(2)
    ss = rng.random((n_pings, n_samples)).astype(np.float32)
    lat = np.full(n_pings, 33.50)
    lon = np.linspace(-111.82, -111.80, n_pings)
    heading = np.full(n_pings, 90.0)
    speed = np.full(n_pings, 1.0)
    cfg = _make_config(canal_frame_enabled=True, canal_pixel_size_m=0.5)
    # the figure now needs a USER centerline (no automatic PCA line)
    user_cl = (np.array([33.50, 33.50]), np.array([-111.82, -111.80]))
    assert _plot_canal_frame(ss, lat, lon, heading, speed, 10.0, tmp_path, cfg) is None
    cl = _plot_canal_frame(ss, lat, lon, heading, speed, 10.0, tmp_path, cfg,
                           centerline=user_cl)
    assert cl is not None
    assert (tmp_path / "canal_frame.png").exists()


# ---------------------------------------------------------------------------
# sort_pings_by_time — image rows must follow the datetime sort
# ---------------------------------------------------------------------------

def test_sort_pings_by_time_reorders_image_with_df():
    """Out-of-order timestamps: sorting the df alone would silently misalign every
    image row. The helper must reorder both by the same permutation."""
    import pandas as pd
    from zanjerobot.stages.sidescan import sort_pings_by_time

    t = pd.to_datetime(["2026-01-01 00:00:02", "2026-01-01 00:00:00",
                        "2026-01-01 00:00:01"])
    df = pd.DataFrame({"datetime": t, "latitude": [2.0, 0.0, 1.0]})
    img = np.array([[2, 2], [0, 0], [1, 1]], dtype=np.uint8)  # row value = time rank

    img2, df2 = sort_pings_by_time(img, df)

    assert df2["datetime"].is_monotonic_increasing
    assert list(df2.index) == [0, 1, 2]                        # reset, like before
    # each image row still belongs to its ping: row value == time rank == latitude
    assert np.array_equal(img2, np.array([[0, 0], [1, 1], [2, 2]]))
    assert list(df2["latitude"]) == [0.0, 1.0, 2.0]


def test_sort_pings_by_time_monotonic_is_noop():
    import pandas as pd
    from zanjerobot.stages.sidescan import sort_pings_by_time
    df = pd.DataFrame({"datetime": pd.date_range("2026-01-01", periods=3, freq="s"),
                       "latitude": [0.0, 1.0, 2.0]})
    img = np.arange(6, dtype=np.uint8).reshape(3, 2)
    img2, df2 = sort_pings_by_time(img, df)
    assert np.array_equal(img2, img)
    assert list(df2["latitude"]) == [0.0, 1.0, 2.0]


# ---------------------------------------------------------------------------
# run_sidescan result dict
# ---------------------------------------------------------------------------

def test_run_sidescan_exposes_arrays(tmp_path):
    import json as _json
    import pandas as pd
    from zanjerobot.stages.sidescan import run_sidescan

    n_pings, n_samples = 60, 40
    rng = np.random.default_rng(0)

    class _StubSonar:
        def __init__(self):
            t = pd.date_range("2026-01-01", periods=n_pings, freq="s")
            self.df = pd.DataFrame({
                "survey": ["sidescan"] * n_pings,
                "datetime": t,
                "latitude": np.full(n_pings, 33.50),
                "longitude": np.linspace(-111.82, -111.80, n_pings),
                "gps_heading": np.full(n_pings, 90.0),
                "gps_speed": np.full(n_pings, 1.0),
                "water_depth": np.full(n_pings, 0.5),
                "max_range": np.full(n_pings, 5.0),
                "bottom_index": np.full(n_pings, n_samples // 4),
            })
            self._img = rng.integers(0, 200, (n_pings, n_samples)).astype(np.uint8)
        def image(self, which):
            return self._img

    # empty obstruction zones -> edge detection returns early
    zones = tmp_path / "zones.geojson"
    zones.write_text(_json.dumps({"type": "FeatureCollection", "features": []}))

    cfg = _make_config()
    res = run_sidescan(_StubSonar(), str(zones), str(tmp_path), cfg)
    assert "ping_heading" in res and len(res["ping_heading"]) == n_pings
    assert "ping_speed" in res and len(res["ping_speed"]) == n_pings
    assert "max_ground_range" in res and res["max_ground_range"] > 0
    # trim disabled here -> no trim meta persisted, params are None
    assert res["trim_centerline_latlon"] is None
    assert not (tmp_path / "03_sidescan" / "canal_trim.json").exists()


def test_run_sidescan_persists_trim_meta_when_trimming(tmp_path):
    import json as _json
    import pandas as pd
    from zanjerobot.stages.sidescan import run_sidescan
    from zanjerobot.core.canal_trim import load_canal_trim_meta

    n_pings, n_samples = 60, 40
    rng = np.random.default_rng(3)

    class _StubSonar:
        def __init__(self):
            t = pd.date_range("2026-01-01", periods=n_pings, freq="s")
            self.df = pd.DataFrame({
                "survey": ["sidescan"] * n_pings,
                "datetime": t,
                "latitude": np.full(n_pings, 33.50),
                "longitude": np.linspace(-111.82, -111.80, n_pings),
                "gps_heading": np.full(n_pings, 90.0),
                "gps_speed": np.full(n_pings, 1.0),
                "water_depth": np.full(n_pings, 0.5),
                "max_range": np.full(n_pings, 5.0),
                "bottom_index": np.full(n_pings, n_samples // 4),
            })
            self._img = rng.integers(0, 200, (n_pings, n_samples)).astype(np.uint8)
        def image(self, which):
            return self._img

    zones = tmp_path / "zones.geojson"
    zones.write_text(_json.dumps({"type": "FeatureCollection", "features": []}))

    cfg = _make_config(canal_trim_enabled=True, canal_trim_half_width_m=8.5)
    centerline = (np.array([33.499, 33.501]), np.array([-111.82, -111.80]))
    res = run_sidescan(_StubSonar(), str(zones), str(tmp_path), cfg,
                       centerline=centerline)
    # returned trim params reflect what the trim actually used
    assert res["trim_half_width_m"] == 8.5
    assert np.allclose(res["trim_centerline_latlon"][0], centerline[0])
    # persisted to disk so the map's band (and a later regen) can match by construction
    meta = load_canal_trim_meta(tmp_path)
    assert meta is not None
    assert meta["half_width_m"] == 8.5
    assert np.allclose(meta["centerline_lon"], centerline[1])


def test_run_sidescan_explicit_half_width_overrides_config(tmp_path):
    """The notebook passes CANAL_HALF_WIDTH_M explicitly; it must drive the trim,
    the persisted meta, and the returned params — NOT the yaml value."""
    import json as _json
    import pandas as pd
    from zanjerobot.stages.sidescan import run_sidescan
    from zanjerobot.core.canal_trim import load_canal_trim_meta

    n_pings, n_samples = 60, 40
    rng = np.random.default_rng(3)

    class _StubSonar:
        def __init__(self):
            t = pd.date_range("2026-01-01", periods=n_pings, freq="s")
            self.df = pd.DataFrame({
                "survey": ["sidescan"] * n_pings,
                "datetime": t,
                "latitude": np.full(n_pings, 33.50),
                "longitude": np.linspace(-111.82, -111.80, n_pings),
                "gps_heading": np.full(n_pings, 90.0),
                "gps_speed": np.full(n_pings, 1.0),
                "water_depth": np.full(n_pings, 0.5),
                "max_range": np.full(n_pings, 5.0),
                "bottom_index": np.full(n_pings, n_samples // 4),
            })
            self._img = rng.integers(0, 200, (n_pings, n_samples)).astype(np.uint8)
        def image(self, which):
            return self._img

    zones = tmp_path / "zones.geojson"
    zones.write_text(_json.dumps({"type": "FeatureCollection", "features": []}))

    cfg = _make_config(canal_trim_enabled=True, canal_trim_half_width_m=8.5)
    # centerline along the boat track, so W actually grades the cutoff (a centerline
    # far off-track saturates every ping at max_ground_range and hides the difference)
    centerline = (np.array([33.50, 33.50]), np.array([-111.82, -111.80]))

    over_dir = tmp_path / "override"; over_dir.mkdir()
    cfg_dir = tmp_path / "from_config"; cfg_dir.mkdir()
    res = run_sidescan(_StubSonar(), str(zones), str(over_dir), cfg,
                       centerline=centerline, half_width_m=3.0)
    res_cfg = run_sidescan(_StubSonar(), str(zones), str(cfg_dir), cfg,
                           centerline=centerline)

    assert res["trim_half_width_m"] == 3.0
    assert load_canal_trim_meta(over_dir)["half_width_m"] == 3.0
    # the yaml value still drives the run that doesn't override (CLI path)
    assert res_cfg["trim_half_width_m"] == 8.5
    assert load_canal_trim_meta(cfg_dir)["half_width_m"] == 8.5
    # and the override reached the real cutoff computation, not just the reported value
    assert np.nanmax(res["cutoff_range_m"]) < np.nanmax(res_cfg["cutoff_range_m"])


def test_run_sidescan_no_trim_meta_when_trim_step_fails(tmp_path, monkeypatch):
    """canal_trim.json must never describe a cutoff array that was never written.

    Regression: the meta was saved BEFORE the trim ran, so an interrupted run left
    canal_trim.json advertising a W that cutoff_range.npy did not reflect — the map
    then drew a band the data did not match, with nothing detecting the drift."""
    import json as _json
    import pandas as pd
    from zanjerobot.stages import sidescan as ss_mod
    from zanjerobot.stages.sidescan import run_sidescan
    from zanjerobot.core.canal_trim import load_canal_trim_meta

    n_pings, n_samples = 60, 40
    rng = np.random.default_rng(3)

    class _StubSonar:
        def __init__(self):
            t = pd.date_range("2026-01-01", periods=n_pings, freq="s")
            self.df = pd.DataFrame({
                "survey": ["sidescan"] * n_pings,
                "datetime": t,
                "latitude": np.full(n_pings, 33.50),
                "longitude": np.linspace(-111.82, -111.80, n_pings),
                "gps_heading": np.full(n_pings, 90.0),
                "gps_speed": np.full(n_pings, 1.0),
                "water_depth": np.full(n_pings, 0.5),
                "max_range": np.full(n_pings, 5.0),
                "bottom_index": np.full(n_pings, n_samples // 4),
            })
            self._img = rng.integers(0, 200, (n_pings, n_samples)).astype(np.uint8)
        def image(self, which):
            return self._img

    zones = tmp_path / "zones.geojson"
    zones.write_text(_json.dumps({"type": "FeatureCollection", "features": []}))

    def _boom(*a, **kw):
        raise RuntimeError("interrupted mid-trim")
    monkeypatch.setattr(ss_mod, "_trim_to_canal", _boom)

    cfg = _make_config(canal_trim_enabled=True, canal_trim_half_width_m=8.5)
    centerline = (np.array([33.50, 33.50]), np.array([-111.82, -111.80]))
    with pytest.raises(RuntimeError):
        run_sidescan(_StubSonar(), str(zones), str(tmp_path), cfg,
                     centerline=centerline, half_width_m=3.0)

    assert load_canal_trim_meta(tmp_path) is None
    assert not (tmp_path / "03_sidescan" / "canal_trim.json").exists()


# ---------------------------------------------------------------------------
# gps_heading units: sonarlight reports RADIANS, zanjerobot georeferences in DEGREES
# ---------------------------------------------------------------------------

def test_heading_series_to_degrees_converts_radians():
    from zanjerobot.core.georef import heading_series_to_degrees
    rad = np.array([0.0, np.pi / 2, np.pi, 3 * np.pi / 2, 2 * np.pi])
    deg = heading_series_to_degrees(rad)
    assert np.allclose(deg, [0.0, 90.0, 180.0, 270.0, 0.0], atol=1e-6)


def test_run_sidescan_heading_treated_as_radians(tmp_path):
    """Regression: gps_heading is radians. A boat heading east (pi/2 rad) must come
    out as ~90 deg, NOT collapse to ~0 (the units bug that mis-placed every return)."""
    import json as _json
    import pandas as pd
    from zanjerobot.stages.sidescan import run_sidescan

    n_pings, n_samples = 60, 40
    rng = np.random.default_rng(1)

    class _StubSonar:
        def __init__(self):
            t = pd.date_range("2026-01-01", periods=n_pings, freq="s")
            self.df = pd.DataFrame({
                "survey": ["sidescan"] * n_pings,
                "datetime": t,
                "latitude": np.full(n_pings, 33.50),
                "longitude": np.linspace(-111.82, -111.80, n_pings),
                "gps_heading": np.full(n_pings, np.pi / 2),   # RADIANS = due east (90 deg)
                "gps_speed": np.full(n_pings, 1.0),
                "water_depth": np.full(n_pings, 0.5),
                "max_range": np.full(n_pings, 5.0),
                "bottom_index": np.full(n_pings, n_samples // 4),
            })
            self._img = rng.integers(0, 200, (n_pings, n_samples)).astype(np.uint8)
        def image(self, which):
            return self._img

    zones = tmp_path / "zones.geojson"
    zones.write_text(_json.dumps({"type": "FeatureCollection", "features": []}))

    res = run_sidescan(_StubSonar(), str(zones), str(tmp_path), _make_config())
    hd = np.median(res["ping_heading"])
    assert abs(hd - 90.0) < 2.0, (
        f"heading should be ~90 deg (east), got {hd:.1f} — gps_heading is being "
        f"treated as degrees instead of radians"
    )


# ---------------------------------------------------------------------------
# georectify_sidescan — cross-track scale must be GROUND range, not slant
# ---------------------------------------------------------------------------

def test_georectify_honors_explicit_ground_range():
    """The corrected image's cross-track axis spans ±max_ground_range =
    sqrt(slant² − depth²), NOT the raw slant max_range. Passing the true ground
    range must override the internal median(slant) fallback — otherwise the
    mosaic/tiles are stretched cross-track by slant/ground relative to the
    cutoff/feature frame."""
    from zanjerobot.core.georef import georectify_sidescan

    n_pings, n_samples = 10, 64
    img = np.zeros((n_pings, n_samples), dtype=np.float32)
    img[:, -1] = 100.0                       # far-starboard return on every ping
    lat = np.full(n_pings, 33.5)
    lon = np.linspace(-111.8, -111.7999, n_pings)
    heading = np.zeros(n_pings)              # north; starboard = east
    slant = np.full(n_pings, 20.0)

    # explicit ground range 10 m must reproduce the slant=10 result exactly...
    r_explicit, t_explicit = georectify_sidescan(
        img, lat, lon, heading, slant, pixel_size_m=0.5, max_ground_range=10.0)
    r_ten, t_ten = georectify_sidescan(
        img, lat, lon, heading, np.full(n_pings, 10.0), pixel_size_m=0.5)
    assert r_explicit.shape == r_ten.shape
    assert np.allclose(r_explicit, r_ten)
    # ...and differ from the slant=20 fallback: same-size raster (uniform east
    # offset), but its origin sits ~10 m further east (doubled ground range)
    _, t_slant = georectify_sidescan(img, lat, lon, heading, slant, pixel_size_m=0.5)
    assert t_explicit["x_min"] == pytest.approx(t_ten["x_min"], abs=1e-9)
    m_per_deg_lon = 111_320.0 * np.cos(np.radians(33.5))
    east_shift_m = (t_slant["x_min"] - t_explicit["x_min"]) * m_per_deg_lon
    assert east_shift_m == pytest.approx(10.0, abs=1.0)


# ---------------------------------------------------------------------------
# Excluded-band record: EXCLUDE is FLAGGED on the sidescan side, never cut
# ---------------------------------------------------------------------------

def _stub_sonar(n_pings=60, n_samples=40):
    import pandas as pd
    rng = np.random.default_rng(0)

    class _StubSonar:
        def __init__(self):
            t = pd.date_range("2026-01-01", periods=n_pings, freq="s")
            self.df = pd.DataFrame({
                "survey": ["sidescan"] * n_pings,
                "datetime": t,
                "latitude": np.full(n_pings, 33.50),
                "longitude": np.linspace(-111.82, -111.80, n_pings),
                "gps_heading": np.full(n_pings, 90.0),
                "gps_speed": np.full(n_pings, 1.0),
                "water_depth": np.full(n_pings, 0.5),
                "max_range": np.full(n_pings, 5.0),
                "bottom_index": np.full(n_pings, n_samples // 4),
            })
            self._img = rng.integers(0, 200, (n_pings, n_samples)).astype(np.uint8)
        def image(self, which):
            return self._img
    return _StubSonar()


def _empty_zones(tmp_path):
    import json as _json
    zones = tmp_path / "zones.geojson"
    zones.write_text(_json.dumps({"type": "FeatureCollection", "features": []}))
    return str(zones)


def test_run_sidescan_records_the_excluded_stretch_as_ping_ranges(tmp_path):
    from zanjerobot.stages.sidescan import run_sidescan
    from zanjerobot.core.excluded_bands import load_excluded_bands
    # the stub's pings are 1 Hz from 2026-01-01T00:00:00; drop the first 10 s
    run_sidescan(_stub_sonar(), _empty_zones(tmp_path), str(tmp_path), _make_config(),
                 exclude_time_ranges=[("2026-01-01T00:00:00", "2026-01-01T00:00:09")])
    rec = load_excluded_bands(tmp_path)
    assert rec is not None
    assert rec["ping_ranges"] == [[0, 10]]


def test_run_sidescan_carries_the_metre_bands_through_for_reading(tmp_path):
    from zanjerobot.stages.sidescan import run_sidescan
    from zanjerobot.core.excluded_bands import load_excluded_bands
    run_sidescan(_stub_sonar(), _empty_zones(tmp_path), str(tmp_path), _make_config(),
                 exclude_time_ranges=[("2026-01-01T00:00:00", "2026-01-01T00:00:09")],
                 exclude_spec=[(0, 1071)], exclude_bands_m=[(0.0, 1071.0)])
    rec = load_excluded_bands(tmp_path)
    assert rec["spec"] == [[0, 1071]]
    assert rec["bands_m"] == [[0.0, 1071.0]]
    # the field names the axis and says the metres are not re-usable across channels
    assert "downscan" in rec["bands_m_axis"] and "NOT the same axis" in rec["bands_m_axis"]


def test_run_sidescan_keeps_every_ping_despite_the_bands(tmp_path):
    """The whole point: the imagery is flagged, not trimmed."""
    from zanjerobot.stages.sidescan import run_sidescan
    n = 60
    full = run_sidescan(_stub_sonar(), _empty_zones(tmp_path), str(tmp_path / "a"),
                        _make_config())
    banded = run_sidescan(_stub_sonar(), _empty_zones(tmp_path), str(tmp_path / "b"),
                          _make_config(),
                          exclude_time_ranges=[("2026-01-01T00:00:00", "2026-01-02")])
    assert len(banded["ping_lat"]) == len(full["ping_lat"]) == n
    assert banded["sidescan_corrected"].shape == full["sidescan_corrected"].shape
    assert banded["excluded_bands"].ping_mask().all()      # every ping flagged, none cut


def test_run_sidescan_returns_bands_ready_for_the_map_and_labels(tmp_path):
    from zanjerobot.stages.sidescan import run_sidescan
    res = run_sidescan(_stub_sonar(), _empty_zones(tmp_path), str(tmp_path),
                       _make_config(),
                       exclude_time_ranges=[("2026-01-01T00:00:00", "2026-01-01T00:00:09")])
    eb = res["excluded_bands"]
    assert eb.contains_latlon(res["ping_lat"][0], res["ping_lon"][0]) is True
    assert eb.contains_latlon(res["ping_lat"][-1], res["ping_lon"][-1]) is False


def test_run_sidescan_without_bands_records_an_empty_list(tmp_path):
    """An explicit 'nothing was excluded' beats an absent record a consumer must guess at."""
    from zanjerobot.stages.sidescan import run_sidescan
    from zanjerobot.core.excluded_bands import load_excluded_bands
    res = run_sidescan(_stub_sonar(), _empty_zones(tmp_path), str(tmp_path),
                       _make_config())
    assert load_excluded_bands(tmp_path)["ping_ranges"] == []
    assert not res["excluded_bands"]
