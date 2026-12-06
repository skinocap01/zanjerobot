import numpy as np
import pytest
from zanjerobot.core.geometry import latlon_to_xyz, path_distance, distance_to_latlon


def test_latlon_to_xyz_phoenix():
    """ECEF values for a Phoenix-area coordinate are in the expected range."""
    X, Y, Z = latlon_to_xyz(np.array([33.5]), np.array([-111.8]))
    # Phoenix is ~6370 km from Earth's center; X/Y/Z each within that range
    r = np.sqrt(X**2 + Y**2 + Z**2)
    assert 6_350_000 < r[0] < 6_390_000, f"Unexpected radius: {r[0]}"
    # Longitude -111.8 deg → X negative, Y negative (third quadrant on equatorial plane)
    assert X[0] < 0
    assert Y[0] < 0


def test_path_distance_monotonic():
    """path_distance returns a monotonically increasing array."""
    lat = np.linspace(33.50, 33.51, 50)
    lon = np.linspace(-111.82, -111.81, 50)
    d = path_distance(lat, lon)
    assert len(d) == 50
    assert np.all(np.diff(d) > 0), "Distance should be strictly increasing"


def test_path_distance_first_element():
    """First element is the ECEF distance from point 0 to the reference."""
    # If the first point IS the reference, distance[0] should be ~0
    lat = np.array([33.50565, 33.50566])
    lon = np.array([-111.82092, -111.82091])
    d = path_distance(lat, lon, ref_lat=33.50565, ref_lon=-111.82092)
    assert d[0] < 5.0, f"Expected near-zero first element, got {d[0]}"


def test_distance_to_latlon_roundtrip():
    """distance_to_latlon correctly recovers coordinates at known distances."""
    lat = np.linspace(33.50, 33.51, 100)
    lon = np.linspace(-111.82, -111.81, 100)
    dist = path_distance(lat, lon)

    # Query at the midpoint distance
    mid_dist = dist[50]
    lat_interp, lon_interp = distance_to_latlon(mid_dist, dist, lat, lon)
    assert abs(lat_interp - lat[50]) < 1e-5
    assert abs(lon_interp - lon[50]) < 1e-5


from zanjerobot.core.geometry import to_local_enu, from_local_enu, EARTH_RADIUS_M


def test_to_local_enu_origin_is_zero():
    e, n = to_local_enu(33.5, -111.8, 33.5, -111.8)
    assert abs(float(e)) < 1e-6 and abs(float(n)) < 1e-6


def test_to_local_enu_east_and_north_signs():
    # A point north and east of the origin has +north and +east.
    e, n = to_local_enu(33.51, -111.79, 33.50, -111.80)
    assert float(n) > 0, "higher latitude → +north"
    assert float(e) > 0, "higher (less negative) longitude → +east"


def test_enu_roundtrip():
    lat = np.array([33.500, 33.505, 33.510])
    lon = np.array([-111.820, -111.815, -111.810])
    e, n = to_local_enu(lat, lon, 33.505, -111.815)
    lat2, lon2 = from_local_enu(e, n, 33.505, -111.815)
    assert np.allclose(lat, lat2, atol=1e-9)
    assert np.allclose(lon, lon2, atol=1e-9)


def test_to_local_enu_matches_legacy_gps_compare_formula():
    # Behaviour-preserving migration check: geometry.to_local_enu must equal
    # the spherical formula gps_compare used before delegating.
    lat, lon, lat0, lon0 = 33.51, -111.79, 33.50, -111.80
    e, n = to_local_enu(lat, lon, lat0, lon0)
    exp_e = np.radians(lon - lon0) * np.cos(np.radians(lat0)) * EARTH_RADIUS_M
    exp_n = np.radians(lat - lat0) * EARTH_RADIUS_M
    assert float(e) == pytest.approx(exp_e)
    assert float(n) == pytest.approx(exp_n)


# ---------------------------------------------------------------------------
# path_distance is a HORIZONTAL path length
# ---------------------------------------------------------------------------

def test_path_distance_measures_horizontal_travel_only():
    """A USV on a canal has ~zero true vertical displacement, so altitude in a
    cumulative path length only integrates GPS noise — a one-way ratchet that can
    inflate but never cancel (1,354 m of it on newsite_reach2_tile3_0707)."""
    lat0, dlon_deg = 33.50, 0.01
    lat = np.full(200, lat0)
    lon = np.linspace(-111.80, -111.80 + dlon_deg, 200)
    d = path_distance(lat, lon, ref_lat=lat0, ref_lon=-111.80)
    # Exact for a constant-latitude track on the WGS84 ellipsoid: the radius of the
    # parallel is N(lat)*cos(lat), with N the prime-vertical radius of curvature.
    a, b = 6_378_137.0, 6_356_752.3142
    e2 = 1 - (b / a) ** 2
    N = a / np.sqrt(1 - e2 * np.sin(np.radians(lat0)) ** 2)
    expected = N * np.cos(np.radians(lat0)) * np.radians(dlon_deg)
    assert (d[-1] - d[0]) == pytest.approx(expected, rel=1e-6)


def test_path_distance_refuses_a_legacy_altitude_argument():
    """Old call shape was path_distance(lat, lon, alt, ...). It must fail loudly
    rather than silently reinterpreting the altitude array as ref_lat."""
    lat = np.full(5, 33.5)
    lon = np.linspace(-111.8, -111.79, 5)
    with pytest.raises(TypeError):
        path_distance(lat, lon, np.zeros(5), ref_lat=33.5, ref_lon=-111.8)


# ---------------------------------------------------------------------------
# Altitude dropout detection (surfaced, since nothing consumes altitude now)
# ---------------------------------------------------------------------------

def test_implausible_altitude_flags_zero_dropouts():
    from zanjerobot.core.geometry import implausible_altitude_mask
    alt = np.full(100, 339.0) + np.random.default_rng(0).normal(0, 0.5, 100)
    alt[[10, 50, 51]] = 0.0                      # GPS altitude dropouts
    mask = implausible_altitude_mask(alt)
    assert mask.sum() == 3
    assert list(np.flatnonzero(mask)) == [10, 50, 51]


def test_implausible_altitude_ignores_ordinary_jitter():
    from zanjerobot.core.geometry import implausible_altitude_mask
    alt = np.full(100, 339.0) + np.random.default_rng(1).normal(0, 2.0, 100)
    assert not implausible_altitude_mask(alt).any()


def test_implausible_altitude_flags_non_finite():
    from zanjerobot.core.geometry import implausible_altitude_mask
    alt = np.full(20, 339.0)
    alt[3] = np.nan
    assert implausible_altitude_mask(alt)[3]


def test_implausible_altitude_on_an_all_zero_column_flags_nothing():
    """Synthetic CSVs carry gps_altitude = 0 throughout; that is consistent, not a dropout."""
    from zanjerobot.core.geometry import implausible_altitude_mask
    assert not implausible_altitude_mask(np.zeros(50)).any()
