import numpy as np

EARTH_RADIUS_M = 6_371_008.8  # mean Earth radius (IUGG); shared with analysis.gps_compare


def to_local_enu(lat, lon, lat0, lon0):
    """Equirectangular projection to local East/North metres about (lat0, lon0).

    Returns (east, north). Accurate to well under a metre over the ~km extent of
    a canal survey — far below the GPS error floor — and gives an unambiguous
    horizontal plane for signed cross-canal offsets.
    """
    lat = np.asarray(lat, dtype=float)
    lon = np.asarray(lon, dtype=float)
    east = np.radians(lon - lon0) * np.cos(np.radians(lat0)) * EARTH_RADIUS_M
    north = np.radians(lat - lat0) * EARTH_RADIUS_M
    return east, north


def from_local_enu(east, north, lat0, lon0):
    """Inverse of :func:`to_local_enu`. Returns (lat, lon) in degrees."""
    east = np.asarray(east, dtype=float)
    north = np.asarray(north, dtype=float)
    lat = lat0 + np.degrees(north / EARTH_RADIUS_M)
    lon = lon0 + np.degrees(east / (EARTH_RADIUS_M * np.cos(np.radians(lat0))))
    return lat, lon


def latlon_to_xyz(
    lat: np.ndarray,
    lon: np.ndarray,
    alt: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Convert WGS84 geographic coordinates to ECEF Cartesian (meters).

    Uses the WGS84 ellipsoid:
        semi-major axis a = 6_378_137.0 m
        semi-minor axis b = 6_356_752.3142 m
    """
    lat = np.radians(np.asarray(lat, dtype=float))
    lon = np.radians(np.asarray(lon, dtype=float))
    h   = np.asarray(alt, dtype=float) if alt is not None else np.zeros(lat.shape)

    _a  = 6_378_137.0
    _b  = 6_356_752.3142
    _e2 = 1 - (_b / _a) ** 2

    R = _a / np.sqrt(1 - _e2 * np.sin(lat) ** 2)
    X = (R + h) * np.cos(lat) * np.cos(lon)
    Y = (R + h) * np.cos(lat) * np.sin(lon)
    Z = (R * (1 - _e2) + h) * np.sin(lat)
    return X, Y, Z


def implausible_altitude_mask(alt, max_deviation_m: float = 50.0) -> np.ndarray:
    """Boolean mask of GPS altitude values that cannot be real for this survey.

    True where the value is non-finite, or deviates from the track median by more
    than ``max_deviation_m``. A canal survey holds one water level, so a reading
    tens of metres off is a receiver dropout, not terrain — ``newsite_reach2_tile3_0707``
    carries 36 rows of exactly 0.0 m against a 339 m canal.

    Nothing consumes altitude any more (see :func:`path_distance`), so this exists
    to SURFACE those rows rather than silently carry them: an altitude dropout is a
    receiver hiccup worth knowing about even when the horizontal fix survives it
    (on that run it did — normal lat/lon, normal speed, dgps fix throughout).
    """
    alt = np.asarray(alt, dtype=float)
    bad = ~np.isfinite(alt)
    good = alt[~bad]
    if good.size:
        bad |= np.abs(alt - np.median(good)) > float(max_deviation_m)
    return bad


def path_distance(
    lat: np.ndarray,
    lon: np.ndarray,
    *,
    ref_lat: float = 33.50565,
    ref_lon: float = -111.82092,
) -> np.ndarray:
    """Cumulative HORIZONTAL along-path distance (meters), anchored to a reference point.

    Returns a 1-D array of length len(lat). The first element is the distance from
    the first GPS point to the reference. Subsequent elements accumulate inter-point
    step distances along the ellipsoid surface.

    The reference point only shifts the distance-axis origin; it does not affect
    depth values or detection results.

    **Altitude is deliberately excluded.** It used to be passed in and summed into
    every step, which integrates GPS vertical noise into the distance axis — a
    one-way ratchet, since a step length can only grow. A USV holds one water level,
    so the true vertical displacement is ~0 and every "vertical metre" was noise. On
    ``newsite_reach2_tile3_0707`` that inflated a 2,489 m survey to 4,160 m (+67%), of which
    1,354 m came from 36 dropout rows reading 0.0 m; across the other eleven runs the
    inflation ran 2.3-9.5%. It also made the downscan axis disagree with the sidescan
    one, which never passed altitude. ``ref_lat``/``ref_lon`` are keyword-only so a
    legacy ``path_distance(lat, lon, alt, ...)`` call fails loudly instead of binding
    the altitude array to ``ref_lat``. Use :func:`implausible_altitude_mask` to check
    altitude quality.
    """
    lat = np.asarray(lat, dtype=float)
    lon = np.asarray(lon, dtype=float)

    X, Y, Z = latlon_to_xyz(lat, lon)
    X_ref, Y_ref, Z_ref = latlon_to_xyz(ref_lat, ref_lon)

    dist_to_ref = np.sqrt(
        (X[0] - X_ref) ** 2 + (Y[0] - Y_ref) ** 2 + (Z[0] - Z_ref) ** 2
    )
    step_m = np.sqrt(np.diff(X) ** 2 + np.diff(Y) ** 2 + np.diff(Z) ** 2)
    # Replace exactly-zero steps (stationary boat) with a tiny epsilon so that
    # np.interp receives a strictly-increasing x-array.  Do NOT add epsilon to
    # every step — that inflates total distance by O(N × 5 mm) ≈ tens of metres.
    step_m = np.where(step_m == 0, 1e-6, step_m)
    return np.concatenate([[dist_to_ref], np.cumsum(step_m) + dist_to_ref])


def distance_to_latlon(
    target_distance: float,
    distances: np.ndarray,
    latitudes: np.ndarray,
    longitudes: np.ndarray,
) -> tuple[float, float]:
    """Interpolate GPS coordinates for a given along-path distance value.

    Used to map detected obstruction zone boundaries (expressed as distances)
    back to lat/lon coordinates for GeoJSON export and mapping.
    """
    lat = np.interp(target_distance, distances, latitudes)
    lon = np.interp(target_distance, distances, longitudes)
    return float(lat), float(lon)


def fit_centerline(lat, lon, alt=None):
    """First principal axis (in ECEF) of a segment's GPS points, plus a curvature residual."""
    X, Y, Z = latlon_to_xyz(lat, lon, alt)
    pts = np.column_stack([X, Y, Z])
    origin = pts.mean(axis=0)
    centered = pts - origin
    _, _, vt = np.linalg.svd(centered, full_matrices=False)
    axis = vt[0] / np.linalg.norm(vt[0])
    along = centered @ axis
    perp = centered - np.outer(along, axis)
    residual_rms_m = float(np.sqrt((perp ** 2).sum(axis=1).mean()))
    return {"origin": origin, "axis": axis, "residual_rms_m": residual_rms_m}


def project_to_centerline(lat, lon, centerline, alt=None):
    """Signed along-canal coordinate (m) of each ping, projected onto the fitted axis."""
    X, Y, Z = latlon_to_xyz(lat, lon, alt)
    pts = np.column_stack([X, Y, Z])
    return (pts - centerline["origin"]) @ centerline["axis"]


