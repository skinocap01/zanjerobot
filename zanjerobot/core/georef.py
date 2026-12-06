import numpy as np


def heading_series_to_degrees(gps_heading) -> np.ndarray:
    """Convert a sonarlight ``gps_heading`` series (RADIANS, [0, 2π)) to degrees.

    sonarlight reports ``gps_heading`` in radians, but zanjerobot's sidescan
    georeferencing (``pixel_to_latlon`` and the heading smoothing in
    ``run_sidescan``) works in degrees. Read gps_heading through this helper so
    the radians→degrees conversion lives in exactly one place. Treating the raw
    radian value as degrees collapses every heading to ≈0° (North) and mis-places
    every sidescan return by the boat's true course angle.
    """
    return np.degrees(np.asarray(gps_heading, dtype=float)) % 360.0


def ping_keep_mask(speed, heading_deg, times,
                   min_speed_mps: float = 0.0,
                   max_turn_degs: float = 0.0) -> np.ndarray:
    """Per-ping keep mask for the sidescan mosaic. True = render this ping.

    Two gates, ANDed; each is off when its threshold is <= 0:

    ``min_speed_mps``  drops the station-keeping dwell, where the boat holds
    position and paints a 360 deg disc from one spot. Measured on the dirty 07-07
    survey (Here4 frame): 0.25 m/s drops 29.4% of pings but only 0.93% of ground
    inside the canal trim band — those pings are ~32:1 re-looks at bed a clean
    pass already covered.

    ``max_turn_degs`` drops pivots, where consecutive swaths rotate faster than
    the boat advances and cross each other. 45 deg/s costs 0.17% of in-band
    ground. Note 15 deg/s was measured and REJECTED: it costs 2.92% of in-band
    ground and removes turn imagery that is already clean once the Here4 track is
    underneath it.

    ``heading_deg`` must be the same heading the mosaic is drawn with (the
    ``smooth_track`` output), not raw gps_heading — the turn rate has to describe
    the swath that actually gets rendered. Unwrapped before differencing, so a
    track crossing 0/360 does not read as a full-circle spike.
    """
    speed = np.asarray(speed, dtype=float)
    n = speed.size
    keep = np.ones(n, dtype=bool)
    if n == 0:
        return keep

    if min_speed_mps and min_speed_mps > 0:
        with np.errstate(invalid="ignore"):
            keep &= speed >= min_speed_mps

    if max_turn_degs and max_turn_degs > 0 and n >= 2:
        t = np.asarray(times, dtype=float)
        h = np.degrees(np.unwrap(np.radians(np.asarray(heading_deg, dtype=float))))
        dt = np.gradient(t)
        rate = np.abs(np.gradient(h) / np.maximum(np.abs(dt), 1e-6))
        with np.errstate(invalid="ignore"):
            keep &= rate <= max_turn_degs
    return keep


def pixel_to_latlon(
    ping_lat: float,
    ping_lon: float,
    heading_deg: float,
    ground_range_m: float,
    side: str,
) -> tuple[float, float]:
    """Convert a sidescan pixel position to geographic coordinates.

    Given the vessel's position, heading, and the pixel's ground-range distance,
    compute the lat/lon of the pixel.

    Port side is 90 degrees left of heading; starboard is 90 degrees right.
    Uses simple equirectangular projection (acceptable for <100 m offsets).
    """
    bearing = heading_deg - 90.0 if side == "port" else heading_deg + 90.0
    bearing_rad = np.radians(bearing)

    m_per_deg_lat = 111_320.0
    m_per_deg_lon = 111_320.0 * np.cos(np.radians(ping_lat))

    dlat = ground_range_m * np.cos(bearing_rad) / m_per_deg_lat
    dlon = ground_range_m * np.sin(bearing_rad) / m_per_deg_lon

    return ping_lat + dlat, ping_lon + dlon


def col_ground_range(n_samples, max_ground_range):
    """Per-column ground range and side sign for the corrected sidescan layout.

    Center column is nadir; port (si < center) is left of heading, starboard
    right. Returns (gr, side_sign) each shape (n_samples,): gr in metres,
    side_sign in {-90 (port), +90 (starboard)} degrees relative to heading.
    """
    center = n_samples // 2
    si = np.arange(n_samples)
    port = si < center
    pixel_frac = np.where(port, (center - si) / max(center, 1),
                          (si - center) / max(n_samples - center, 1))
    gr = pixel_frac * max_ground_range
    side_sign = np.where(port, -90.0, 90.0)
    return gr, side_sign


def iter_sidescan_returns(ss_img, ping_lat, ping_lon, ping_heading,
                          max_ground_range, step_ping=None, step_sample=None):
    """Georeference every non-zero sidescan return to lat/lon (vectorised).

    Shared by the north-up rasterizer (georectify_sidescan) and the canal-frame
    binner. Column→ground-range uses the corrected image layout: center column
    is nadir, port is left (fraction toward far = (center-si)/center), starboard
    is right ((si-center)/(n_samples-center)). Port is 90° left of heading,
    starboard 90° right (matching pixel_to_latlon). Returns (lats, lons, vals).

    By default uses EVERY ping and sample (``step_ping = step_sample = 1``) at full
    resolution — the whole ``(n_pings, n_samples)`` grid is projected with numpy
    broadcasting, so it is fast and memory-bound rather than loop-bound. Pass a
    step > 1 only to deliberately subsample.
    """
    ss_img = np.asarray(ss_img)
    n_pings, n_samples = ss_img.shape
    center = n_samples // 2
    if step_ping is None:
        step_ping = 1
    if step_sample is None:
        step_sample = 1

    img  = ss_img[::step_ping, ::step_sample]
    plat = np.asarray(ping_lat, float)[::step_ping]
    plon = np.asarray(ping_lon, float)[::step_ping]
    phdg = np.asarray(ping_heading, float)[::step_ping]
    si   = np.arange(0, n_samples, step_sample)            # original column indices

    gr, side_sign = col_ground_range(n_samples, max_ground_range)
    if step_sample != 1:
        gr = gr[::step_sample]
        side_sign = side_sign[::step_sample]
    br = np.radians(phdg[:, None] + side_sign[None, :])    # (nrow, ncol)

    m_per_deg_lat = 111_320.0
    m_per_deg_lon = 111_320.0 * np.cos(np.radians(plat))   # (nrow,)
    lat = plat[:, None] + gr[None, :] * np.cos(br) / m_per_deg_lat
    lon = plon[:, None] + gr[None, :] * np.sin(br) / m_per_deg_lon[:, None]

    mask = img > 0
    return lat[mask], lon[mask], img[mask].astype(np.float32)


def georectify_sidescan(
    ss_img: np.ndarray,
    ping_lat: np.ndarray,
    ping_lon: np.ndarray,
    ping_heading: np.ndarray,
    ping_max_range: np.ndarray,
    pixel_size_m: float = 0.1,
    max_ground_range: float | None = None,
    keep: np.ndarray | None = None,
) -> tuple[np.ndarray, dict]:
    """Georectify a corrected sidescan image into a north-up raster grid.

    ``max_ground_range`` is the corrected image's true cross-track half-extent
    (sqrt(slant² − depth²), as computed by _geometric_correct). Pass it whenever
    available; the median(ping_max_range) fallback uses the raw SLANT range and
    over-stretches the cross-track scale by slant/ground.

    ``keep`` is an optional per-ping boolean mask (see ``ping_keep_mask``); False
    pings contribute no returns. It is applied here rather than upstream so the
    caller's heading smoothing still sees the full contiguous ping series.

    Returns:
        raster:    2D numpy array (rows=north-south, cols=east-west), float32
        transform: dict with keys x_min, y_max, pixel_size_m (for GeoTIFF export)
    """
    n_pings, n_samples = ss_img.shape

    if max_ground_range is None:
        max_ground_range = float(np.median(ping_max_range))   # slant fallback (legacy)

    if keep is not None:
        keep = np.asarray(keep, dtype=bool)
        if not keep.any():
            return np.zeros((1, 1), dtype=np.float32), {}
        ss_img       = ss_img[keep]
        ping_lat     = np.asarray(ping_lat)[keep]
        ping_lon     = np.asarray(ping_lon)[keep]
        ping_heading = np.asarray(ping_heading)[keep]

    # Compute all pixel lat/lon positions — every ping and sample (full resolution).
    all_lats, all_lons, all_vals = iter_sidescan_returns(
        ss_img, ping_lat, ping_lon, ping_heading, max_ground_range,
    )

    if all_lats.size == 0:
        return np.zeros((1, 1), dtype=np.float32), {}

    # Build output grid
    lat_min, lat_max = all_lats.min(), all_lats.max()
    lon_min, lon_max = all_lons.min(), all_lons.max()

    m_per_deg_lat = 111_320.0
    m_per_deg_lon = 111_320.0 * np.cos(np.radians((lat_min + lat_max) / 2))

    rows = max(1, int((lat_max - lat_min) * m_per_deg_lat / pixel_size_m) + 1)
    cols = max(1, int((lon_max - lon_min) * m_per_deg_lon / pixel_size_m) + 1)

    raster = np.zeros((rows, cols), dtype=np.float32)
    counts = np.zeros((rows, cols), dtype=np.int32)

    row_idx = ((lat_max - all_lats) * m_per_deg_lat / pixel_size_m).astype(int)
    col_idx = ((all_lons - lon_min) * m_per_deg_lon / pixel_size_m).astype(int)

    valid = (row_idx >= 0) & (row_idx < rows) & (col_idx >= 0) & (col_idx < cols)
    np.add.at(raster, (row_idx[valid], col_idx[valid]), all_vals[valid])
    np.add.at(counts, (row_idx[valid], col_idx[valid]), 1)
    nonzero = counts > 0
    raster[nonzero] /= counts[nonzero]

    transform = {
        "x_min":         lon_min,
        "y_max":         lat_max,
        "pixel_size_m":  pixel_size_m,
        "pixel_size_deg_lat": pixel_size_m / m_per_deg_lat,
        "pixel_size_deg_lon": pixel_size_m / m_per_deg_lon,
    }
    return raster, transform
