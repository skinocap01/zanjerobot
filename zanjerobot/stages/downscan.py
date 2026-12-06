import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

from zanjerobot.config import PipelineConfig
from zanjerobot.core.geometry import (
    path_distance, distance_to_latlon, fit_centerline, project_to_centerline,
    implausible_altitude_mask,
)
from zanjerobot.core.signal import (
    clean_depth, resample_uniform, bandpass_depth,
    depth_fft, sliding_window_psd, bridge_gap_mask, filled_span_mask, mask_runs,
    bed_envelope,
)
from zanjerobot.core.shallowing import (
    detect_shallowing_zones, classify_section, _contiguous_zones,
)
from zanjerobot.core.plotting import COLORS, DPI, SEVERITY_COLORS, save_figure, set_distance_xticks

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------

#: Band parsing lives in ``zanjerobot.core.excluded_bands`` and is imported here rather
#: than duplicated: the sidescan side FLAGS exactly the stretch this stage DROPS, so
#: the two must resolve a spec (including ``"end"``) identically or the flag would
#: mark the wrong ground.
from zanjerobot.core.excluded_bands import as_band_list as _as_band_list  # noqa: E402
from zanjerobot.core.excluded_bands import _resolve_bound  # noqa: E402


def _removed_time_ranges(base_times, kept_idx):
    """UTC intervals for the rows crop/exclude removed, as ``[(start, end), ...]``.

    The sidescan side matches on TIME, not on the metre numbers the operator typed:
    the downscan axis is built over the post-speed-gate subset (3,707 of 50,403 pings dropped mid-track on newsite_reach2_tile3_0707), while every sidescan-side axis spans all pings — 2,489 m against 2,508 m, and a metre on one is not a metre on the other. Timestamps are the one coordinate both channels share exactly.
    """
    if base_times is None:
        logger.warning("  downscan CSV has no datetime column — cannot report excluded "
                       "stretches to the sidescan side; they will not be flagged")
        return []
    n = len(base_times)
    removed = np.ones(n, dtype=bool)
    removed[np.asarray(kept_idx, dtype=int)] = False
    if not removed.any():
        return []
    idx = np.where(removed)[0]
    breaks = np.where(np.diff(idx) > 1)[0]
    ranges = []
    for run in np.split(idx, breaks + 1):
        ranges.append((str(pd.Timestamp(base_times[run[0]])),
                       str(pd.Timestamp(base_times[run[-1]]))))
    return ranges


def _end_trim_start_offset(downscan_csv) -> float:
    """Metres the shared end trim cut from the start of this recording (0 if none).

    Read from ``01_ingest/metadata.json`` beside the CSV; a CSV with no metadata (a test
    fixture, a hand-made file) was not trimmed at ingest and gets 0.
    """
    import json
    meta = Path(downscan_csv).parent / "metadata.json"
    try:
        et = json.loads(meta.read_text()).get("end_trim")
    except (OSError, ValueError):
        return 0.0
    return float(et.get("start_offset_m", 0.0)) if isinstance(et, dict) else 0.0


def run_downscan(
    downscan_csv: str | Path,
    output_dir: str | Path,
    config: PipelineConfig,
    mode: str = "single",
    comparison_csv: str | Path | None = None,
    crop_distance: tuple[float | str, float | str] | None = None,
    exclude_distance: "tuple[float | str, float | str] | list[tuple[float | str, float | str]] | None" = None,
) -> dict:
    """Stage 2: DownScan depth analysis and obstruction detection.

    Returns a dict with keys:
        "depth_cleaned_csv"  : Path
        "depth_bandpass_csv" : Path
        "obstruction_zones"     : list of zone dicts
        "obstruction_geojson"   : Path
        "section_summary"    : dict (single mode) | None (compare mode)
        "distance"           : np.ndarray (uniform grid, meters)
        "depth_clean"        : np.ndarray (cleaned, uniform)
        "depth_bandpass"     : np.ndarray (bandpass residual)
        "bed"                : np.ndarray (reference bed on the residual; NaN = no reading)
        "latitude"           : np.ndarray (interpolated onto uniform grid)
        "longitude"          : np.ndarray
        "sw_centers"         : np.ndarray (sliding-window center distances, m)
        "sw_ratios"          : np.ndarray (obstruction-band energy ratios, co-indexed)
    """
    out = Path(output_dir) / "02_downscan"
    out.mkdir(parents=True, exist_ok=True)
    fig_dir = out / "figures"
    fig_dir.mkdir(exist_ok=True)

    # --- Load and clean ---
    df = pd.read_csv(downscan_csv, low_memory=False)

    # Moving-only gate: moved to ingest on 2026-11-04 as part of the shared preprocessing
    # (zanjerobot.core.end_trim.shared_keep_mask) — data recorded at or below min_speed_mps are
    # removed from BOTH channels there. A CSV that did not come through ingest (a test
    # fixture, a hand-made file) is used as given.

    # Row bookkeeping for the sidescan-side flag: which of THESE rows the operator's
    # crop/exclude removes. Carried as indices (not metres) because the metre axis
    # below is a 3D path length — see zanjerobot.core.excluded_bands.
    _kept_idx = np.arange(len(df))
    _base_times = df["datetime"].values if "datetime" in df.columns else None

    lat = df["latitude"].values
    lon = df["longitude"].values

    # Altitude is no longer summed into the distance axis (see path_distance), but a
    # dropout is still worth surfacing — it means the receiver hiccupped there.
    if "gps_altitude" in df.columns:
        _bad_alt = implausible_altitude_mask(df["gps_altitude"].values)
        if _bad_alt.any():
            logger.warning(
                "  %d/%d ping(s) carry an implausible gps_altitude (receiver dropout). "
                "The distance axis is horizontal-only so this does not affect it; the "
                "horizontal fix on those pings is used as-is.",
                int(_bad_alt.sum()), len(_bad_alt))

    distance = path_distance(
        lat, lon,
        ref_lat=config.reference_point.latitude,
        ref_lon=config.reference_point.longitude,
    )
    # Section-relative (0-based) axis. path_distance anchors to reference_point, which may be tens of
    # km away (a survey at a different site); detection is origin-invariant, and plotting/CSVs should
    # read 0..section_length, not the reference-anchored absolute distance.
    distance = distance - distance[0]
    # Shared end trim (2026-11-04): ingest has already cut the first and last edge_trim_m
    # of the recording from this channel (and the side-scan). Add back the distance it
    # cut from the start, so this axis — and every crop/exclude band written on it —
    # reads exactly as it did before the cut moved to ingest.
    distance = distance + _end_trim_start_offset(downscan_csv)

    # Manual distance crop (metres on the 0-based axis) — e.g. to remove a launch/recovery/portage
    # excursion where the drone was carried on land. Keeps pings in [lo, hi] and KEEPS their original
    # distance values (does not re-zero), so the figures still read lo..hi and line up with the map.
    if crop_distance is not None:
        max_d = float(distance.max())
        lo_c = _resolve_bound(crop_distance[0], max_d)
        hi_c = _resolve_bound(crop_distance[1], max_d)
        keep = (distance >= lo_c) & (distance <= hi_c)
        if int(keep.sum()) >= 2:
            df   = df[keep].reset_index(drop=True)
            lat  = lat[keep]
            lon  = lon[keep]
            distance = distance[keep]
            _kept_idx = _kept_idx[keep]
        else:
            logger.warning("  crop-distance [%.0f, %.0f] kept <2 pings; ignoring", lo_c, hi_c)

    # Manual distance exclusion (metres on the 0-based axis) — drops a MIDDLE band and keeps the rest,
    # for an on-land excursion partway through a survey (e.g. a portage around a road crossing). The
    # axis is recomputed on the kept pings so the two remaining segments stitch together; for a
    # there-and-back excursion (leaves and returns to ~the same point) the seam is small.
    bands = _as_band_list(exclude_distance)
    if bands:
        max_d = float(distance.max())
        drop = np.zeros(len(distance), dtype=bool)
        for band in bands:
            lo_e = _resolve_bound(band[0], max_d)
            hi_e = _resolve_bound(band[1], max_d)
            band_drop = (distance >= lo_e) & (distance <= hi_e)
            if not band_drop.any():
                logger.warning("  exclude-distance [%.0f, %.0f] dropped nothing; skipping band",
                               lo_e, hi_e)
            drop |= band_drop
        if int(drop.sum()) >= 1 and int((~drop).sum()) >= 2:
            keep = ~drop
            df   = df[keep].reset_index(drop=True)
            lat  = lat[keep]
            lon  = lon[keep]
            _kept_idx = _kept_idx[keep]
            d_first = float(distance[keep][0])
            distance = path_distance(
                lat, lon,
                ref_lat=config.reference_point.latitude,
                ref_lon=config.reference_point.longitude,
            )
            distance = distance - distance[0] + d_first
        else:
            logger.warning("  exclude-distance bands kept <2 pings in total; ignoring all")

    # End trim: moved to ingest on 2026-11-04 as one shared step for both channels
    # (zanjerobot.core.end_trim). It is no longer applied here.

    depth_raw     = df["water_depth"].values
    depth_cleaned, despiked = clean_depth(
        depth_raw,
        spike_factor=config.depth_cleaning.spike_factor,
        min_depth=config.depth_cleaning.min_depth,
        deep_window=config.depth_cleaning.deep_window,
        deep_k=config.depth_cleaning.deep_k,
        deep_floor_m=config.depth_cleaning.deep_floor_m,
        return_mask=True,
    )
    _n_repaired = int((depth_cleaned != depth_raw).sum())
    if _n_repaired:
        logger.info("  Despiked %d/%d ping(s) (%.2f%%): absurd values + local deep-side "
                    "outliers", _n_repaired, len(depth_raw),
                    100.0 * _n_repaired / max(len(depth_raw), 1))

    dist_u, depth_u = resample_uniform(
        distance, depth_cleaned, dx=config.depth_cleaning.resample_dx,
    )
    lat_u = np.interp(dist_u, distance, lat)
    lon_u = np.interp(dist_u, distance, lon)

    # Uniform-grid points that exist only by interpolating across a large gap in
    # the real track — an --exclude-distance seam (entry/exit far apart, e.g. a
    # portage across a road) or a GPS dropout. Interpolation bridges these with a
    # fake straight line of points; flag them so the map draws a true gap and the
    # flagged/zone counts ignore the filler.
    GAP_BRIDGE_M = 8.0
    bridge_mask = bridge_gap_mask(distance, dist_u, gap_m=GAP_BRIDGE_M)
    if bridge_mask.any():
        logger.info("  Masked %d interpolated bridge point(s) across %d gap(s) "
                    ">%.0f m (portage/dropout seams)", int(bridge_mask.sum()),
                    int((np.diff(distance) > GAP_BRIDGE_M).sum()), GAP_BRIDGE_M)

    # Uniform-grid points that carry the straight line clean_depth drew across a sonar
    # dropout (lost lock, a false-deep plateau). They are fill, not readings, and are
    # treated exactly like the bridged seams above: no zone may sit on them, and they
    # count toward neither the window tiling nor the measured length. Without this, a
    # dropout that starts on a shallow reading is carried forward as a plateau and
    # flagged as sediment.
    no_reading_mask = filled_span_mask(distance, despiked, dist_u)
    if no_reading_mask.any():
        logger.info("  %.1f m of track has no depth reading (%d despiked dropout(s)); "
                    "excluded from detection", float(no_reading_mask.sum()) *
                    config.depth_cleaning.resample_dx, len(mask_runs(no_reading_mask)))
    invalid_mask = bridge_mask | no_reading_mask

    depth_bp = bandpass_depth(
        dist_u, depth_u,
        cutoff_short=config.bandpass_filter.cutoff_short,
        cutoff_long=config.bandpass_filter.cutoff_long,
        order=config.bandpass_filter.order,
    )

    # Reference bed: the deepest reading in a sliding window, not the residual's zero
    # line (the 50 m floor, which a deposit lifts; see signal.bed_envelope). Fill and
    # bridged filler are blanked first, so a zone can only be built from readings (a NaN
    # never clears the threshold) and only readings set the bed. The bandpass itself
    # still runs over the straight-line fill: it needs a continuous series, and measured
    # 2026-09-23 the line is the most neutral fill tried (see TODO.md).
    depth_bp_detect = np.where(invalid_mask, np.nan, depth_bp)
    bed = bed_envelope(depth_bp_detect, config.depth_cleaning.resample_dx,
                       config.shallowing_detector.bed_window_m,
                       percentile=config.shallowing_detector.bed_percentile)
    depth_above_bed = depth_bp_detect - bed          # <= 0; negative = shallower than bed

    # --- Export cleaned data ---
    pd.DataFrame({
        "distance_m": dist_u,
        "depth_m":    depth_u,
        "latitude":   lat_u,
        "longitude":  lon_u,
        "no_reading": no_reading_mask.astype(int),
    }).to_csv(out / "depth_cleaned.csv", index=False)

    pd.DataFrame({
        "distance_m":      dist_u,
        "depth_residual_m": depth_bp,
        "bed_m":            bed,
        "depth_above_bed_m": depth_above_bed,
    }).to_csv(out / "depth_bandpass.csv", index=False)

    # --- Figures: depth profiles ---
    _plot_depth_raw(dist_u, depth_u, str(fig_dir / "depth_raw.png"), config)
    _plot_depth_bandpass(dist_u, depth_bp, str(fig_dir / "depth_bandpass.png"), config,
                         bed=bed, bed_window_m=config.shallowing_detector.bed_window_m,
                         bed_percentile=config.shallowing_detector.bed_percentile)

    # --- FFT ---
    wavelengths, power = depth_fft(dist_u, depth_bp)
    _plot_fft_psd(wavelengths, power, str(fig_dir / "fft_psd.png"), config)

    sw_centers, sw_ratios = sliding_window_psd(
        dist_u, depth_bp,
        window_m=config.obstruction_detection.sw_window_m,
        step_m=config.obstruction_detection.sw_step_m,
        obstruction_band=(
            config.obstruction_detection.obstruction_band_min,
            config.obstruction_detection.obstruction_band_max,
        ),
    )
    _plot_fft_sliding(
        dist_u, depth_bp, sw_centers, sw_ratios,
        str(fig_dir / "fft_sliding_window.png"), config,
    )

    # --- Obstruction detection ---
    # Shallowing is measured from the reference bed, not from the residual's zero.
    if mode == "single":
        zones = _detect_single_run(
            dist_u, depth_u, depth_above_bed, lat_u, lon_u, config,
        )
    else:
        if comparison_csv is None:
            raise ValueError("comparison_csv must be provided when mode='compare'")
        zones = _detect_comparison(
            dist_u, depth_u, depth_bp, comparison_csv, lat_u, lon_u, config,
        )

    # Drop any zone that sits on a bridged seam or a despiked dropout (interpolated
    # filler, not real bed). Kept as a backstop; the blanked residual above already
    # keeps zones off both, and compare mode does not use it.
    if invalid_mask.any():
        def _on_bridge(z):
            m = (dist_u >= z["start_distance_m"]) & (dist_u <= z["end_distance_m"])
            return bool(m.any()) and invalid_mask[m].mean() > 0.5
        zones = [z for z in zones if not _on_bridge(z)]

    for z in zones:
        z["severity"] = _classify_severity(z["mean_offset_m"], config.severity)

    section_summary = None
    if mode == "single":
        section_summary = classify_section(
            zones, dist_u,
            window_m=config.shallowing_detector.window_m,
            edge_trim_m=0.0,                 # the ends are already cut from the readings
            valid_mask=~invalid_mask,
        )

    geojson_path = out / "obstruction_zones.geojson"
    _export_zones_geojson(zones, geojson_path, dist_u, lat_u, lon_u)

    _plot_zones_on_profile(
        dist_u, depth_u, zones,
        str(fig_dir / "obstruction_zones_profile.png"), config,
        no_reading=no_reading_mask,
    )

    logger.info("  Detected %d obstruction zone(s)", len(zones))
    excluded_time_ranges = _removed_time_ranges(_base_times, _kept_idx)

    return {
        "excluded_time_ranges": excluded_time_ranges,
        "depth_cleaned_csv":  out / "depth_cleaned.csv",
        "depth_bandpass_csv": out / "depth_bandpass.csv",
        "obstruction_zones":     zones,
        "obstruction_geojson":   geojson_path,
        "section_summary":    section_summary,
        "distance":           dist_u,
        "depth_clean":        depth_u,
        "depth_bandpass":     depth_bp,
        "bed":                bed,
        "latitude":           lat_u,
        "longitude":          lon_u,
        "bridge_mask":        bridge_mask,
        "no_reading_mask":    no_reading_mask,
        "sw_centers":         sw_centers,
        "sw_ratios":          sw_ratios,
    }


# ---------------------------------------------------------------------------
# Detection helpers
# ---------------------------------------------------------------------------

def _detect_single_run(
    distance, depth, depth_bp, lat, lon, config,
) -> list[dict]:
    """Detect coherent localized shallowing zones (spec §5h–§5k).

    ``depth_bp`` is the residual measured from the reference bed (<= 0; see
    signal.bed_envelope). This function adds the lat/lon endpoint enrichment the rest
    of the pipeline expects.
    """
    zones_base = detect_shallowing_zones(
        distance, depth_bp,
        threshold_m=config.shallowing_detector.threshold_m,
        min_length_m=config.shallowing_detector.min_coherence_length_m,
        edge_trim_m=0.0,                     # run_downscan already cut the ends
    )

    result = []
    for z in zones_base:
        start_d, end_d = z["start_distance_m"], z["end_distance_m"]

        start_lat, start_lon = distance_to_latlon(start_d, distance, lat, lon)
        end_lat,   end_lon   = distance_to_latlon(end_d,   distance, lat, lon)

        result.append({
            **z,
            "start_lat":      start_lat,
            "start_lon":      start_lon,
            "end_lat":        end_lat,
            "end_lon":        end_lon,
            "detection_mode": "single-run",
        })
    return result


def _detect_comparison(
    dist_a, depth_a, depth_bp_a,
    comparison_csv, lat_a, lon_a, config,
) -> list[dict]:
    """Localized comparison cross-check (B11).

    Co-locates the two runs on a shared ECEF centerline (not each run's origin-anchored
    ``distance``), differences their BANDPASS RESIDUALS (one preprocessing chain — the bandpass
    removes the water-level DC, so a uniform level offset between passes cannot masquerade as
    shallowing), and refuses (returns ``[]``) when the along-canal overlap is too small. By
    construction this cannot detect uniform shallowing — it is a localized-only cross-check.
    """
    df_b  = pd.read_csv(comparison_csv, low_memory=False)
    lat_b_raw = df_b["latitude"].values
    lon_b_raw = df_b["longitude"].values
    dist_b_raw = path_distance(
        lat_b_raw, lon_b_raw,
        ref_lat=config.reference_point.latitude,
        ref_lon=config.reference_point.longitude,
    )
    depth_b_raw = clean_depth(
        df_b["water_depth"].values,
        spike_factor=config.depth_cleaning.spike_factor,
        min_depth=config.depth_cleaning.min_depth,
    )
    dist_b, depth_b = resample_uniform(dist_b_raw, depth_b_raw,
                                       dx=config.depth_cleaning.resample_dx)
    lat_b = np.interp(dist_b, dist_b_raw, lat_b_raw)
    lon_b = np.interp(dist_b, dist_b_raw, lon_b_raw)
    depth_bp_b = bandpass_depth(
        dist_b, depth_b,
        cutoff_short=config.bandpass_filter.cutoff_short,
        cutoff_long=config.bandpass_filter.cutoff_long,
        order=config.bandpass_filter.order,
    )

    # Co-locate on a shared centerline fit from BOTH runs' ECEF points (M2 — never raw degrees).
    centerline = fit_centerline(
        np.concatenate([lat_a, lat_b]), np.concatenate([lon_a, lon_b]),
    )
    along_a = project_to_centerline(lat_a, lon_a, centerline)
    along_b = project_to_centerline(lat_b, lon_b, centerline)

    lo = max(float(np.min(along_a)), float(np.min(along_b)))
    hi = min(float(np.max(along_a)), float(np.max(along_b)))
    span_a = float(np.max(along_a) - np.min(along_a))
    span_b = float(np.max(along_b) - np.min(along_b))
    overlap_span = max(0.0, hi - lo)
    overlap_fraction = overlap_span / min(span_a, span_b) if min(span_a, span_b) > 0 else 0.0
    if overlap_fraction < 0.2:
        logger.warning(
            "Comparison refused: along-canal overlap fraction %.2f < 0.2 (runs barely co-located)",
            overlap_fraction,
        )
        return []
    logger.info("Comparison along-canal overlap fraction: %.2f", overlap_fraction)

    grid = np.arange(lo, hi, config.depth_cleaning.resample_dx)
    oa, ob = np.argsort(along_a), np.argsort(along_b)
    bp_a_i = np.interp(grid, along_a[oa], np.asarray(depth_bp_a)[oa])
    bp_b_i = np.interp(grid, along_b[ob], depth_bp_b[ob])

    # Positive diff = A shallower than B (depth_bp < 0 == shallower) = potential obstruction in A
    diff    = bp_b_i - bp_a_i
    flagged = np.abs(diff) > config.obstruction_detection.depth_threshold
    zones   = _contiguous_zones(flagged, grid, config.obstruction_detection.min_zone_length)

    # map the along-canal coordinate back to lat/lon via run A's sorted track
    along_a_sorted = along_a[oa]
    lat_a_sorted   = np.asarray(lat_a)[oa]
    lon_a_sorted   = np.asarray(lon_a)[oa]

    result = []
    for start_d, end_d in zones:
        mask        = (grid >= start_d) & (grid <= end_d)
        mean_diff   = float(np.mean(diff[mask]))
        mean_offset = float(np.mean(np.abs(diff[mask])))
        max_offset  = float(np.max(np.abs(diff[mask])))
        direction   = "shallowing" if mean_diff > 0 else "deepening"

        start_lat, start_lon = distance_to_latlon(start_d, along_a_sorted, lat_a_sorted, lon_a_sorted)
        end_lat,   end_lon   = distance_to_latlon(end_d,   along_a_sorted, lat_a_sorted, lon_a_sorted)

        result.append({
            "start_distance_m": float(start_d),
            "end_distance_m":   float(end_d),
            "length_m":         float(end_d - start_d),
            "mean_offset_m":    mean_offset,
            "max_offset_m":     max_offset,
            "direction":        direction,
            "start_lat":        start_lat,
            "start_lon":        start_lon,
            "end_lat":          end_lat,
            "end_lon":          end_lon,
            "detection_mode":   "comparison",
        })
    return result


def _classify_severity(mean_offset_m: float, thresholds) -> str:
    if mean_offset_m >= thresholds.significant:
        return "significant"
    elif mean_offset_m >= thresholds.moderate:
        return "moderate"
    elif mean_offset_m >= thresholds.minor:
        return "minor"
    return "negligible"


# ---------------------------------------------------------------------------
# GeoJSON export
# ---------------------------------------------------------------------------

def _export_zones_geojson(
    zones: list[dict],
    path: Path,
    dist_array: np.ndarray = None,
    lat_array:  np.ndarray = None,
    lon_array:  np.ndarray = None,
) -> None:
    """Export obstruction zones as a GeoJSON FeatureCollection."""
    features = []
    for i, z in enumerate(zones):
        if dist_array is not None and lat_array is not None and lon_array is not None:
            zone_mask = (dist_array >= z["start_distance_m"]) & \
                        (dist_array <= z["end_distance_m"])
            zone_lons = lon_array[zone_mask]
            zone_lats = lat_array[zone_mask]
            step  = max(1, len(zone_lons) // 50)
            coords = list(zip(zone_lons[::step].tolist(), zone_lats[::step].tolist()))
            if coords:
                coords[0]  = [z["start_lon"], z["start_lat"]]
                coords[-1] = [z["end_lon"],   z["end_lat"]]
            else:
                coords = [[z["start_lon"], z["start_lat"]], [z["end_lon"], z["end_lat"]]]
        else:
            coords = [[z["start_lon"], z["start_lat"]], [z["end_lon"], z["end_lat"]]]

        props = {
            "zone_id":           i,
            "start_distance_m":  z["start_distance_m"],
            "end_distance_m":    z["end_distance_m"],
            "length_m":          z["length_m"],
            "mean_offset_cm":    round(z["mean_offset_m"] * 100, 1),
            "max_offset_cm":     round(z["max_offset_m"]  * 100, 1),
            "direction":         z.get("direction",   "shallowing"),
            "severity":          z.get("severity",    "unknown"),
            "detection_mode":    z.get("detection_mode", "unknown"),
        }

        features.append({
            "type": "Feature",
            "geometry": {"type": "LineString", "coordinates": coords},
            "properties": props,
        })

    geojson = {"type": "FeatureCollection", "features": features}
    with open(path, "w") as f:
        json.dump(geojson, f, indent=2)


# ---------------------------------------------------------------------------
# Plotting helpers
# ---------------------------------------------------------------------------

def _plot_depth_raw(dist, depth, path, config):
    fig, ax = plt.subplots(figsize=(12, 3))
    ax.plot(dist, depth, color=COLORS["primary"], lw=0.8)
    ax.invert_yaxis()
    set_distance_xticks(ax, dist)
    ax.set_ylabel("Sonar-measured depth (m)")
    ax.set_title("Cleaned depth profile")
    fig.tight_layout()
    save_figure(fig, path, config.dpi)


def _plot_depth_bandpass(dist, depth_bp, path, config, bed=None, bed_window_m=0.0,
                         bed_percentile=100.0):
    fig, ax = plt.subplots(figsize=(12, 3))
    ax.plot(dist, depth_bp, color=COLORS["primary"], lw=0.8)
    # The reference bed shallowing is measured from (positive residual = deeper, so the
    # bed rides along the top of the trace here).
    if bed is not None and bed_window_m > 0:
        how = ("deepest reading" if bed_percentile >= 100
               else f"{bed_percentile:g}th percentile")
        ax.plot(dist, bed, color=COLORS["secondary"], lw=0.9,
                label=f"Reference bed ({how}, {bed_window_m:g} m window)")
        ax.legend(loc="lower right", fontsize=8, framealpha=0.9)
    set_distance_xticks(ax, dist)
    ax.set_ylabel("Depth residual (m)")
    ax.set_title("Bandpass-filtered depth profile (0.3–50 m wavelengths)")
    fig.tight_layout()
    save_figure(fig, path, config.dpi)


def _plot_fft_psd(wavelengths, power, path, config):
    fig, ax = plt.subplots(figsize=(8, 4))
    # wavelengths are sorted descending; plot as ascending frequency
    ax.loglog(wavelengths, power, color=COLORS["primary"], lw=0.8)
    ax.set_xlabel("Wavelength (m)")
    ax.set_ylabel("Power (m² · m)")
    ax.set_title("Depth profile PSD")
    ax.invert_xaxis()
    fig.tight_layout()
    save_figure(fig, path, config.dpi)


def _plot_fft_sliding(dist, depth_bp, centers, ratios, path, config):
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 5), sharex=True)

    ax1.plot(dist, depth_bp, color=COLORS["primary"], lw=0.8)
    ax1.set_ylabel("Depth residual (m)")
    ax1.set_title("Bandpass depth + sliding-window spectral energy")

    if len(centers) > 0:
        ax2.bar(centers, ratios, width=5.0, color=COLORS["secondary"], alpha=0.8)
    ax2.set_ylabel("Obstruction-band energy ratio")
    set_distance_xticks(ax2, dist)

    fig.tight_layout()
    save_figure(fig, path, config.dpi)


def _plot_zones_on_profile(dist, depth, zones, path, config, no_reading=None):
    fig, ax = plt.subplots(figsize=(12, 3))
    ax.plot(dist, depth, color=COLORS["primary"], lw=0.8, zorder=2)
    ax.invert_yaxis()

    # Spans with no reading (despiked dropouts): the line there is fill, so grey it out.
    nr_runs = mask_runs(no_reading) if no_reading is not None else []
    for a, b in nr_runs:
        ax.axvspan(dist[a], dist[b], facecolor="none", edgecolor="0.55", hatch="////",
                   lw=0, zorder=1)

    for z in zones:
        c = SEVERITY_COLORS.get(z.get("severity", ""), "gray")
        ax.axvspan(z["start_distance_m"], z["end_distance_m"],
                   alpha=0.3, color=c, zorder=1)

    set_distance_xticks(ax, dist)
    ax.set_ylabel("Depth (m)")
    if nr_runs:
        ax.legend(handles=[Patch(facecolor="none", edgecolor="0.55", hatch="////",
                                 label="No reading (dropout)")],
                  loc="upper right", fontsize=8, framealpha=0.9)
    ax.set_title(f"Obstruction zones ({len(zones)} detected)")
    fig.tight_layout()
    save_figure(fig, path, config.dpi)
