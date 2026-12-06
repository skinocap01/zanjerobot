import json
import logging
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import savgol_filter
from scipy.ndimage import uniform_filter1d
from skimage.feature import canny

from zanjerobot.analysis.gps_compare import apply_here4_positions
from zanjerobot.config import PipelineConfig
from zanjerobot.core.plotting import COLORS, DPI, SONAR_CMAP, save_figure
from zanjerobot.core.georef import (pixel_to_latlon, georectify_sidescan,
                                heading_series_to_degrees, ping_keep_mask)
from zanjerobot.core.mesh_fill import smooth_track
from zanjerobot.core.canal_frame import build_canal_figure
from zanjerobot.core.canal_trim import compute_canal_cutoff, apply_canal_cutoff
from zanjerobot.core.excluded_bands import ExcludedBands, save_excluded_bands
from zanjerobot.core.object_features import save_ping_geometry

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Pure helper: time-sort the image WITH the per-ping df
# ---------------------------------------------------------------------------

def sort_pings_by_time(ss_img, df_ss):
    """Sort the per-ping df by datetime and apply the SAME permutation to the image.

    ``ss_img`` rows arrive in file order; sorting only the df (the old behavior)
    would silently misalign every image row whenever timestamps are non-monotonic.
    Stable sort, so monotonic input is a no-op. Returns ``(ss_img_sorted, df_sorted)``
    with the df index reset.
    """
    ss_img = np.asarray(ss_img)
    order = np.argsort(df_ss["datetime"].values, kind="stable")
    df_sorted = df_ss.iloc[order].reset_index(drop=True)
    return ss_img[order], df_sorted


# ---------------------------------------------------------------------------
# Pure helper: Here4 repointing
# ---------------------------------------------------------------------------

def repoint_sidescan(ss_img, df_ss, bin_df, time_offset=0.0):
    """Subset a sidescan image + per-ping df onto the Here4 track, aligned.

    Drops the pings the .BIN log does not cover (no Lowrance fallback) from BOTH
    ``ss_img`` and ``df_ss`` using one shared coverage mask, and repoints the kept
    pings' positions onto the Here4 track. Returns ``(ss_img2, df_ss2, info)``.

    Raises ValueError if ``ss_img`` and ``df_ss`` disagree in length (guards against
    image/df ordering drift), or if no ping falls within Here4 coverage (a --bin run
    must not silently fall back to Lowrance).
    """
    ss_img = np.asarray(ss_img)
    if len(ss_img) != len(df_ss):
        raise ValueError(
            f"ss_img rows ({len(ss_img)}) and df_ss rows ({len(df_ss)}) length mismatch")
    df_ss2, info, mask = apply_here4_positions(df_ss, bin_df, time_offset=time_offset,
                                               return_mask=True)
    if info["n_here4"] == 0:
        raise ValueError(
            "no sidescan ping falls within Here4 (.BIN) coverage; refusing to fall "
            "back to Lowrance in a --bin run")
    ss_img2 = ss_img[mask]
    return ss_img2, df_ss2, info


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------

def run_sidescan(
    sonar_obj,
    obstruction_geojson: str | Path,
    output_dir: str | Path,
    config: PipelineConfig,
    centerline=None,
    bin_df=None,
    half_width_m=None,
    exclude_time_ranges=None,
    exclude_spec=None,
    exclude_bands_m=None,
    shared_preprocessing=None,
    egn_profile=None,
    egn_group=None,
) -> dict:
    """Stage 3: SideScan processing and edge detection.

    ``shared_preprocessing`` is ingest's ``metadata["shared_preprocessing"]`` (see
    :mod:`zanjerobot.core.end_trim`): pings outside the end-trim window or recorded at or below
    its ``min_speed_mps`` are dropped before any processing, exactly as ingest dropped them
    from ``01_ingest/sidescan.csv``, so the image stays row-aligned with that CSV. ``None``
    keeps every ping.

    ``egn_profile`` (2026-11-05) is the range normalizer's Eq-3 mean pooled over every
    recording of the survey this recording belongs to (``batch`` computes it with
    :func:`pooled_egn_profile`; ``egn_group`` names the survey, for the record). ``None``
    normalizes by this recording alone. Either way ``03_sidescan/egn_stats.npz`` keeps
    this recording's own Eq-3 sum and ping count, and ``egn_normalization.json`` says
    which normalizer was used.

    When ``bin_df`` is given (the parsed Here4 .BIN track from ingest), the sidescan
    image and per-ping dataframe are repointed onto the Here4 frame and pings the log
    does not cover are dropped (no Lowrance fallback), so ``sidescan_corrected.npy`` and
    ``cutoff_range.npy`` stay row-aligned with ``01_ingest/sidescan.csv``. Without it,
    the Lowrance positions are used unchanged. Also writes ``03_sidescan/gps_provenance.json``.

    ``exclude_time_ranges`` is ``run_downscan``'s report of the stretch it dropped for
    sediment detection (UTC intervals — NOT the operator's metre numbers, which live on
    a 3D path axis that does not transfer here; see ``zanjerobot.core.excluded_bands``).
    It drops NOTHING: the matching pings are flagged, recorded to
    ``03_sidescan/excluded_bands.json``, and returned as ``excluded_bands`` for the map
    layer and the label stamp. Cutting the imagery instead would delete labelable bed,
    move the ``s`` origin the along-track CV blocks are defined on, and make "no data"
    indistinguishable from "no object". ``exclude_spec``/``exclude_bands_m`` are carried
    into the record for a human reading it.

    Returns a dict with keys:
        "sidescan_corrected": 2D float32 ndarray (n_pings, n_gr_bins)
        "mosaic_tif":         Path to GeoTIFF (or None)
        "edges_geojson":      Path to GeoJSON (or None)
        "ping_lat":           np.ndarray
        "ping_lon":           np.ndarray
    """
    out = Path(output_dir) / "03_sidescan"
    out.mkdir(parents=True, exist_ok=True)
    fig_dir = out / "figures"
    fig_dir.mkdir(exist_ok=True)

    # --- 3a. Image reconstruction ---
    ss_img = sonar_obj.image("sidescan")          # (n_pings, n_samples) uint8
    df_ss  = sonar_obj.df.query("survey == 'sidescan'").copy()
    # Sort image and df TOGETHER (image rows are in file order; sorting only the
    # df would misalign every row if timestamps are ever non-monotonic).
    ss_img, df_ss = sort_pings_by_time(ss_img, df_ss)

    # Repoint onto the Here4 (.BIN) track when supplied, so the sidescan image,
    # per-ping df, and downstream cutoff_range.npy all share the Here4 frame and
    # drop the same uncovered pings (aligns with 01_ingest/sidescan.csv). Without
    # a bin_df this is a no-op (Lowrance-only mode).
    if bin_df is not None:
        ss_img, df_ss, gps_info = repoint_sidescan(ss_img, df_ss, bin_df)
        gps_provenance = {"source": "here4_bin", **gps_info}
    else:
        gps_provenance = {"source": "sl3_lowrance"}

    # Shared preprocessing (2026-11-04): the same rows ingest cut from both channels.
    if shared_preprocessing is not None:
        from zanjerobot.core.end_trim import shared_keep_mask
        keep = shared_keep_mask(df_ss, shared_preprocessing)
        ss_img = ss_img[keep]
        df_ss = df_ss.loc[keep].reset_index(drop=True)
        logger.info("  Shared preprocessing: kept %d/%d sidescan pings",
                    int(keep.sum()), len(keep))

    ping_lat         = df_ss["latitude"].values
    ping_lon         = df_ss["longitude"].values
    ping_heading_raw = heading_series_to_degrees(df_ss["gps_heading"].values)  # sonarlight = radians
    ping_depth       = df_ss["water_depth"].values
    ping_max_range   = df_ss["max_range"].values
    ping_speed       = (df_ss["gps_speed"].values if "gps_speed" in df_ss.columns
                        else np.full(len(df_ss), 1.0))   # fallback: treat all as moving
    # Seconds (float) for the turn-rate gate; None disables it rather than
    # silently substituting ping index, which would mis-scale deg/s.
    ping_time = (df_ss["datetime"].astype("int64").to_numpy() / 1e9
                 if "datetime" in df_ss.columns else None)

    bottom_idx = df_ss["bottom_index"].values if "bottom_index" in df_ss.columns else None

    # --- Heading smoothing ---
    # Decompose into sin/cos to handle 0/360 wrap correctly
    sg_window = config.sidescan.heading_smooth_window
    if sg_window % 2 == 0:
        sg_window += 1
        logger.warning("heading_smooth_window must be odd; using %d", sg_window)
    heading_rad = np.radians(ping_heading_raw)
    sin_smooth  = savgol_filter(np.sin(heading_rad), sg_window,
                                config.sidescan.heading_smooth_order)
    cos_smooth  = savgol_filter(np.cos(heading_rad), sg_window,
                                config.sidescan.heading_smooth_order)
    ping_heading = np.degrees(np.arctan2(sin_smooth, cos_smooth)) % 360

    # --- 3b. Bottom validation diagnostic ---
    _validate_bottom_detection(ss_img, bottom_idx, ping_depth, ping_max_range, fig_dir)

    # --- 3b. Geometric correction ---
    ss_corrected, max_ground_range = _geometric_correct(
        ss_img, ping_depth, ping_max_range, config
    )

    # --- 3c. EGN ---
    # Own Eq-3 numerator/denominator, saved so a survey-level normalizer can be pooled.
    np.savez(out / "egn_stats.npz", col_sum=ss_corrected.astype(float).sum(axis=0),
             n_pings=int(ss_corrected.shape[0]))
    ss_egn = _apply_egn(ss_corrected, config.sidescan.egn_smoothing_window,
                        avg_profile=egn_profile)
    with open(out / "egn_normalization.json", "w") as f:
        json.dump({"scope": "survey" if egn_profile is not None else "recording",
                   "group": egn_group,
                   "smoothing_window": int(config.sidescan.egn_smoothing_window)}, f, indent=2)

    np.save(out / "sidescan_corrected.npy", ss_egn)

    save_ping_geometry(out, lat=ping_lat, lon=ping_lon, heading=ping_heading,
                       depth=ping_depth, max_range=ping_max_range,
                       max_ground_range=max_ground_range)

    # Resolved against the FINAL (post-repointing) ping track, so the record describes
    # the pings that actually exist in sidescan_corrected.npy. Written even when the
    # spec is empty: "nothing was excluded" is a fact a later consumer should be able
    # to read, not infer from a missing file.
    excluded_bands = ExcludedBands.from_times(
        ping_time if ping_time is not None else np.zeros(len(ping_lat)),
        exclude_time_ranges if ping_time is not None else [],
        ping_lat, ping_lon, spec=exclude_spec, bands_m=exclude_bands_m)
    if exclude_time_ranges and ping_time is None:
        logger.warning("  Sidescan pings carry no datetime — excluded stretches cannot "
                       "be matched onto them and will NOT be flagged")
    save_excluded_bands(output_dir, excluded_bands)
    if excluded_bands:
        logger.info("  Excluded stretches (flagged, NOT cut): %s", excluded_bands.summary())

    with open(out / "gps_provenance.json", "w") as f:
        json.dump(gps_provenance, f, indent=2)

    _plot_waterfall(ss_img,  str(fig_dir / "sidescan_waterfall.png"),  "Raw SideScan",            config)
    _plot_waterfall(ss_egn, str(fig_dir / "sidescan_corrected.png"), "Corrected SideScan (EGN)", config)

    # --- 3d. Edge detection ---
    edges_geojson = _run_edge_detection(
        ss_egn, ping_lat, ping_lon, ping_heading,
        ping_depth, max_ground_range,
        obstruction_geojson, out, fig_dir, config,
    )

    # --- 3e. Georectification (GeoTIFF + folium map-overlay) ---
    # Build the canal frame once — used for both the per-ping data trim and the
    # mesh-fill display trim (the latter is where the walls actually get clipped
    # on the map, since mesh-fill re-georeferences and interpolates between pings).
    canal_frame_obj, canal_half_width_m, canal_trim_poly = _canal_frame(
        config, ping_lat, ping_lon, centerline=centerline, half_width_m=half_width_m,
        run_dir=Path(output_dir))
    # Overlay from EGN backscatter by default; raw geometric-corrected if opted out.
    overlay_src = ss_egn if config.sidescan.canal_overlay_egn else ss_corrected
    # Contrast window from the UNTRIMMED backscatter, captured before the trim
    # zeroes anything. Deriving it afterwards makes it depend on W: the dark
    # out-of-canal returns are what hold the 5th percentile down, so removing them
    # lifts vmin into the bed's own range and clips object shadows to solid black
    # (8.37% of object-region pixels on newsite_reach2_tile1_0707, vs 0.00% untrimmed).
    # Same 5/95 rule the preview figure uses, so mosaic and figure now agree.
    _pos = overlay_src[overlay_src > 0]
    overlay_stretch = ((float(np.percentile(_pos, 5)), float(np.percentile(_pos, 95)))
                       if _pos.size else None)
    overlay_src, cutoff_range = _trim_to_canal(
        overlay_src, ping_lat, ping_lon, ping_heading, ping_speed,
        max_ground_range, out, config, centerline=centerline,
        half_width_m=half_width_m,
    )
    persist_aligned_cutoff(out, cutoff_range, ss_egn.shape[0])
    # Persist the exact centerline + W the trim used, so the map's ±W band is
    # drawn from these (matches the trim by construction) rather than re-guessed
    # from config — which drifts when a notebook CONTROL overrides W, or the
    # picker's centerline differs from the configured geojson.
    # Written AFTER persist_aligned_cutoff: this meta DESCRIBES cutoff_range.npy, so
    # writing it first let an interrupted run leave a canal_trim.json advertising a W
    # that the array on disk never reflected (map band vs data drift, undetected).
    if canal_trim_poly is not None:
        from zanjerobot.core.canal_trim import save_canal_trim_meta
        save_canal_trim_meta(out, canal_trim_poly[0], canal_trim_poly[1],
                             canal_half_width_m)
    georef_out = _georectify_and_save(
        overlay_src, ping_lat, ping_lon, ping_heading, ping_speed, ping_max_range,
        out, fig_dir, config, frame=canal_frame_obj, half_width_m=canal_half_width_m,
        max_ground_range=max_ground_range, ping_time=ping_time,
        stretch=overlay_stretch,
    )
    mosaic_path = georef_out["tif"] if georef_out else None
    sidescan_overlay = None
    if georef_out and georef_out.get("tiles"):
        t = georef_out["tiles"]
        sidescan_overlay = {
            "tiles_dir": t["dir"],
            "min_zoom":  t["min_zoom"],
            "max_zoom":  t["max_zoom"],
            "bounds":    georef_out["bounds"],
        }

    centerline_latlon = None
    if config.sidescan.canal_frame_enabled:
        centerline_latlon = _plot_canal_frame(
            ss_egn, ping_lat, ping_lon, ping_heading, ping_speed,
            max_ground_range, fig_dir, config, centerline=centerline,
        )

    return {
        "sidescan_corrected": ss_egn,
        "mosaic_tif":         mosaic_path,
        "edges_geojson":      edges_geojson,
        "ping_lat":           ping_lat,
        "ping_lon":           ping_lon,
        "centerline_latlon":  centerline_latlon,
        "ping_heading":       ping_heading,
        "ping_speed":         ping_speed,
        "max_ground_range":   max_ground_range,
        "sidescan_overlay":   sidescan_overlay,
        "cutoff_range_m":     cutoff_range,
        "trim_centerline_latlon": canal_trim_poly,
        "trim_half_width_m":  canal_half_width_m,
        "excluded_bands":     excluded_bands,
    }


# ---------------------------------------------------------------------------
# Geometric correction
# ---------------------------------------------------------------------------

def _geometric_correct(
    ss_img: np.ndarray,
    depths: np.ndarray,
    max_ranges: np.ndarray,
    config: PipelineConfig,
) -> tuple[np.ndarray, float]:
    """Apply slant-range → ground-range correction and nadir blanking.

    Returns (corrected_image, max_ground_range_m).

    Bug fix (4.5): the output grid runs 0…max_ground_range where max_ground_range
    is derived from the GROUND range (sqrt(slant² − depth²)), not the raw slant
    range. The previous code used median(max_ranges) as both the slant limit and
    the ground-range axis label, which over-stated the cross-track scale.

    NOTE: The center column of sonarlight's sidescan image is the nadir
    (verified empirically). Pixels 0..center-1 are port side, center..end are
    starboard. The left side is stored in reverse order (pixel 0 = far port,
    pixel center-1 = near nadir port).
    """
    n_pings, n_samples = ss_img.shape
    half = n_samples // 2

    median_depth  = float(np.median(depths))
    median_slant  = float(np.median(max_ranges))
    max_ground_range = float(np.sqrt(max(median_slant ** 2 - median_depth ** 2, 0)))
    n_gr_bins        = n_samples
    gr_grid          = np.linspace(0, max_ground_range, n_gr_bins // 2)

    corrected = np.zeros((n_pings, n_gr_bins), dtype=np.float32)

    for i in range(n_pings):
        if i % 5000 == 0:
            logger.info("  Geometric correction: ping %d/%d", i, n_pings)
        d  = float(depths[i])
        mr = float(max_ranges[i])
        slant_range = np.linspace(0, mr, half)
        gr = np.sqrt(np.maximum(slant_range ** 2 - d ** 2, 0))

        # Port side: pixels 0..half-1, stored far→near; flip so index 0 = nadir
        left        = ss_img[i, :half][::-1].astype(float)
        left_interp = np.interp(gr_grid, gr, left, left=0, right=0)

        # Starboard: pixels half..end, stored near→far
        right        = ss_img[i, half:].astype(float)
        right_interp = np.interp(gr_grid, gr, right, left=0, right=0)

        # Assemble: port is left of nadir (reversed), starboard is right
        corrected[i, :n_gr_bins // 2] = left_interp[::-1]
        corrected[i, n_gr_bins // 2:] = right_interp

    # Nadir blanking
    blank_pixels = int(config.sidescan.nadir_blank_m / max_ground_range * (n_gr_bins // 2))
    center = n_gr_bins // 2
    corrected[:, center - blank_pixels: center + blank_pixels] = 0

    return corrected, max_ground_range


# ---------------------------------------------------------------------------
# EGN
# ---------------------------------------------------------------------------

def _apply_egn(ss_img: np.ndarray, smoothing_window: int = 51,
               avg_profile: np.ndarray | None = None) -> np.ndarray:
    """Flatten the beam pattern: divide each ground-range bin by this run's smoothed
    mean over all pings in that bin. Runs AFTER ``_geometric_correct``.

    This is the published method, not a local invention. It is the normalisation used
    by PING-Mapper, the open-source (MIT) reference implementation for this class of
    sonar:

        Bodine, C. S., Buscombe, D., Best, R. J., Redner, J. A., & Kaeser, A. J.
        (2022). PING-Mapper: Open-source software for automated benthic imaging and
        mapping using recreation-grade sonar. *Earth and Space Science*, 9,
        e2022EA002469. doi:10.1029/2022EA002469

        Bodine, C. S., Buscombe, D., & Hocking, T. D. (2024). Automated river substrate
        mapping from sonar imagery with machine learning. *Journal of Geophysical
        Research: Machine Learning and Computation*, 1, e2024JH000135.
        doi:10.1029/2024JH000135

    The 2024 paper is the one to cite for the operation. Its §2.4 states that the
    vendor documentation "lacked a formal definition of the normalization procedure;
    therefore, it is described in detail here", and gives, for a sonogram ``S[m, n]``
    with m across-track and n along-track:

        Eq 3:  A[m] = (1/N) * sum_n S[m, n]
        Eq 4:  S_hat[m, n] = S[m, n] / A[m]

    applied after their slant-range correction (Eq 2), i.e. the same order used here.

    MEASURED 2026-09-15, running PING-Mapper v5.5.5 against our own .sl3: with
    ``smoothing_window=1`` this function is **bit-identical** to Eq 3-4 on every column
    carrying data — deviation exactly 0.0, not merely within float tolerance — and the
    51-sample smoothing is the ONLY deviation. Against PING-Mapper's own output,
    Pearson r = 0.99985 over 26.4 M samples in the detector's keep band. Both claims
    are enforced by ``tests/test_egn_published.py``, which also carries a reference
    implementation of Eq 3-4 to compare against.

    Two things to know before changing anything here:

    * **Eq 3 is a PLAIN mean** — it does not exclude no-data samples, and neither does
      this. PING-Mapper's shipped code has since diverged from its own paper and uses
      ``nanmean``. We match the PAPER. On our data the difference is immaterial inside
      the keep band (0.3-1.2% zeros) and lands where ``artifact_filter`` already cuts:
      the nadir band is 30% no-data, the far edge 4.9%.
    * **The 1e-6 divisor clamp is a deliberate departure from Eq 4.** On an all-zero
      column Eq 4 computes 0/0 and yields NaN; this yields 0. Both mean "no data", and
      ``extract_features`` masks those samples anyway (``block > 0``), but the choice
      should stay deliberate rather than drift.

    On the name: single-file averaging is **BAC** in the SonarWiz/sidescantools
    taxonomy, where true EGN pools across files into a table indexed by beam angle x
    slant range. We build no such table. The name here follows the peer-reviewed
    source above, which calls this operation EGN; the vendor distinction is real and
    worth one sentence in any write-up. For the method itself the lineage is:

        Capus, C. G., Banks, A. C., Coiras, E., Tena Ruiz, I., Smith, C. J., &
        Petillot, Y. R. (2008). Data correction for visualisation and classification
        of sidescan SONAR imagery. *IET Radar, Sonar & Navigation*, 2, 155-169.
        doi:10.1049/iet-rsn:20070032

        Chang, Y.-C., Hsu, S.-K., & Tsai, C.-H. (2010). Sidescan sonar image
        processing: correcting brightness variation and patching gaps. *Journal of
        Marine Science and Technology*, 18, 785-789.

    Cite those two for the method and Bodine et al. (2022, 2024) for the identical
    operation on recreation-grade sonar. Do NOT write "we applied EGN" without stating
    the operation.
    """
    # ``avg_profile`` (2026-11-05): an externally supplied Eq-3 mean, used when several
    # recordings of ONE survey share a normalizer (see ``pooled_egn_profile``). It is
    # the same plain per-column mean, taken over every ping of every recording in the
    # survey instead of one recording; smoothing and the clamp are unchanged.
    if avg_profile is None:
        avg_profile = np.mean(ss_img.astype(float), axis=0)
    avg_profile = np.asarray(avg_profile, float)
    if avg_profile.shape[0] != ss_img.shape[1]:
        raise ValueError(f"avg_profile has {avg_profile.shape[0]} columns, image has "
                         f"{ss_img.shape[1]}")
    avg_smooth  = uniform_filter1d(avg_profile, size=smoothing_window)
    avg_smooth[avg_smooth < 1e-6] = 1e-6
    # Return float32 — do NOT cast back to uint8 (values would be ~0-3)
    return (ss_img.astype(np.float32) / avg_smooth[np.newaxis, :])


def egn_column_stats(sonar_obj, config, bin_df=None, shared_preprocessing=None):
    """``(col_sum, n_pings)`` of the geometric-corrected side-scan image, i.e. the
    numerator and denominator of Eq 3, for one recording.

    Repeats exactly the steps :func:`run_sidescan` takes before ``_apply_egn`` (sort,
    Here4 repoint, shared preprocessing mask, geometric correction), so pooling these
    over the recordings of one survey gives the survey's Eq-3 mean. ``run_sidescan``
    saves the same pair to ``03_sidescan/egn_stats.npz``.
    """
    ss_img = sonar_obj.image("sidescan")
    df_ss = sonar_obj.df.query("survey == 'sidescan'").copy()
    ss_img, df_ss = sort_pings_by_time(ss_img, df_ss)
    if bin_df is not None:
        ss_img, df_ss, _ = repoint_sidescan(ss_img, df_ss, bin_df)
    if shared_preprocessing is not None:
        from zanjerobot.core.end_trim import shared_keep_mask
        keep = shared_keep_mask(df_ss, shared_preprocessing)
        ss_img = ss_img[keep]
        df_ss = df_ss.loc[keep].reset_index(drop=True)
    ss_corrected, _ = _geometric_correct(ss_img, df_ss["water_depth"].values,
                                         df_ss["max_range"].values, config)
    return ss_corrected.astype(float).sum(axis=0), int(ss_corrected.shape[0])


def pooled_egn_profile(stats):
    """Eq-3 mean over every ping of several recordings of ONE survey.

    ``stats`` is a list of ``(col_sum, n_pings)``. The recordings must share a column
    count; their ground-range grids each run 0..max_ground_range, which differs by a few
    centimetres between recordings of one survey, so pooling by column is pooling by
    ground range to within that.
    """
    widths = {len(s) for s, _ in stats}
    if len(widths) != 1:
        raise ValueError(f"recordings disagree on column count: {sorted(widths)}")
    total = sum(np.asarray(s, float) for s, _ in stats)
    n = sum(int(k) for _, k in stats)
    if n <= 0:
        raise ValueError("no pings to pool")
    return total / n


# ---------------------------------------------------------------------------
# Bottom detection validation
# ---------------------------------------------------------------------------

def _validate_bottom_detection(ss_img, bottom_idx, ping_depth, ping_max_range, fig_dir):
    """Plot bottom-detection index overlaid on representative waterfall columns.

    Also computes a quality metric: compares the auto-detected bottom_index
    against the expected index derived from water_depth / max_range. Logs a
    warning when mean absolute deviation exceeds 10% of the expected index,
    indicating the geometric correction may be unreliable.
    """
    n_pings = ss_img.shape[0]
    sample_pings = np.linspace(0, n_pings - 1, 5, dtype=int)
    center = ss_img.shape[1] // 2

    # Quality check: expected bottom index from depth / max_range ratio
    if bottom_idx is not None and len(bottom_idx) > 0:
        half = ss_img.shape[1] // 2
        expected_idx = (ping_depth / np.maximum(ping_max_range, 1e-6)) * half
        # mean absolute deviation — NOT the detector's MAD (median abs dev * 1.4826)
        mean_abs_dev = float(np.mean(np.abs(bottom_idx.astype(float) - expected_idx)))
        rel_dev = mean_abs_dev / max(float(np.mean(expected_idx)), 1.0)
        if rel_dev > 0.10:
            logger.warning(
                "  Bottom detection quality: mean absolute deviation = %.1f px "
                "(%.0f%% of expected). Geometric correction may be unreliable — "
                "inspect bottom_validation.png.",
                mean_abs_dev, rel_dev * 100,
            )
        else:
            logger.info("  Bottom detection quality OK (mean |dev| = %.1f px, %.0f%%)",
                        mean_abs_dev, rel_dev * 100)

    fig, axes = plt.subplots(1, 5, figsize=(15, 4), sharey=True)
    for ax, ping_i in zip(axes, sample_pings):
        strip = ss_img[ping_i, max(0, center - 20): center + 20].astype(float)
        sample_indices = np.arange(len(strip))
        ax.plot(strip, sample_indices, lw=0.8)
        if bottom_idx is not None and ping_i < len(bottom_idx):
            bi = int(bottom_idx[ping_i]) - max(0, center - 20)
            ax.axhline(bi, color="red", ls="--", lw=1.5, label="Auto bottom")
        ax.set_title(f"Ping {ping_i}", fontsize=9)
        ax.invert_yaxis()
    axes[0].set_ylabel("Sample index")
    fig.suptitle("Bottom Detection Validation (red = auto-detected bottom)")
    save_figure(fig, str(fig_dir / "bottom_validation.png"))
    logger.info("  Bottom validation figure saved; inspect before trusting geometric correction")


# ---------------------------------------------------------------------------
# Edge detection — per-ping boundary LineStrings
# ---------------------------------------------------------------------------

def _detect_boundary_per_ping(
    row: np.ndarray,
    nadir_blank_bins: int,
) -> tuple[int | None, int | None]:
    """Find the strongest backscatter transition on each side of nadir.

    Works outward from nadir on port and starboard independently.

    Corrected image layout (output of _geometric_correct):
      Port:       column 0 = far,  column center-1 = nadir
      Starboard:  column center = nadir, column n-1 = far

    We flip each side to nadir-first order (index 0 = nadir) for gradient
    computation, then map the result back to original column indices.

    Returns (port_k, stbd_k) where k is the distance-from-nadir index in the
    nadir-first array (0 = nadir, increasing = farther from vessel). Returns
    None for a side when no significant gradient is found beyond the blank zone.
    """
    n      = len(row)
    center = n // 2

    port = row[:center][::-1]   # index 0 = nadir, increasing = farther
    stbd = row[center:]          # index 0 = nadir, increasing = farther

    def _peak_gradient_idx(signal: np.ndarray, skip: int) -> int | None:
        search = signal[skip:]
        if len(search) < 2:
            return None
        grad = np.abs(np.diff(search.astype(float)))
        peak_val = grad.max()
        if peak_val == 0:
            return None
        return skip + int(np.argmax(grad))

    port_k = _peak_gradient_idx(port, nadir_blank_bins)
    stbd_k = _peak_gradient_idx(stbd, nadir_blank_bins)
    return port_k, stbd_k


def _run_edge_detection(
    ss_egn, ping_lat, ping_lon, ping_heading,
    ping_depth, max_ground_range: float,
    obstruction_geojson_path, out_dir, fig_dir, config,
) -> Path | None:
    """Detect obstruction deposit lateral boundaries within obstruction zone ROIs.

    For each ping in each ROI, finds the strongest cross-track backscatter
    transition on the port and starboard sides separately. Consecutive per-ping
    boundary positions are connected into LineString features (one per side per
    zone), which are then georeferenced and exported as GeoJSON.

    This replaces the previous approach that ran Canny over the full ROI swath
    and exported every edge pixel as a disconnected Point — producing 800k+
    features on a single survey and making the HTML map unloadable.
    """
    from zanjerobot.core.geometry import path_distance

    with open(obstruction_geojson_path) as f:
        zones_geojson = json.load(f)

    if not zones_geojson.get("features"):
        logger.info("  No obstruction zones to run edge detection on")
        return None

    ss_dist = path_distance(
        ping_lat, ping_lon,
        ref_lat=config.reference_point.latitude,
        ref_lon=config.reference_point.longitude,
    )

    n_pings, n_samples = ss_egn.shape
    center = n_samples // 2

    # Nadir blank in pixels (same formula used in _geometric_correct)
    nadir_blank_bins = max(
        1,
        int(config.sidescan.nadir_blank_m / max_ground_range * center)
        if max_ground_range > 0 else 5,
    )

    buffer           = config.sidescan.edge_roi_buffer_m
    all_features     = []
    all_edge_pixels  = []   # (global_ping_i, col_i) for overlay plot

    for feature in zones_geojson["features"]:
        props      = feature["properties"]
        zone_start = props.get("start_distance_m")
        zone_end   = props.get("end_distance_m")
        if zone_start is None or zone_end is None:
            continue

        roi_mask = (ss_dist >= zone_start - buffer) & (ss_dist <= zone_end + buffer)
        if roi_mask.sum() < 10:
            continue

        roi_indices = np.where(roi_mask)[0]
        roi_img     = ss_egn[roi_mask, :]
        zone_id     = props.get("zone_id", len(all_features))

        port_coords = []   # (lat, lon) for port boundary, one per ping
        stbd_coords = []   # (lat, lon) for starboard boundary, one per ping

        for local_i, global_i in enumerate(roi_indices):
            row    = roi_img[local_i, :]
            port_k, stbd_k = _detect_boundary_per_ping(row, nadir_blank_bins)

            # Port: nadir-first index k → original column (center-1-k)
            # Ground range from nadir = k / (center-1) * max_ground_range
            if port_k is not None:
                gr = port_k / max(center - 1, 1) * max_ground_range
                lat, lon = pixel_to_latlon(
                    float(ping_lat[global_i]), float(ping_lon[global_i]),
                    float(ping_heading[global_i]), gr, "port",
                )
                port_coords.append((lat, lon))
                all_edge_pixels.append((int(global_i), int(center - 1 - port_k)))

            # Starboard: nadir-first index k → original column (center+k)
            # Ground range from nadir = k / (n_samples-center) * max_ground_range
            if stbd_k is not None:
                gr = stbd_k / max(n_samples - center, 1) * max_ground_range
                lat, lon = pixel_to_latlon(
                    float(ping_lat[global_i]), float(ping_lon[global_i]),
                    float(ping_heading[global_i]), gr, "starboard",
                )
                stbd_coords.append((lat, lon))
                all_edge_pixels.append((int(global_i), int(center + stbd_k)))

        if len(port_coords) >= 2:
            all_features.append({
                "type": "Feature",
                "geometry": {
                    "type":        "LineString",
                    "coordinates": [[lon, lat] for lat, lon in port_coords],
                },
                "properties": {"zone_id": zone_id, "side": "port"},
            })
        if len(stbd_coords) >= 2:
            all_features.append({
                "type": "Feature",
                "geometry": {
                    "type":        "LineString",
                    "coordinates": [[lon, lat] for lat, lon in stbd_coords],
                },
                "properties": {"zone_id": zone_id, "side": "starboard"},
            })

    _plot_edge_overlay(ss_egn, all_edge_pixels, str(fig_dir / "edge_detection.png"), config)

    geojson_path = out_dir / "obstruction_edges.geojson"
    with open(geojson_path, "w") as f:
        json.dump({"type": "FeatureCollection", "features": all_features}, f, indent=2)

    logger.info("  Edge detection: %d boundary LineString(s) across %d zone(s)",
                len(all_features), len(zones_geojson["features"]))
    return geojson_path if all_features else None


# ---------------------------------------------------------------------------
# Canal trim
# ---------------------------------------------------------------------------

def persist_aligned_cutoff(out_dir, cutoff, n_pings):
    """Always write a cutoff_range.npy row-aligned to the corrected image.

    When the trim did not run (``cutoff is None``), persist an all-NaN (n_pings, 2)
    cutoff (NaN = keep-all, per apply_canal_cutoff) so the file can never be left
    stale/misaligned from a prior run.
    """
    if cutoff is None:
        cutoff = np.full((int(n_pings), 2), np.nan)
    cutoff = np.asarray(cutoff, float)
    np.save(Path(out_dir) / "cutoff_range.npy", cutoff)
    return cutoff


def _canal_frame(config, ping_lat, ping_lon, centerline=None, half_width_m=None,
                 run_dir=None):
    """Build (CenterlineFrame, half_width_m, (poly_lat, poly_lon)) for the trim, or
    (None, None, None) when the trim is disabled / no centerline is available.

    Centerline source, in precedence order:

    1. an explicit in-memory ``centerline`` (``(poly_lat, poly_lon)``, e.g. from the
       notebook picker);
    2. the run's own trim spec — ``<run_dir>/03_sidescan/canal_trim.json``, else the
       shared ``centerlines/<run>.json`` (see ``canal_trim.find_trim_spec``);
    3. the configured ``canal_centerline_geojson``.

    All require ``canal_trim_enabled``. Tier 2 exists so a CLI run trims from the same
    per-run line the notebook and ``extract-features`` use: ``canal_centerline_geojson``
    is ONE global path, so it cannot be correct for more than one reach at a time and
    ships as null.

    Half-width W: an explicit ``half_width_m`` (the notebook's ``CANAL_HALF_WIDTH_M``)
    wins; otherwise a tier-2 spec's own W, since W belongs to the reach and a stale
    global ``canal_trim_half_width_m`` would silently widen the band; otherwise the
    configured W. Passing it explicitly — rather than mutating ``config`` — keeps the
    override local to the call, so it cannot leak into later stages of a notebook session.

    Returns the resolved centerline polyline too, so run_sidescan can persist the
    EXACT centerline+W the trim used (the map's ±W band is drawn from that, not
    re-guessed from config). Shared by the per-ping data trim (_trim_to_canal) and
    the mesh-fill display trim (build_sidescan_tiles) so both use the same frame."""
    sc = config.sidescan
    if not sc.canal_trim_enabled:
        return None, None, None
    from zanjerobot.core.canal_frame import CenterlineFrame
    spec = spec_source = spec_W = None
    if centerline is None and run_dir is not None:
        from zanjerobot.core.canal_trim import find_trim_spec
        spec, spec_source = find_trim_spec(run_dir)
    if centerline is not None:
        poly_lat = np.asarray(centerline[0], float)
        poly_lon = np.asarray(centerline[1], float)
        if poly_lat.size < 2:
            return None, None, None
    elif spec is not None:
        poly_lat = np.asarray(spec["centerline_lat"], float)
        poly_lon = np.asarray(spec["centerline_lon"], float)
        spec_W = float(spec["half_width_m"])
        logger.info("  Canal trim: %s centerline (%d pts, W=%.4g)",
                    spec_source, poly_lat.size, spec_W)
    elif sc.canal_centerline_geojson:
        from zanjerobot.core.canal_frame import load_centerline_geojson
        if not Path(sc.canal_centerline_geojson).exists():
            logger.warning("  Canal trim: centerline file not found: %s "
                           "(paths resolve from the run directory — use ../ if needed) — skipping",
                           sc.canal_centerline_geojson)
            return None, None, None
        poly = load_centerline_geojson(sc.canal_centerline_geojson)
        if poly is None:
            logger.warning("  Canal trim: no LineString feature in %s — skipping",
                           sc.canal_centerline_geojson)
            return None, None, None
        poly_lat, poly_lon = poly
    else:
        return None, None, None
    frame = CenterlineFrame(poly_lat, poly_lon,
                            float(np.mean(ping_lat)), float(np.mean(ping_lon)))
    if half_width_m is not None:
        W = half_width_m
    elif spec_W is not None:
        W = spec_W          # W belongs to the reach, not to a global config value
    else:
        W = sc.canal_trim_half_width_m
    return frame, W, (poly_lat, poly_lon)


def _trim_to_canal(ss, ping_lat, ping_lon, ping_heading, ping_speed,
                   max_ground_range, out_dir, config, centerline=None,
                   half_width_m=None):
    """Trim returns with |n| > W from the traced centerline. Returns
    (ss_trimmed, cutoff_range_m) or (ss, None) when disabled / no centerline.

    ``centerline`` (optional in-memory ``(poly_lat, poly_lon)``) and ``half_width_m``
    (optional W) override the configured geojson file / W (see _canal_frame)."""
    frame, half_width_m, _poly = _canal_frame(config, ping_lat, ping_lon,
                                              centerline=centerline,
                                              half_width_m=half_width_m,
                                              run_dir=Path(out_dir).parent)
    if frame is None:
        return ss, None
    cutoff = compute_canal_cutoff(ping_lat, ping_lon, ping_heading, ping_speed,
                                  max_ground_range, ss.shape[1], frame,
                                  half_width_m, config.sidescan.canal_min_speed_mps)
    ss_trimmed = apply_canal_cutoff(ss, cutoff, max_ground_range)
    frac = float(np.isfinite(cutoff).any(axis=1).mean())
    logger.info("  Canal trim: W=%.1f m; cutoff on %.0f%% of pings",
                half_width_m, frac * 100)
    return ss_trimmed, cutoff


# ---------------------------------------------------------------------------
# Georectification
# ---------------------------------------------------------------------------

def _overlay_keep_mask(ping_lat, ping_lon, ping_heading, ping_speed, ping_time,
                       config):
    """Per-ping render mask for the mosaic, or None when both gates are off.

    The turn rate is measured on the ``smooth_track`` heading rather than the raw
    gps_heading, because that is the heading the swath is drawn with — gating on a
    different heading than the one being rendered would drop the wrong pings.
    ``smooth_track`` runs over the full contiguous series here; the mask only
    suppresses rendering, so excluding pings never perturbs the smoothed heading
    of the pings that survive.
    """
    cfg = config.sidescan
    min_spd = float(getattr(cfg, "overlay_exclude_min_speed_mps", 0.0) or 0.0)
    max_turn = float(getattr(cfg, "overlay_exclude_max_turn_degs", 0.0) or 0.0)
    if min_spd <= 0 and max_turn <= 0:
        return None
    if ping_time is None:
        if max_turn > 0:
            logger.warning("  Ping gates: no ping_time; turn gate disabled "
                           "(speed gate still applies)")
        max_turn = 0.0
        ping_time = np.arange(len(ping_lat), dtype=float)

    # Turn rate on the SAME heading the mosaic is drawn with — which is now the
    # pipeline's single ping_heading, not a separately re-derived tangent. Gating on a
    # different heading than the one being rendered drops the wrong pings.
    keep = ping_keep_mask(ping_speed, ping_heading, ping_time,
                          min_speed_mps=min_spd, max_turn_degs=max_turn)
    n_drop = int((~keep).sum())
    logger.info("  Ping gates (speed>=%.2f m/s, turn<=%.0f deg/s): "
                "dropping %d/%d pings (%.1f%%) from the mosaic",
                min_spd, max_turn, n_drop, keep.size,
                100.0 * n_drop / max(keep.size, 1))
    if not keep.any():
        logger.warning("  Ping gates excluded EVERY ping; mosaic will be empty")
    return keep


def _georectify_and_save(
    ss_egn, ping_lat, ping_lon, ping_heading, ping_speed, ping_max_range,
    out_dir, fig_dir, config, frame=None, half_width_m=None,
    max_ground_range=None, ping_time=None, stretch=None,
) -> dict | None:
    """Georectify the corrected sidescan; write a GeoTIFF + tiled map overlay.

    Returns ``{"tif": Path|None, "tiles": {"dir","min_zoom","max_zoom","bounds"}|None,
    "bounds": [[s,w],[n,e]]}`` (or None if the mosaic is degenerate). ``tiles`` is
    a directory of XYZ PNG tiles (from ``mesh_fill.build_sidescan_tiles``) ready to
    drape on the folium map as a TileLayer. The GeoTIFF is written only when
    rasterio is available.

    Both mosaics honour the ping-exclusion gates (station-keeping dwell + pivots).
    The turn rate is measured on ``ping_heading`` — the pipeline's single heading,
    which is what BOTH the GeoTIFF raster and the tiles are now drawn with — so the
    gate, the raster and the tiles never disagree about which pings were rendered or
    where they went.
    """
    keep = _overlay_keep_mask(ping_lat, ping_lon, ping_heading, ping_speed,
                              ping_time, config)

    raster, transform = georectify_sidescan(
        ss_egn, ping_lat, ping_lon, ping_heading, ping_max_range,
        pixel_size_m=config.sidescan.canal_overlay_pixel_m,   # coarse = lean memory for a map
        max_ground_range=max_ground_range,   # true ground-range scale (not raw slant)
        keep=keep,
    )
    if raster.size == 1:
        return None

    rows, cols = raster.shape
    deg_per_row = transform["pixel_size_deg_lat"]
    deg_per_col = transform["pixel_size_deg_lon"]
    west  = transform["x_min"]
    north = transform["y_max"]
    east  = west  + cols * deg_per_col
    south = north - rows * deg_per_row
    bounds = [[south, west], [north, east]]   # folium ImageOverlay order

    # --- static preview figure (unchanged) ---
    dm = raster > 0
    vmin = float(np.percentile(raster[dm], 5)) if dm.any() else 0.0
    vmax = float(np.percentile(raster[dm], 95)) if dm.any() else 1.0
    fig, ax = plt.subplots(figsize=(8, 8))
    ax.imshow(raster, cmap=SONAR_CMAP, aspect="equal", vmin=vmin, vmax=vmax)
    ax.set_title("Georectified SideScan Mosaic")
    ax.set_xlabel("Column (east →)")
    ax.set_ylabel("Row (north ↓)")
    save_figure(fig, str(fig_dir / "sidescan_mosaic_map.png"), config.dpi)

    # --- GeoTIFF (optional; needs rasterio) ---
    tif_path = None
    try:
        import rasterio
        from rasterio.transform import from_bounds
        from rasterio.crs import CRS
        tif_path = out_dir / "sidescan_mosaic.tif"
        affine = from_bounds(west, south, east, north, cols, rows)
        with rasterio.open(
            tif_path, "w", driver="GTiff", height=rows, width=cols, count=1,
            dtype=raster.dtype, crs=CRS.from_epsg(4326), transform=affine,
        ) as dst:
            dst.write(raster, 1)
        logger.info("  Georectified mosaic → %s", tif_path)
    except ImportError:
        logger.warning("rasterio not available; skipping GeoTIFF export")

    # --- tiled map overlay (XYZ PNG tiles for a folium TileLayer) ---
    from zanjerobot.core.mesh_fill import build_sidescan_tiles
    tiles_dir = out_dir / "sidescan_tiles"
    # Tile the image on its true GROUND-range scale; median slant only as a
    # legacy fallback (it over-stretches cross-track by slant/ground).
    tile_gr = (max_ground_range if max_ground_range is not None
               else float(np.median(ping_max_range)))
    tiles_info = build_sidescan_tiles(
        ping_lat, ping_lon, ping_heading, ping_speed, ss_egn,
        tile_gr, tiles_dir, config,
        frame=frame, half_width_m=half_width_m, keep=keep, stretch=stretch,
        heading=ping_heading,   # the ONE heading; see mesh_fill.build_sidescan_tiles
    )
    if tiles_info:
        logger.info("  Sidescan tile overlay → %s", tiles_info["dir"])
    else:
        logger.warning("  Sidescan tile overlay degenerate; skipping")

    return {
        "tif":    tif_path,
        "tiles":  tiles_info,
        "bounds": tiles_info["bounds"] if tiles_info else bounds,
    }


# ---------------------------------------------------------------------------
# Plotting helpers
# ---------------------------------------------------------------------------

def _plot_waterfall(img, path, title, config):
    fig, ax = plt.subplots(figsize=(12, 4))
    ax.imshow(img.T, aspect="auto", cmap=SONAR_CMAP, interpolation="bilinear")
    ax.set_xlabel("Ping index (along track)")
    ax.set_ylabel("Sample index (cross track)")
    ax.set_title(title)
    fig.tight_layout()
    save_figure(fig, path, config.dpi)


def _plot_canal_frame(ss_egn, ping_lat, ping_lon, ping_heading, ping_speed,
                      max_ground_range, fig_dir, config, centerline=None):
    """Render the canal-centerline (s, n) figure from the USER centerline
    (in-memory ``centerline`` or the traced ``canal_centerline_geojson``); returns
    the active centerline, or None when no user centerline is available."""
    cfg = config.sidescan
    return build_canal_figure(
        ss_egn, ping_lat, ping_lon, ping_heading, ping_speed, max_ground_range,
        str(Path(fig_dir) / "canal_frame.png"),
        pixel_size_m=cfg.canal_pixel_size_m,
        min_speed_mps=cfg.canal_min_speed_mps,
        dpi=config.dpi,
        centerline_geojson=cfg.canal_centerline_geojson,
        centerline=centerline,
        smooth_m=cfg.canal_smooth_m,
    )


def _plot_edge_overlay(ss_egn, edge_pixels, path, config):
    """Plot corrected waterfall with detected boundary positions overlaid."""
    fig, ax = plt.subplots(figsize=(12, 4))
    vmin = float(np.percentile(ss_egn[ss_egn > 0], 5)) if (ss_egn > 0).any() else 0
    vmax = float(np.percentile(ss_egn[ss_egn > 0], 95)) if (ss_egn > 0).any() else 1
    ax.imshow(ss_egn.T, aspect="auto", cmap=SONAR_CMAP, interpolation="bilinear",
              vmin=vmin, vmax=vmax)

    if edge_pixels:
        pings = [p for p, _ in edge_pixels]
        cols  = [c for _, c in edge_pixels]
        ax.scatter(pings, cols, c="cyan", s=2, alpha=0.7, linewidths=0, zorder=3)

    ax.set_xlabel("Ping index")
    ax.set_ylabel("Sample index (cross track)")
    ax.set_title(f"Corrected SideScan — detected boundaries: {len(edge_pixels)} points")
    fig.tight_layout()
    save_figure(fig, path, config.dpi)
