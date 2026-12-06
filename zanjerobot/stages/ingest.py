import json
import logging
from pathlib import Path
import numpy as np
import pandas as pd
from zanjerobot.config import PipelineConfig

logger = logging.getLogger(__name__)


class MergedSonar:
    """Several .sl3 files presented as one survey.

    Holds its sources in TIME order, so concatenating each channel's pings in
    source order is the same as sorting them by time. Exposes the only two
    attributes the pipeline asks of a sonarlight ``Sonar``: ``df`` and
    ``image(channel)``.
    """

    def __init__(self, sources):
        self.sources = list(sources)
        frames = []
        for s in self.sources:
            frame = s.df.copy()
            # Stamped per ping, not just recorded in metadata.json: a merged run
            # breaks the one-run-one-file assumption every artifact was built
            # under, and a detection has to be traceable to a recording.
            frame["source_file"] = _source_name(s)
            frames.append(frame)
        self.df = pd.concat(frames, ignore_index=True)

    def image(self, which):
        imgs = [s.image(which) for s in self.sources]
        widths = {int(np.shape(a)[1]) for a in imgs}
        if len(widths) > 1:
            detail = ", ".join(f"{_source_name(s)}={np.shape(a)[1]}"
                               for s, a in zip(self.sources, imgs))
            raise ValueError(
                f"sources disagree on the {which} sample count ({detail}). A merged "
                "run needs one across-track grid — process them as separate runs.")
        return np.vstack(imgs)


def merge_sonars(sonars):
    """Merge parsed sonar objects that are one continuous survey into one.

    Sources are ordered by their first ping, so the merged pings come out in time
    order and image row *i* still describes df row *i*.

    Raises ValueError if two sources overlap in time: that equality between
    source order and time order is what keeps the image aligned with the df, and
    overlapping files are two recordings of the same water rather than one
    survey continuing.
    """
    ordered = sorted(sonars, key=lambda s: pd.Timestamp(s.df["datetime"].min()))
    _check_range_settings(ordered)
    for prev, nxt in zip(ordered, ordered[1:]):
        prev_end = pd.Timestamp(prev.df["datetime"].max())
        next_start = pd.Timestamp(nxt.df["datetime"].min())
        if next_start <= prev_end:
            raise ValueError(
                f"sources overlap in time: {_source_name(prev)} ends {prev_end} but "
                f"{_source_name(nxt)} starts {next_start}. Two files covering the same "
                "water are not one survey — process them as separate runs.")
        _check_seam(prev, nxt, prev_end, next_start)
    return MergedSonar(ordered)


def _source_name(sonar):
    """A human label for a source in an error message."""
    return str(getattr(sonar, "path", None) or "<unnamed .sl3>")


#: Relative tolerance on the per-file median ``max_range``. Real files carry a
#: little per-ping jitter (newsite_reach2_tile1_0707 holds three distinct values around
#: 14.996 m); a different RANGE SETTING differs by a factor, not by centimetres.
RANGE_SETTING_RTOL = 0.01


#: How far apart, in metres and seconds, two files may sit at their seam and still
#: be one survey resuming. Calibrated against the REAL seams in the corpus, measured
#: between the last and first ping positions: reach2 tile1 -> tile2 is 1 m / 9 s
#: (a recorder rollover mid-transect) and dirty2 -> dirty3 is 28 m / 1,696 s (a
#: 28-minute break). Both clear these limits by well over an order of magnitude.
#: The limits exist to catch the opposite case, which nothing else in the guard set
#: sees: newsite_reach1 and newsite_reach2_tile1 are 17.8 km apart, do not overlap in time,
#: and share a range setting.
MAX_SEAM_GAP_M = 1_000.0
MAX_SEAM_GAP_S = 2 * 3600.0


def _check_seam(prev, nxt, prev_end, next_start):
    """Refuse a junction too wide to be one survey resuming.

    Distance is measured between the LAST ping of one file and the FIRST ping of the
    next — the actual seam, not the file centroids, which would read a long transect
    as distant from its own continuation.
    """
    gap_s = (next_start - prev_end).total_seconds()
    end = _last_fix(prev.df)
    start = _first_fix(nxt.df)
    if end is None or start is None:
        logger.warning("  Cannot check the seam between %s and %s — no usable "
                       "position on one side; merging unchecked",
                       _source_name(prev), _source_name(nxt))
        return
    from zanjerobot.analysis.gps_compare import haversine_m
    gap_m = float(haversine_m(end[0], end[1], start[0], start[1]))
    if gap_m > MAX_SEAM_GAP_M or gap_s > MAX_SEAM_GAP_S:
        raise ValueError(
            f"{_source_name(prev)} and {_source_name(nxt)} are {gap_m/1000:.2f} km "
            f"apart and {gap_s/3600:.2f} h apart at their seam — too far to be one "
            f"survey resuming (limits: {MAX_SEAM_GAP_M/1000:.1f} km, "
            f"{MAX_SEAM_GAP_S/3600:.0f} h). Process them as separate runs.")
    logger.info("  Seam %s -> %s: %.0f m, %.0f s",
                _source_name(prev), _source_name(nxt), gap_m, gap_s)


def _first_fix(df):
    """(lat, lon) of the earliest ping carrying a finite position, or None."""
    return _edge_fix(df, last=False)


def _last_fix(df):
    """(lat, lon) of the latest ping carrying a finite position, or None."""
    return _edge_fix(df, last=True)


def _edge_fix(df, *, last):
    ok = df[np.isfinite(df["latitude"].to_numpy(float))
            & np.isfinite(df["longitude"].to_numpy(float))]
    if ok.empty:
        return None
    ok = ok.sort_values("datetime")
    row = ok.iloc[-1] if last else ok.iloc[0]
    return float(row["latitude"]), float(row["longitude"])


def _check_range_settings(ordered):
    """Refuse sources recorded at different range settings.

    ``_geometric_correct`` derives one ``max_ground_range`` from the median slant
    range over everything it is handed, and ``_apply_egn`` divides by a single
    across-track mean profile. Both silently rescale the minority file's
    cross-track axis when two settings are pooled, with no error anywhere
    downstream — so it has to be caught here.
    """
    medians = [float(np.median(s.df["max_range"].to_numpy(float))) for s in ordered]
    lo, hi = min(medians), max(medians)
    if hi - lo > RANGE_SETTING_RTOL * hi:
        detail = ", ".join(f"{_source_name(s)}={m:.3f} m"
                           for s, m in zip(ordered, medians))
        raise ValueError(
            f"sources disagree on max_range ({detail}). Files recorded at different "
            "range settings cannot share one geometric correction or one EGN profile "
            "— process them as separate runs.")


def run_ingest(
    sl3_path: str | Path,
    output_dir: str | Path,
    config: PipelineConfig,
    row_start: int | None = None,
    row_end: int | None = None,
    bin_paths: str | Path | list | None = None,
    augment_coords: bool = False,
) -> dict:
    """Stage 1: Parse .sl3 file and export channel CSVs.

    If ``bin_paths`` is given (one or more ArduPilot ``.BIN`` dataflash logs
    covering the same survey), each ping's position is repointed onto the Here4
    GPS track from the log — the higher-accuracy, RTK-capable receiver. Pings the
    log does not cover are dropped (no fallback to the Lowrance sonar GPS). This
    is the GPS source when a log is available; without it the pipeline uses the
    Lowrance GPS exactly as before.

    ``augment_coords`` turns on sonarlight's dead-reckoning coordinate fix, which
    adds four ``*_augmented`` columns. It defaults to OFF: nothing in this package
    reads those columns, and computing them is a per-row Python loop over every
    frame in the file (before unkept channels are dropped) that costs ~70x the
    rest of ingest — measured 20.5 s of a 20.8 s ingest on a 316 MB .sl3. It is a
    kwarg rather than a hardcoded False because it is sonarlight's own answer to
    the Lowrance position staircase; this pipeline answers that with Here4 (.BIN)
    repointing instead, so the only reason to turn it back on is a survey with no
    .BIN log.

    ``config`` IS read (since 2026-11-04) for the shared end trim:
    ``shallowing_detector.edge_trim_m`` and ``min_speed_mps`` set the window that cuts
    the first and last metres of the recording, and all data recorded at or below
    ``min_speed_mps``, from BOTH channels (:mod:`zanjerobot.core.end_trim`). A caller that memoizes ``run_ingest`` must include
    those two values in its cache key. The window is returned in
    ``metadata["end_trim"]`` (``None`` when off or the recording is too short) and the
    full spec in ``metadata["shared_preprocessing"]``.

    Returns a dict with keys:
        "downscan_csv": Path to downscan CSV
        "sidescan_csv": Path to sidescan CSV (or None)
        "metadata":     dict of survey metadata
        "sonar":        the sonarlight Sonar object (kept in memory for Stage 3)
    """
    from sonarlight import Sonar

    out = Path(output_dir) / "01_ingest"
    out.mkdir(parents=True, exist_ok=True)

    # One .sl3, or several that are one continuous survey (a recorder rollover
    # splits a single transect across files). Normalised the same way bin_paths is
    # below. sonarlight.Sonar records its own .path, so merge_sonars can name each
    # source in errors and stamp it per ping without being told separately.
    single = isinstance(sl3_path, (str, Path))
    sl3_paths = [sl3_path] if single else list(sl3_path)
    if not sl3_paths:
        raise ValueError("no .sl3 file given")

    logger.info("Loading %s", ", ".join(str(p) for p in sl3_paths))
    parsed = [Sonar(str(p), clean=True, augment_coords=augment_coords)
              for p in sl3_paths]
    if len(parsed) == 1:
        sl = parsed[0]
        source_file = str(sl3_paths[0]) if single else [str(sl3_paths[0])]
    else:
        sl = merge_sonars(parsed)
        # Time order, which merge_sonars may have changed from argument order.
        source_file = [_source_name(s) for s in sl.sources]
        logger.info("  Merged %d .sl3 file(s) into one run: %s",
                    len(source_file), ", ".join(source_file))

    df_all = sl.df.copy()

    # Determine downscan channel name
    if "downscan" in df_all["survey"].values:
        ds_survey = "downscan"
    elif "primary" in df_all["survey"].values:
        ds_survey = "primary"
        logger.warning("No 'downscan' channel found; using 'primary'")
    else:
        raise ValueError("No downscan or primary channel found in .sl3 file")

    df_ds = df_all[df_all["survey"] == ds_survey].copy()
    df_ds = df_ds.sort_values("datetime").reset_index(drop=True)

    if row_start is not None or row_end is not None:
        df_ds = df_ds.iloc[row_start:row_end].reset_index(drop=True)

    # Sidescan channel (optional)
    has_sidescan = "sidescan" in df_all["survey"].values
    df_ss = None
    if has_sidescan:
        df_ss = df_all[df_all["survey"] == "sidescan"].copy()
        df_ss = df_ss.sort_values("datetime").reset_index(drop=True)
        if row_start is not None or row_end is not None:
            df_ss = df_ss.iloc[row_start:row_end].reset_index(drop=True)
    else:
        logger.warning("No sidescan channel found; Stages 3-4 sidescan steps will be skipped")

    # Optional: repoint positions onto the Here4 (.BIN) GPS track. Pings the log
    # does not cover are dropped — no fallback to the Lowrance position.
    bin_df = None
    gps_provenance = {"source": "sl3_lowrance", "bin_paths": None}
    if bin_paths:
        from zanjerobot.analysis import gps_compare as gc

        paths = [bin_paths] if isinstance(bin_paths, (str, Path)) else list(bin_paths)
        logger.info("  Re-georeferencing off Here4 track from %d .BIN log(s)", len(paths))
        bin_df = pd.concat([gc.read_bin_gps(p) for p in paths], ignore_index=True)
        bin_df = bin_df.sort_values("utc").reset_index(drop=True)

        df_ds, ds_info = gc.apply_here4_positions(df_ds, bin_df)
        logger.info("  downscan: %d/%d pings on Here4 (%.0f%%, median shift %.2f m), %d dropped (no coverage)",
                    ds_info["n_here4"], ds_info["n_total"],
                    100 * ds_info["here4_fraction"], ds_info["median_shift_m"],
                    ds_info["n_dropped_no_coverage"])
        ss_info = None
        if df_ss is not None:
            df_ss, ss_info = gc.apply_here4_positions(df_ss, bin_df)
        gps_provenance = {
            "source": "here4_bin",
            "bin_paths": [str(p) for p in paths],
            "downscan": ds_info,
            "sidescan": ss_info,
        }

    # Shared preprocessing (2026-11-04): ONE step for every channel. The end-trim window is
    # computed once from the down-scan's moving DGPS track, and both channels keep only the
    # data recorded inside it AND faster than min_speed_mps (stationary data removed).
    # run_sidescan applies the same spec to its own copy of the pings, so the image stays
    # row-aligned with 01_ingest/sidescan.csv. See zanjerobot.core.end_trim.
    from zanjerobot.core.end_trim import end_trim_window, shared_keep_mask
    _sd = getattr(config, "shallowing_detector", None)
    shared = None
    end_trim = None
    if _sd is not None:
        end_trim = end_trim_window(df_ds, _sd.edge_trim_m, _sd.min_speed_mps)
        shared = {"end_trim": end_trim, "min_speed_mps": float(_sd.min_speed_mps or 0.0)}
        n_ds0 = len(df_ds)
        df_ds = df_ds.loc[shared_keep_mask(df_ds, shared)].reset_index(drop=True)
        n_ss0 = len(df_ss) if df_ss is not None else 0
        if df_ss is not None:
            df_ss = df_ss.loc[shared_keep_mask(df_ss, shared)].reset_index(drop=True)
        shared["downscan_dropped"] = int(n_ds0 - len(df_ds))
        shared["sidescan_dropped"] = int(n_ss0 - (len(df_ss) if df_ss is not None else 0))
        logger.info("  Shared preprocessing (end trim %s, stationary <= %.2f m/s): dropped "
                    "%d downscan / %d sidescan data points",
                    f"{end_trim['trim_m']:.0f} m" if end_trim else "off",
                    shared["min_speed_mps"], shared["downscan_dropped"],
                    shared["sidescan_dropped"])

    # Export CSVs — exclude 'frames' column (raw pixel bytes, ~hundreds of MB)
    export_cols = [c for c in df_ds.columns if c != "frames"]
    ds_csv = out / "downscan.csv"
    df_ds[export_cols].to_csv(ds_csv, index=False)
    logger.info("  Wrote %d downscan rows → %s", len(df_ds), ds_csv)

    ss_csv = None
    if df_ss is not None:
        ss_csv = out / "sidescan.csv"
        ss_export_cols = [c for c in df_ss.columns if c != "frames"]
        df_ss[ss_export_cols].to_csv(ss_csv, index=False)
        logger.info("  Wrote %d sidescan rows → %s", len(df_ss), ss_csv)

    metadata = {
        "source_file": source_file,
        "downscan_channel": ds_survey,
        "downscan_rows": len(df_ds),
        "has_sidescan": has_sidescan,
        "sidescan_rows": len(df_ss) if df_ss is not None else 0,
        "date_range": [
            str(df_ds["datetime"].iloc[0]),
            str(df_ds["datetime"].iloc[-1]),
        ],
        "gps_bbox": {
            "lat_min": float(df_ds["latitude"].min()),
            "lat_max": float(df_ds["latitude"].max()),
            "lon_min": float(df_ds["longitude"].min()),
            "lon_max": float(df_ds["longitude"].max()),
        },
        "gps_provenance": gps_provenance,
        "row_crop": {"start": row_start, "end": row_end},
        "end_trim": end_trim,
        "shared_preprocessing": shared,
    }
    meta_path = out / "metadata.json"
    with open(meta_path, "w") as f:
        json.dump(metadata, f, indent=2)

    return {
        "downscan_csv": ds_csv,
        "sidescan_csv": ss_csv,
        "metadata": metadata,
        "sonar": sl,
        "bin_df": bin_df,
    }
