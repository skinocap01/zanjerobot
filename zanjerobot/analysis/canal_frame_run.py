"""Standalone driver for the canal-centerline (s, n) sidescan figure.

Ad-hoc use on a single .sl3 (e.g. the 15 m-swath RTK runs clean_new / new_dirty),
independent of a full pipeline run. All real work lives in core.canal_frame.

    from zanjerobot.analysis import canal_frame_run as cfr
    cfr.render_run("clean_new.sl3", "out/", load_config())
"""

import copy
from pathlib import Path

import numpy as np

from zanjerobot.core.canal_frame import build_canal_figure
from zanjerobot.core.georef import heading_series_to_degrees


def render_from_arrays(ss_img, ping_lat, ping_lon, ping_heading, ping_speed,
                       max_ground_range, out_path, config, centerline=None):
    """Array-level entry (bypasses .sl3). Returns the active centerline or None."""
    cfg = config.sidescan
    return build_canal_figure(
        ss_img, ping_lat, ping_lon, ping_heading, ping_speed, max_ground_range,
        out_path,
        pixel_size_m=cfg.canal_pixel_size_m,
        min_speed_mps=cfg.canal_min_speed_mps,
        dpi=config.dpi,
        centerline_geojson=cfg.canal_centerline_geojson,
        centerline=centerline,
        smooth_m=cfg.canal_smooth_m,
    )


def render_run(sl3_path, out_dir, config, centerline_geojson=None):
    """Load a .sl3, geometric-correct + EGN, render the canal figure.

    Returns the saved figure Path, or None if the frame was skipped.
    """
    from sonarlight import Sonar
    from zanjerobot.stages.sidescan import _geometric_correct, _apply_egn

    if centerline_geojson is not None:
        config = copy.deepcopy(config)
        config.sidescan.canal_centerline_geojson = centerline_geojson

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # augment_coords=False: this function reads only plain latitude/longitude/
    # gps_heading/gps_speed, and the augmentation loop costs ~70x the rest of the
    # parse for four columns nobody reads. See run_ingest's docstring.
    sonar = Sonar(str(sl3_path), clean=True, augment_coords=False)
    df = sonar.df.query("survey == 'sidescan'").sort_values("datetime").reset_index(drop=True)
    ss_img = sonar.image("sidescan")

    ping_lat = df["latitude"].values
    ping_lon = df["longitude"].values
    ping_heading = heading_series_to_degrees(df["gps_heading"].values)  # sonarlight = radians
    ping_speed = (df["gps_speed"].values if "gps_speed" in df.columns
                  else np.full(len(df), 1.0))
    depths = df["water_depth"].values
    max_ranges = df["max_range"].values

    ss_corr, max_ground_range = _geometric_correct(ss_img, depths, max_ranges, config)
    ss_egn = _apply_egn(ss_corr, config.sidescan.egn_smoothing_window)

    out_path = out_dir / "canal_frame.png"
    cl = render_from_arrays(ss_egn, ping_lat, ping_lon, ping_heading, ping_speed,
                            max_ground_range, str(out_path), config)
    return out_path if cl is not None else None
