"""Shared preprocessing: cut each recording's ends and its stationary data, for every channel.

Two rules, applied once at ingest to the down-scan and side-scan alike (2026-11-04):

* the END TRIM below — the first and last ``trim_m`` of each recording;
* the STATIONARY filter — data recorded at or below ``min_speed_mps`` (see
  :func:`shared_keep_mask`). A stationary sonar logs the same patch of bed many times,
  which would dominate the side-scan range normalizer's per-bin average and reads as false
  shallowing in the down-scan; the side-scan mosaic the annotators labelled already left
  these pings out.

End trim, in detail:

The vehicle is launched and recovered beside the canal wall, so the ends of a recording
hold wall returns that read as shallowing (down-scan) and as bright wall imagery
(side-scan). Since 2026-11-04 the trim is ONE preprocessing step applied at ingest to
both channels, instead of a down-scan-only step: the window is computed once per
recording, as a time interval, and every channel keeps only the data recorded inside it.

The window is measured on the down-scan channel's (DGPS-repositioned) track, using only
data points recorded while moving faster than ``min_speed_mps`` — the same moving-only
horizontal distance axis the down-scan stage has always used — so the down-scan result
is what the old down-scan trim gave on a run with no operator crop.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from zanjerobot.core.geometry import path_distance


def _utc_ns(times) -> np.ndarray:
    """Timestamps as naive-UTC ``datetime64[ns]`` (tz-aware input converted to UTC)."""
    s = pd.to_datetime(pd.Series(times).reset_index(drop=True))
    if getattr(s.dt, "tz", None) is not None:
        s = s.dt.tz_convert("UTC").dt.tz_localize(None)
    return s.to_numpy("datetime64[ns]")


def end_trim_window(df_ds: pd.DataFrame, trim_m: float, min_speed_mps: float) -> dict | None:
    """Time window ``[t_lo, t_hi]`` that drops the first and last ``trim_m`` of a recording.

    ``df_ds`` is the down-scan channel (``datetime``, ``latitude``, ``longitude`` and,
    if present, ``gps_speed``). Distance is horizontal path length along the moving data
    points, from the first moving one. Returns ``None`` when the trim is off
    (``trim_m <= 0``), the inputs are missing, or the recording spans no more than
    ``2 * trim_m`` (kept whole, as the down-scan stage did before).

    The returned dict carries ``start_offset_m``: the moving distance from the first
    moving data point of the recording to the first moving data point kept. The
    down-scan stage adds it back so its distance axis (and every operator crop or
    exclude band written on that axis) is unchanged by the cut.
    """
    if trim_m is None or trim_m <= 0 or df_ds is None or len(df_ds) < 2:
        return None
    if not {"datetime", "latitude", "longitude"} <= set(df_ds.columns):
        return None
    df = df_ds.sort_values("datetime")
    if min_speed_mps and min_speed_mps > 0 and "gps_speed" in df.columns:
        moving = df["gps_speed"].to_numpy(float) > min_speed_mps
        if int(moving.sum()) >= 2:
            df = df.loc[moving]
    lat = df["latitude"].to_numpy(float)
    lon = df["longitude"].to_numpy(float)
    d = path_distance(lat, lon, ref_lat=float(lat[0]), ref_lon=float(lon[0]))
    d = d - d[0]
    span = float(d[-1])
    if span <= 2 * trim_m:
        return None
    t = _utc_ns(df["datetime"])
    keep = (d >= trim_m) & (d <= span - trim_m)
    if int(keep.sum()) < 2:
        return None
    i_lo = int(np.argmax(keep))
    i_hi = len(keep) - 1 - int(np.argmax(keep[::-1]))
    return {
        "trim_m": float(trim_m),
        "min_speed_mps": float(min_speed_mps or 0.0),
        "t_lo": str(pd.Timestamp(t[i_lo])),            # naive UTC
        "t_hi": str(pd.Timestamp(t[i_hi])),
        "start_offset_m": float(d[i_lo]),
        "moving_span_m": span,
    }


def in_window(times, window: dict | None) -> np.ndarray:
    """Boolean mask: which timestamps fall inside ``window`` (all True when it is None)."""
    t = _utc_ns(times)
    if window is None:
        return np.ones(len(t), dtype=bool)
    lo = pd.Timestamp(window["t_lo"]).to_datetime64()
    hi = pd.Timestamp(window["t_hi"]).to_datetime64()
    return (t >= lo) & (t <= hi)


def shared_keep_mask(df: pd.DataFrame, spec: dict | None) -> np.ndarray:
    """Which rows of one channel survive the shared preprocessing ``spec``.

    ``spec`` is ingest's ``metadata["shared_preprocessing"]``: ``{"end_trim": window or
    None, "min_speed_mps": float}``. A row is kept when it lies inside the end-trim window
    AND was recorded faster than ``min_speed_mps`` (when the channel has ``gps_speed``).
    If the speed rule would leave fewer than 2 rows it is skipped, as the down-scan stage
    always did. ``None`` keeps everything.
    """
    if spec is None:
        return np.ones(len(df), dtype=bool)
    keep = in_window(df["datetime"], spec.get("end_trim"))
    v = float(spec.get("min_speed_mps") or 0.0)
    if v > 0 and "gps_speed" in df.columns:
        moving = df["gps_speed"].to_numpy(float) > v
        if int((keep & moving).sum()) >= 2:
            keep &= moving
    return keep
