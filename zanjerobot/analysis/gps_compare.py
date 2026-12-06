"""Compare the RTK-capable GPS track logged by the flight controller in a
``.BIN`` dataflash log (e.g. a Here4 on a Cube) against the Lowrance sonar's own
GPS track from a ``.sl3`` file. The vessel need not be under autopilot control —
the ``.BIN`` is simply where the Here4 receiver's fixes are recorded.

The Here4 and the Lowrance receiver are *independent* receivers on the same
vessel, so at any instant they should report (nearly) the same position.
The point of this module is to quantify how much they disagree, and whether that
disagreement shrinks while the autopilot has an RTK fix versus a plain DGPS fix.

Typical use::

    from zanjerobot.analysis import gps_compare as gc

    bin_df = gc.read_bin_gps("flight.BIN")
    sl3_df = gc.read_sl3_gps("sonar.sl3")            # slow: parses the whole file
    matched = gc.match_tracks(bin_df, sl3_df)
    print(gc.summarize(matched))

or, end to end, via :func:`compare_files` / :func:`run_comparison`.

All timestamps are UNIX epoch seconds in UTC. The BIN log stores GPS time as a
GPS week number + milliseconds-of-week, converted here with a fixed leap-second
offset. sonarlight derives its ``datetime`` from the Lowrance hardware clock,
which is already UTC epoch based, so the two align directly.
"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd

from zanjerobot.core.geometry import EARTH_RADIUS_M, to_local_enu

logger = logging.getLogger(__name__)

# GPS epoch (1980-01-06 00:00:00 UTC) expressed as a UNIX timestamp.
GPS_EPOCH_UNIX = 315964800
# GPS-UTC leap-second offset. 18 s has held since 2017-01-01 and is current
# through at least 2026 (no leap second has been inserted since).
DEFAULT_LEAP_SECONDS = 18
SECONDS_PER_WEEK = 604800

# ArduPilot AP_GPS fix-status codes (the ``Status`` field of the GPS message).
FIX_LABELS = {
    0: "no_gps",
    1: "no_fix",
    2: "2d",
    3: "3d",
    4: "dgps",
    5: "rtk_float",
    6: "rtk_fixed",
}
# Codes we treat as "RTK" when bucketing results.
RTK_STATUSES = (5, 6)


# --------------------------------------------------------------------------- #
# Geometry helpers
# --------------------------------------------------------------------------- #
def haversine_m(lat1, lon1, lat2, lon2):
    """Great-circle distance in metres between two points (scalars or arrays)."""
    lat1, lon1, lat2, lon2 = map(np.asarray, (lat1, lon1, lat2, lon2))
    p1, p2 = np.radians(lat1), np.radians(lat2)
    dphi = np.radians(lat2 - lat1)
    dlmb = np.radians(lon2 - lon1)
    a = np.sin(dphi / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dlmb / 2) ** 2
    return 2 * EARTH_RADIUS_M * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))


def to_local_meters(lat, lon, lat0, lon0):
    """Equirectangular projection to local east/north metres about (lat0, lon0).

    Accurate to well under a metre over the ~km extent of a canal survey, which
    is plenty for plotting track overlays.
    """
    return to_local_enu(lat, lon, lat0, lon0)


def fix_label(status):
    """Human-readable label for an ArduPilot GPS ``Status`` code."""
    return FIX_LABELS.get(int(status), f"status_{int(status)}")


# --------------------------------------------------------------------------- #
# Readers
# --------------------------------------------------------------------------- #
def read_bin_gps(path, instance=0, leap_seconds=DEFAULT_LEAP_SECONDS,
                 min_status=2):
    """Parse GPS messages from an ArduPilot ``.BIN`` dataflash log.

    Returns a DataFrame sorted by time with columns:
    ``utc, lat, lon, status, fix, nsats, hdop, spd, hacc``.

    ``hacc`` is the receiver's *self-reported* horizontal accuracy estimate,
    taken from the paired ``GPA`` message (NaN if the log has no GPA records).
    Note this is the GPS's own filter/DOP-derived estimate, not an independent
    ground-truth measurement.

    Only messages with ``Status >= min_status`` (a usable fix) are kept.
    ``instance`` selects the GPS unit (``I`` field) for multi-GPS logs.
    """
    from pymavlink import mavutil

    conn = mavutil.mavlink_connection(str(path))
    rows = []
    gpa_rows = []  # (timeus, hacc) from the GPA message, joined by boot time
    while True:
        msg = conn.recv_match(type=["GPS", "GPA"], blocking=False)
        if msg is None:
            break
        d = msg.to_dict()
        if d.get("I", 0) != instance:
            continue
        if msg.get_type() == "GPA":
            gpa_rows.append((d["TimeUS"], d.get("HAcc", np.nan)))
            continue
        if d["Status"] < min_status:
            continue
        utc = (GPS_EPOCH_UNIX + d["GWk"] * SECONDS_PER_WEEK
               + d["GMS"] / 1000.0 - leap_seconds)
        rows.append((d["TimeUS"], utc, d["Lat"], d["Lng"], d["Status"],
                     d.get("NSats", np.nan), d.get("HDop", np.nan),
                     d.get("Spd", np.nan)))
    df = pd.DataFrame(
        rows,
        columns=["timeus", "utc", "lat", "lon", "status", "nsats", "hdop", "spd"],
    )
    # Join the GPA horizontal-accuracy estimate onto each GPS fix by boot time
    # (TimeUS); GPS and GPA are emitted as a pair per instance.
    if gpa_rows:
        gpa = pd.DataFrame(gpa_rows, columns=["timeus", "hacc"]).sort_values("timeus")
        df = df.sort_values("timeus")
        df = pd.merge_asof(df, gpa, on="timeus", direction="nearest",
                           tolerance=500_000)  # 0.5 s
    else:
        df["hacc"] = np.nan
    df = df.drop(columns="timeus").sort_values("utc").reset_index(drop=True)
    df["fix"] = df["status"].map(fix_label)
    logger.info("read_bin_gps(%s): %d fixes, statuses=%s, HAcc median=%.3fm",
                Path(path).name, len(df),
                df["fix"].value_counts().to_dict(),
                float(df["hacc"].median()) if df["hacc"].notna().any() else float("nan"))
    return df


def read_sl3_gps(path, channel="primary", augment_coords=False):
    """Extract the GPS track from a Lowrance ``.sl3`` file via sonarlight.

    Returns a DataFrame sorted by time with columns ``utc, lat, lon, spd``.
    NOTE: sonarlight loads the whole file (including raw sonar frames) into
    memory, so this is slow and RAM-hungry for multi-hundred-MB files. Cache
    the result if you need it more than once.
    """
    from sonarlight import Sonar

    sl = Sonar(str(path), clean=True, augment_coords=augment_coords)
    df = sl.df
    surveys = set(df["survey"].values)
    chan = channel if channel in surveys else (
        "primary" if "primary" in surveys
        else "downscan" if "downscan" in surveys
        else df["survey"].iloc[0])
    d = df[df["survey"] == chan][
        ["datetime", "latitude", "longitude", "gps_speed"]
    ].copy()
    # sonarlight datetime is UTC epoch based (pandas naive) -> unix seconds.
    d["utc"] = d["datetime"].astype("int64") / 1e9
    d = d.rename(columns={"latitude": "lat", "longitude": "lon",
                          "gps_speed": "spd"})
    d = d.dropna(subset=["lat", "lon"])
    d = d[(d["lat"] != 0) & (d["lon"] != 0)]
    d = d.sort_values("utc").reset_index(drop=True)
    logger.info("read_sl3_gps(%s): channel=%s, %d fixes",
                Path(path).name, chan, len(d))
    return d[["utc", "lat", "lon", "spd"]]


def load_track_csv(path):
    """Load a previously-cached track CSV (as written by :func:`save_track`)."""
    return pd.read_csv(path)


def save_track(df, path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    return Path(path)


# --------------------------------------------------------------------------- #
# Time alignment + matching
# --------------------------------------------------------------------------- #
def estimate_time_offset(bin_df, sl3_df, search=3.0, step=0.05):
    """Estimate a clock offset (seconds) to add to sl3 time to best match BIN.

    Sweeps candidate offsets in ``[-search, +search]`` and returns the one that
    minimises the median matched separation. A near-zero result confirms the
    two clocks agree; a large result flags a timing problem worth investigating
    before trusting the comparison.
    """
    offsets = np.arange(-search, search + step / 2, step)
    best_off, best_med = 0.0, np.inf
    for off in offsets:
        m = match_tracks(bin_df, sl3_df, time_offset=off, tolerance_s=0.5)
        if len(m) < 10:
            continue
        med = m["distance_m"].median()
        if med < best_med:
            best_med, best_off = med, off
    return float(best_off), float(best_med)


def match_tracks(bin_df, sl3_df, tolerance_s=0.5, time_offset=0.0):
    """Match each sl3 fix to the nearest-in-time BIN fix.

    ``time_offset`` is added to the sl3 timestamps before matching. Pairs whose
    time separation exceeds ``tolerance_s`` are dropped. Returns a DataFrame
    with the sl3 point, the matched BIN point, their time gap, the geodesic
    ``distance_m`` between them, and the BIN ``fix`` label / ``status``.
    """
    left = sl3_df.copy()
    left["utc_adj"] = left["utc"] + time_offset
    left = left.sort_values("utc_adj")
    right = bin_df.sort_values("utc")
    merged = pd.merge_asof(
        left, right,
        left_on="utc_adj", right_on="utc",
        direction="nearest", tolerance=tolerance_s,
        suffixes=("_sl3", "_bin"),
    )
    merged = merged.dropna(subset=["lat_bin", "lon_bin"])
    merged["dt_s"] = (merged["utc_adj"] - merged["utc_bin"]).abs()
    merged["distance_m"] = haversine_m(
        merged["lat_sl3"], merged["lon_sl3"],
        merged["lat_bin"], merged["lon_bin"],
    )
    merged["fix"] = merged["status"].map(fix_label)
    merged["is_rtk"] = merged["status"].isin(RTK_STATUSES)
    return merged.reset_index(drop=True)


# --------------------------------------------------------------------------- #
# Re-georeferencing: replace the Lowrance ping positions with the Here4 track
# --------------------------------------------------------------------------- #
def interp_here4(bin_df, times, max_gap_s=None):
    """Interpolate the Here4 track onto arbitrary ``times`` (UNIX-UTC seconds).

    Returns a dict of arrays (same length as ``times``): ``lat``, ``lon`` (linear
    interpolation along the .BIN track), ``status``/``hacc`` (from the nearest
    Here4 sample), and ``covered`` (bool — within the track's time span). Where
    ``covered`` is False (outside the log), lat/lon are NaN.

    ``max_gap_s``: when given, a time falling strictly inside an inter-fix gap
    wider than this is marked NOT covered. Without it, interpolation silently
    bridges log gaps with a straight line — a split log (part_1/part_2) or a
    logging dropout would fabricate positions across the gap (the 07-07 split
    log has a 26-min inter-part gap and a 44 s intra-part gap).
    """
    b = bin_df.sort_values("utc")
    bt = b["utc"].to_numpy()
    times = np.asarray(times, dtype=float)
    lat = np.interp(times, bt, b["lat"].to_numpy())
    lon = np.interp(times, bt, b["lon"].to_numpy())
    # Nearest sample for categorical fields.
    idx = np.clip(np.searchsorted(bt, times), 1, len(bt) - 1)
    left_closer = (times - bt[idx - 1]) <= (bt[idx] - times)
    nearest = np.where(left_closer, idx - 1, idx)
    covered = (times >= bt[0]) & (times <= bt[-1])
    if max_gap_s is not None and len(bt) > 1:
        gap = bt[idx] - bt[idx - 1]
        in_big_gap = (gap > max_gap_s) & (times > bt[idx - 1]) & (times < bt[idx])
        covered &= ~in_big_gap
    status = b["status"].to_numpy()[nearest]
    hacc = (b["hacc"].to_numpy()[nearest] if "hacc" in b
            else np.full(times.shape, np.nan))
    lat = np.where(covered, lat, np.nan)
    lon = np.where(covered, lon, np.nan)
    return {"lat": lat, "lon": lon, "status": status, "hacc": hacc,
            "covered": covered}


def regeoreference(sl3_df, bin_df, time_offset=0.0):
    """Replace each sonar ping's Lowrance position with the Here4 position at the
    same instant (linearly interpolated along the .BIN track).

    This is the operation that actually *uses* the RTK GPS: every ping keeps its
    sonar data but is repositioned onto the higher-accuracy Here4 track.

    Returns a DataFrame (one row per sl3 ping that falls within Here4 coverage)
    with columns ``utc, lat_lowrance, lon_lowrance, lat_here4, lon_here4,
    shift_m, status, fix, hacc``. ``shift_m`` is how far the ping moves (the
    positioning error being removed, ≈ the Lowrance error where Here4 is RTK).
    """
    t = sl3_df["utc"].to_numpy() + time_offset
    h = interp_here4(bin_df, t)
    cov = h["covered"]
    out = pd.DataFrame({
        "utc": sl3_df["utc"].to_numpy()[cov],
        "lat_lowrance": sl3_df["lat"].to_numpy()[cov],
        "lon_lowrance": sl3_df["lon"].to_numpy()[cov],
        "lat_here4": h["lat"][cov],
        "lon_here4": h["lon"][cov],
        "status": h["status"][cov],
        "hacc": h["hacc"][cov],
    })
    out["fix"] = out["status"].map(fix_label)
    out["shift_m"] = haversine_m(out["lat_lowrance"], out["lon_lowrance"],
                                 out["lat_here4"], out["lon_here4"])
    return out.reset_index(drop=True)


DEFAULT_MAX_GAP_S = 2.0   # widest inter-fix gap (s) interpolation may bridge


def apply_here4_positions(df, bin_df, time_offset=0.0,
                          lat_col="latitude", lon_col="longitude",
                          time_col="datetime", return_mask=False,
                          max_gap_s=DEFAULT_MAX_GAP_S):
    """Repoint a sonar DataFrame's positions onto the Here4 track, per ping.

    Every ping is repositioned onto the interpolated Here4 track. Pings the log
    does not cover (before the first or after the last .BIN fix, or inside an
    inter-fix gap wider than ``max_gap_s`` — a split-log seam or a logging
    dropout, where interpolation would fabricate a straight-line position) are
    **dropped** — there is no fallback to the Lowrance sonar GPS. Pass
    ``max_gap_s=None`` to disable the gap guard (legacy bridge-the-gap
    behavior). This is the pipeline-facing entry point.

    ``df`` must have ``lat_col``/``lon_col`` and a ``time_col`` that is either a
    datetime (UTC epoch based, as sonarlight produces) or UNIX-UTC seconds.
    Returns ``(new_df, info)`` where ``new_df`` is a copy holding only the covered
    pings with lat/lon replaced, plus provenance columns ``gps_fix`` and
    ``gps_hacc``; ``info`` summarises the swap. With ``return_mask=True`` a third
    value is returned: a boolean array over the *input* rows (``True`` = kept/covered),
    for subsetting a parallel array by the same mask.
    """
    df = df.copy()
    ts = df[time_col]
    if np.issubdtype(ts.dtype, np.datetime64):
        # Force to ns first: to_datetime may yield s/ms/us/ns resolution and a
        # bare .astype("int64") would then be in the wrong unit.
        t = ts.astype("datetime64[ns]").astype("int64").to_numpy() / 1e9
    else:
        t = ts.to_numpy(dtype=float)
    h = interp_here4(bin_df, t + time_offset, max_gap_s=max_gap_s)
    cov = h["covered"]

    orig_lat = df[lat_col].to_numpy(dtype=float)
    orig_lon = df[lon_col].to_numpy(dtype=float)
    shift = haversine_m(orig_lat, orig_lon, h["lat"], h["lon"])

    n_total = int(len(df))
    df[lat_col] = h["lat"]
    df[lon_col] = h["lon"]
    df["gps_fix"] = pd.Series(h["status"]).map(fix_label).to_numpy()
    df["gps_hacc"] = h["hacc"]
    # Keep only pings the Here4 track covers; drop the rest (no Lowrance fallback).
    df = df[cov].reset_index(drop=True)

    info = {
        "n_total": n_total,
        "n_here4": int(cov.sum()),
        "n_dropped_no_coverage": int((~cov).sum()),
        "here4_fraction": float(cov.mean()) if n_total else 0.0,
        "median_shift_m": float(np.nanmedian(shift[cov])) if cov.any() else 0.0,
        "fix_counts": pd.Series(h["status"][cov]).map(fix_label)
                        .value_counts().to_dict() if cov.any() else {},
    }
    if return_mask:
        return df, info, np.asarray(cov, dtype=bool)
    return df, info


# --------------------------------------------------------------------------- #
# Summary statistics
# --------------------------------------------------------------------------- #
def _stats_block(dist):
    dist = np.asarray(dist, dtype=float)
    return {
        "n": int(dist.size),
        "median_m": float(np.median(dist)) if dist.size else np.nan,
        "mean_m": float(np.mean(dist)) if dist.size else np.nan,
        "p95_m": float(np.percentile(dist, 95)) if dist.size else np.nan,
        "max_m": float(np.max(dist)) if dist.size else np.nan,
    }


def _hacc_median(sub):
    """Median of the Here4 self-reported horizontal accuracy for a subset."""
    if "hacc" not in sub or sub["hacc"].isna().all():
        return np.nan
    return float(sub["hacc"].median())


def summarize(matched):
    """Return a DataFrame of separation stats overall and per BIN fix class.

    ``median_m`` … ``max_m`` describe the measured BIN↔sl3 separation.
    ``here4_hacc_m`` is the median of the Here4's own reported horizontal
    accuracy for that group (self-reported, not ground truth).
    """
    def _row(name, sub):
        return {"group": name, **_stats_block(sub["distance_m"]),
                "here4_hacc_m": _hacc_median(sub)}

    rows = [_row("ALL", matched)]
    for fix, g in matched.groupby("fix"):
        rows.append(_row(fix, g))
    # RTK (float+fixed) vs DGPS roll-up
    if matched["is_rtk"].any():
        rows.append(_row("RTK(5+6)", matched[matched["is_rtk"]]))
    if (matched["status"] == 4).any():
        rows.append(_row("DGPS(4)", matched[matched["status"] == 4]))
    order = {"ALL": 0, "RTK(5+6)": 1, "DGPS(4)": 2}
    out = pd.DataFrame(rows)
    out["_o"] = out["group"].map(lambda g: order.get(g, 3))
    return out.sort_values(["_o", "group"]).drop(columns="_o").reset_index(drop=True)


# --------------------------------------------------------------------------- #
# Plotting
# --------------------------------------------------------------------------- #
_FIX_COLORS = {
    "rtk_fixed": "#1a9850",
    "rtk_float": "#91cf60",
    "dgps": "#fc8d59",
    "3d": "#d73027",
}


def _plot_origin(matched, origin):
    """Reference (lat0, lon0) for the local-metres projection.

    ``origin="start"`` puts (0,0) at the first fix (most intuitive — distance
    from launch); ``"centroid"`` uses the track mean (minimises projection
    error); a ``(lat, lon)`` tuple sets it explicitly.
    """
    if origin == "centroid":
        return matched["lat_bin"].mean(), matched["lon_bin"].mean()
    if origin == "start":
        first = matched.sort_values("utc_bin").iloc[0]
        return first["lat_bin"], first["lon_bin"]
    return origin  # (lat, lon)


def plot_comparison(matched, out_path, title="",
                    bin_label="BIN (.BIN GPS)", sl3_label="sl3 (Lowrance GPS)",
                    origin="start"):
    """Two-panel figure: track overlay (left) and separation vs time (right).

    ``origin`` sets the (0,0) of the East/North map — "start" (default),
    "centroid", or an explicit (lat, lon)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    lat0, lon0 = _plot_origin(matched, origin)
    be, bn = to_local_meters(matched["lat_bin"], matched["lon_bin"], lat0, lon0)
    se, sn = to_local_meters(matched["lat_sl3"], matched["lon_sl3"], lat0, lon0)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))

    ref = "start" if origin == "start" else "centroid"
    ax1.plot(be, bn, "-", color="#377eb8", lw=1.0, label=bin_label)
    ax1.plot(se, sn, "-", color="#e41a1c", lw=1.0, alpha=0.8, label=sl3_label)
    if origin == "start":
        ax1.plot(0, 0, "k*", ms=11, label="start", zorder=5)
    ax1.set_aspect("equal")
    ax1.set_xlabel(f"East of {ref} (m)")
    ax1.set_ylabel(f"North of {ref} (m)")
    ax1.set_title("Track overlay")
    ax1.legend(loc="best", fontsize=8)
    ax1.grid(True, alpha=0.3)

    t0 = matched["utc_bin"].min()
    for fix, g in matched.groupby("fix"):
        gt = (g["utc_bin"] - t0) / 60.0
        ax2.scatter(gt, g["distance_m"], s=6,
                    color=_FIX_COLORS.get(fix, "#888888"),
                    label=f"separation ({fix})")
    # Overlay the Here4's own reported horizontal accuracy (same metre axis).
    if "hacc" in matched and matched["hacc"].notna().any():
        order = matched.sort_values("utc_bin")
        ax2.plot((order["utc_bin"] - t0) / 60.0, order["hacc"], "-",
                 color="black", lw=1.2, alpha=0.85,
                 label="Here4 reported HAcc")
    ax2.set_xlabel("Time (min from start)")
    ax2.set_ylabel("metres")
    ax2.set_title("BIN–sl3 separation vs Here4 self-reported accuracy")
    ax2.legend(loc="best", fontsize=8)
    ax2.grid(True, alpha=0.3)

    if title:
        fig.suptitle(title, fontsize=13)
    fig.tight_layout()
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=130)
    plt.close(fig)
    return Path(out_path)


def plot_track_by_fix(matched, out_path, title="",
                      bin_label="BIN", sl3_label="sl3 (Lowrance GPS)",
                      origin="start"):
    """Map of the .BIN track coloured by fix quality, with the sl3 track drawn
    underneath. Shows *where* on the survey RTK was held vs DGPS. NOTE: at map
    scale the ~1 m BIN↔sl3 gap is not visible; use :func:`plot_separation_hist`
    to see the gap size. ``origin`` sets (0,0): "start", "centroid", or (lat, lon)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    lat0, lon0 = _plot_origin(matched, origin)
    se, sn = to_local_meters(matched["lat_sl3"], matched["lon_sl3"], lat0, lon0)

    fig, ax = plt.subplots(figsize=(11, 9))
    # sl3 track as a continuous grey reference line underneath.
    ax.plot(se, sn, "-", color="0.55", lw=2.2, alpha=0.9, zorder=1,
            label=sl3_label)
    # BIN points coloured by fix on top.
    for fix, g in matched.groupby("fix"):
        e, n = to_local_meters(g["lat_bin"], g["lon_bin"], lat0, lon0)
        ax.scatter(e, n, s=8, color=_FIX_COLORS.get(fix, "#888888"),
                   label=f"{bin_label} {fix}", zorder=2)
    if origin == "start":
        ax.plot(0, 0, "k*", ms=13, label="start", zorder=5)
    ref = "start" if origin == "start" else "centroid"
    ax.set_aspect("equal")
    ax.set_xlabel(f"East of {ref} (m)")
    ax.set_ylabel(f"North of {ref} (m)")
    ax.set_title(title or "BIN track by fix quality vs sl3")
    ax.legend(loc="best", fontsize=9)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=130)
    plt.close(fig)
    return Path(out_path)


# Best-fix-first ordering so legends/breakdowns read from most to least accurate.
_FIX_ORDER = ["rtk_fixed", "rtk_float", "dgps", "3d", "2d", "no_fix", "no_gps"]


def fix_fractions(bin_df):
    """Breakdown of a ``.BIN`` track by fix quality.

    Returns an ordered ``{fix: (count, percent)}`` dict (best fix first), e.g.
    ``{"dgps": (2576, 62.2), "3d": (1565, 37.8)}``. Percentages are of all rows
    in ``bin_df``.
    """
    counts = bin_df["fix"].value_counts()
    total = int(counts.sum())
    ordered = [f for f in _FIX_ORDER if f in counts.index]
    ordered += [f for f in counts.index if f not in _FIX_ORDER]  # unknown labels last
    return {f: (int(counts[f]), 100.0 * counts[f] / total) for f in ordered}


def plot_bin_fix_map(bin_df, out_path, title="", origin="start"):
    """Map of a Here4 ``.BIN`` track coloured by fix quality (standalone: no sl3).

    Same look as :func:`plot_track_by_fix` but driven by the ``.BIN`` alone, so
    it shows *every* fix (not just those matched to an sl3 ping) and needs no
    comparison. The legend annotates each fix type with its share of the track.
    ``origin`` sets (0,0): "start", "centroid", or a ``(lat, lon)`` tuple."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    if origin == "centroid":
        lat0, lon0 = bin_df["lat"].mean(), bin_df["lon"].mean()
    elif origin == "start":
        first = bin_df.sort_values("utc").iloc[0]
        lat0, lon0 = first["lat"], first["lon"]
    else:
        lat0, lon0 = origin  # (lat, lon)
    e_all, n_all = to_local_meters(bin_df["lat"], bin_df["lon"], lat0, lon0)

    fig, ax = plt.subplots(figsize=(11, 9))
    # Faint continuous line (time order) so the path reads as a track.
    ax.plot(e_all, n_all, "-", color="0.75", lw=1.0, alpha=0.8, zorder=1)
    # Points coloured by fix, best fix first so the legend is ordered.
    frac = fix_fractions(bin_df)
    for fix in frac:
        g = bin_df[bin_df["fix"] == fix]
        e, n = to_local_meters(g["lat"], g["lon"], lat0, lon0)
        n_pts, pct = frac[fix]
        ax.scatter(e, n, s=8, color=_FIX_COLORS.get(fix, "#888888"),
                   label=f"{fix} — {pct:.0f}% (n={n_pts})", zorder=2)
    if origin == "start":
        ax.plot(0, 0, "k*", ms=13, label="start", zorder=5)
    ref = "start" if origin == "start" else "centroid"
    ax.set_aspect("equal")
    ax.set_xlabel(f"East of {ref} (m)")
    ax.set_ylabel(f"North of {ref} (m)")
    ax.set_title(title or "Here4 track by GPS connection quality")
    ax.legend(loc="best", fontsize=9)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=130)
    plt.close(fig)
    return Path(out_path)


def plot_gps_time_series(bin_df, sl3_df, out_path, title="",
                         bin_label="BIN (.BIN GPS)", sl3_label="sl3 (Lowrance GPS)"):
    """Overlay the two GPS tracks against absolute UTC time.

    Two stacked panels share an x-axis of wall-clock UTC time: the top plots
    longitude, the bottom latitude. Because both receivers are on the same
    vessel, if their satellite-derived timestamps are accurate the two
    longitude(t) and latitude(t) traces should sit on top of each other. A
    constant horizontal (time) shift between the traces would reveal a clock
    offset between the .BIN and the .sl3.

    ``bin_df`` / ``sl3_df`` are as returned by :func:`read_bin_gps` /
    :func:`read_sl3_gps` (need only ``utc``, ``lat``, ``lon`` columns).
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.dates as mdates

    bt = pd.to_datetime(bin_df["utc"], unit="s", utc=True)
    st = pd.to_datetime(sl3_df["utc"], unit="s", utc=True)

    fig, (ax_lon, ax_lat) = plt.subplots(2, 1, figsize=(14, 9), sharex=True)

    for ax, col, name in ((ax_lon, "lon", "Longitude (°)"),
                          (ax_lat, "lat", "Latitude (°)")):
        ax.plot(bt, bin_df[col], "-", color="#377eb8", lw=1.0, marker=".",
                ms=3, label=f"{bin_label} (n={len(bin_df)})")
        ax.plot(st, sl3_df[col], "-", color="#e41a1c", lw=1.0, marker=".",
                ms=3, alpha=0.8, label=f"{sl3_label} (n={len(sl3_df)})")
        ax.set_ylabel(name)
        ax.legend(loc="best", fontsize=9)
        ax.grid(True, alpha=0.3)

    ax_lon.set_title("Longitude vs time")
    ax_lat.set_title("Latitude vs time")
    ax_lat.set_xlabel("UTC time")
    ax_lat.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M:%S", tz=None))
    fig.autofmt_xdate()

    if title:
        fig.suptitle(title, fontsize=13)
    fig.tight_layout()
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=130)
    plt.close(fig)
    return Path(out_path)


def plot_gps_time_series_files(bin_paths, sl3_path, out_path, label="gps",
                               instance=0, channel="primary", **kwargs):
    """Load one or more .BIN logs + one .sl3 file and plot lon/lat vs UTC time.

    ``bin_paths`` may be a single path or a list (a split log, concatenated by
    time). Returns the saved figure path. See :func:`plot_gps_time_series`."""
    if isinstance(bin_paths, (str, Path)):
        bin_paths = [bin_paths]
    bin_df = pd.concat(
        [read_bin_gps(p, instance=instance) for p in bin_paths],
        ignore_index=True,
    ).sort_values("utc").reset_index(drop=True)
    sl3_df = read_sl3_gps(sl3_path, channel=channel)
    return plot_gps_time_series(bin_df, sl3_df, out_path, title=label, **kwargs)


def plot_separation_hist(matched, out_path, title=""):
    """Distribution of BIN↔sl3 separation, RTK vs DGPS: overlaid histogram
    (left) and CDF (right). This is the plot that actually answers 'does RTK
    tighten the agreement with the Lowrance track?'."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rtk = matched.loc[matched["is_rtk"], "distance_m"].to_numpy()
    dgps = matched.loc[matched["status"] == 4, "distance_m"].to_numpy()

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.5))
    hi = np.percentile(matched["distance_m"], 99)
    bins = np.linspace(0, hi, 50)
    for arr, lab, c in [(dgps, "DGPS", "#fc8d59"), (rtk, "RTK", "#1a9850")]:
        if arr.size:
            ax1.hist(arr, bins=bins, density=True, histtype="stepfilled",
                     alpha=0.45, color=c,
                     label=f"{lab} (n={arr.size}, med={np.median(arr):.2f} m)")
            ax1.axvline(np.median(arr), color=c, ls="--", lw=1.5)
    ax1.set_xlabel("BIN–sl3 separation (m)")
    ax1.set_ylabel("density")
    ax1.set_title("Separation distribution")
    ax1.legend(fontsize=9)
    ax1.grid(True, alpha=0.3)

    for arr, lab, c in [(dgps, "DGPS", "#fc8d59"), (rtk, "RTK", "#1a9850")]:
        if arr.size:
            s = np.sort(arr)
            ax2.plot(s, np.linspace(0, 1, s.size), color=c, lw=2, label=lab)
    ax2.set_xlabel("BIN–sl3 separation (m)")
    ax2.set_ylabel("cumulative fraction")
    ax2.set_title("Separation CDF")
    ax2.set_xlim(0, hi)
    ax2.legend(fontsize=9)
    ax2.grid(True, alpha=0.3)

    if title:
        fig.suptitle(title, fontsize=13)
    fig.tight_layout()
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=130)
    plt.close(fig)
    return Path(out_path)


def plot_regeoreference(regeo, out_path, title="", window_s=30.0):
    """Before/after of re-georeferencing the sonar off the Here4 track.

    Left: the full Lowrance ping track (grey) with a box marking the zoom.
    Right: a defect-scale zoom showing, per ping, an arrow from its original
    Lowrance position to its corrected Here4 position (true length, coloured by
    Here4 fix). The arrows are the positioning error being removed.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle

    # Pick a zoom window: centred in the RTK-fixed stretch if there is one
    # (that's where the correction is truth-grade), else the middle of the run.
    rtkf = regeo[regeo["status"] == 6]
    center = (rtkf["utc"].median() if len(rtkf)
              else regeo["utc"].median())
    w = regeo[(regeo["utc"] >= center - window_s / 2)
              & (regeo["utc"] <= center + window_s / 2)]
    if len(w) < 2:
        w = regeo

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 7))

    # --- overview (Lowrance track), origin = start ---
    lat0, lon0 = regeo["lat_lowrance"].iloc[0], regeo["lon_lowrance"].iloc[0]
    e, n = to_local_meters(regeo["lat_lowrance"], regeo["lon_lowrance"], lat0, lon0)
    ax1.plot(e, n, "-", color="0.6", lw=1.5, label="Lowrance ping track")
    we, wn = to_local_meters(w["lat_lowrance"], w["lon_lowrance"], lat0, lon0)
    pad = 8.0
    rect = Rectangle((we.min() - pad, wn.min() - pad),
                     (we.max() - we.min()) + 2 * pad,
                     (wn.max() - wn.min()) + 2 * pad,
                     fill=False, edgecolor="red", lw=1.5)
    ax1.add_patch(rect)
    ax1.plot(0, 0, "k*", ms=12, label="start")
    ax1.set_aspect("equal")
    ax1.set_xlabel("East of start (m)")
    ax1.set_ylabel("North of start (m)")
    ax1.set_title("Overview — red box = zoom at right")
    ax1.legend(fontsize=8, loc="best")
    ax1.grid(True, alpha=0.3)

    # --- defect-scale zoom: before (Lowrance) vs after (Here4) ping tracks ---
    w = w.sort_values("utc")
    clat = w["lat_lowrance"].mean()
    clon = w["lon_lowrance"].mean()
    le, ln = to_local_meters(w["lat_lowrance"], w["lon_lowrance"], clat, clon)
    he, hn = to_local_meters(w["lat_here4"], w["lon_here4"], clat, clon)
    le, ln, he, hn = map(np.asarray, (le, ln, he, hn))
    # Polylines in ping order: the Lowrance track "staircases" because its GPS
    # updates ~1 Hz (many pings share one stale fix); the Here4 is smooth.
    ax2.plot(le, ln, "-o", color="0.55", ms=3, lw=1.2,
             label="Lowrance ping positions (before)")
    ax2.plot(he, hn, "-o", color="black", ms=2.5, lw=1.2,
             label="Here4 ping positions (after)")
    # Subsampled correction arrows so the shift is visible without a dense fan.
    step = max(1, len(w) // 25)
    ax2.quiver(le[::step], ln[::step], (he - le)[::step], (hn - ln)[::step],
               angles="xy", scale_units="xy", scale=1.0,
               color="#1a9850", width=0.005, alpha=0.9,
               label="correction (every %dth ping)" % step)
    ax2.set_aspect("equal")
    ax2.set_xlabel("East (m)")
    ax2.set_ylabel("North (m)")
    med = w["shift_m"].median()
    fixname = w["fix"].mode().iloc[0] if len(w) else "?"
    ax2.set_title(f"Per-ping correction — median shift {med:.2f} m, "
                  f"Here4 fix={fixname} ({window_s:.0f} s window)")
    ax2.legend(fontsize=8, loc="best")
    ax2.grid(True, alpha=0.3)

    if title:
        fig.suptitle(title, fontsize=13)
    fig.tight_layout()
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=130)
    plt.close(fig)
    return Path(out_path)


# --------------------------------------------------------------------------- #
# End-to-end drivers
# --------------------------------------------------------------------------- #
def compare_dataframes(bin_df, sl3_df, out_dir, label, tolerance_s=0.5,
                       check_offset=True, bin_label="BIN (.BIN GPS)",
                       sl3_label="sl3 (Lowrance GPS)"):
    """Match two already-loaded tracks, write plot + stats, return a summary."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    time_offset = 0.0
    offset_info = None
    if check_offset:
        off, med = estimate_time_offset(bin_df, sl3_df)
        offset_info = {"best_offset_s": off, "median_at_best_m": med}
        # Only apply a correction if the clocks are grossly out of sync; small
        # sub-second offsets are just matching noise and are left alone.
        if abs(off) > 1.0:
            logger.warning("%s: applying clock offset %.2fs (median %.2fm)",
                           label, off, med)
            time_offset = off

    matched = match_tracks(bin_df, sl3_df, tolerance_s=tolerance_s,
                           time_offset=time_offset)
    summary = summarize(matched)
    plot_path = plot_comparison(matched, out_dir / f"{label}_gps_compare.png",
                                title=label, bin_label=bin_label,
                                sl3_label=sl3_label)
    map_path = plot_track_by_fix(
        matched, out_dir / f"{label}_map_by_fix.png",
        title=f"{label}: {bin_label} track by fix quality vs sl3",
        bin_label=bin_label, sl3_label=sl3_label)
    # The RTK-vs-DGPS distribution plot is only meaningful when both are present.
    hist_path = None
    has_rtk = bool(matched["is_rtk"].any())
    has_dgps = bool((matched["status"] == 4).any())
    if has_rtk and has_dgps:
        hist_path = plot_separation_hist(
            matched, out_dir / f"{label}_separation_hist.png",
            title=f"{label}: BIN–sl3 separation, RTK vs DGPS")

    matched_path = out_dir / f"{label}_matched.csv"
    out_cols = ["utc_bin", "dt_s", "distance_m", "fix", "status",
                "lat_sl3", "lon_sl3", "lat_bin", "lon_bin"]
    if "hacc" in matched:
        out_cols.append("hacc")
    matched[out_cols].to_csv(matched_path, index=False)
    summary_path = out_dir / f"{label}_summary.csv"
    summary.to_csv(summary_path, index=False)

    # Re-georeference: move every sonar ping onto the Here4 track (the payoff of
    # having the RTK GPS) and show the before/after correction.
    regeo = regeoreference(sl3_df, bin_df, time_offset=time_offset)
    regeo_csv = out_dir / f"{label}_regeoreferenced.csv"
    regeo.to_csv(regeo_csv, index=False)
    regeo_plot = plot_regeoreference(
        regeo, out_dir / f"{label}_regeoreference.png",
        title=f"{label}: re-georeferencing sonar pings off the {bin_label} track")

    return {
        "label": label,
        "n_matched": len(matched),
        "summary": summary,
        "offset_info": offset_info,
        "regeoreference_shift_median_m": float(regeo["shift_m"].median()),
        "plot": plot_path,
        "map_by_fix": map_path,
        "separation_hist": hist_path,
        "regeoreference_plot": regeo_plot,
        "matched_csv": matched_path,
        "summary_csv": summary_path,
        "regeoreference_csv": regeo_csv,
    }


def compare_files(bin_paths, sl3_path, out_dir, label, instance=0,
                  channel="primary", **kwargs):
    """Load one or more BIN logs + one sl3 file and compare. See
    :func:`compare_dataframes`. ``bin_paths`` may be a single path or a list
    (e.g. a log split into part_1 / part_2), concatenated by time."""
    if isinstance(bin_paths, (str, Path)):
        bin_paths = [bin_paths]
    bin_df = pd.concat(
        [read_bin_gps(p, instance=instance) for p in bin_paths],
        ignore_index=True,
    ).sort_values("utc").reset_index(drop=True)
    sl3_df = read_sl3_gps(sl3_path, channel=channel)
    return compare_dataframes(bin_df, sl3_df, out_dir, label, **kwargs)
