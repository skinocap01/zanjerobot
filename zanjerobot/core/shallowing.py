"""Localized shallowing zone detector (spec 2026-07-14, §5h–§5k).

Coherent localized shallowing on the depth residual, depth-independent: a deposit
raises the bed → smaller water depth → NEGATIVE residual. A zone is a contiguous
stretch shallower than -threshold_m spanning at least min_length_m (the coherence
spike-rejection). The section then reports what FRACTION of its 10 m windows overlap a
zone — there is no clean/dirty verdict.

Since 2026-09-23 the residual the stage passes in is measured from the reference bed
(``signal.bed_envelope``, the deepest reading in a sliding window), so it is <= 0
everywhere. The deepening layer (2026-09-11) was retired the same day: nothing is
deeper than that bed. Pure functions, no I/O.
"""

import numpy as np


def _interior_bounds(distance, edge_trim_m):
    """The [lo, hi] survey extent after trimming edge_trim_m off each end.

    Launch and recovery happen at the survey ends, where the transducer reads the
    canal wall / hull as a large spurious shallowing. Trimming both ends removes those
    artifacts before detection. Returns the full extent unchanged when edge_trim_m <= 0
    or the survey is too short to trim (span <= 2*edge_trim_m).
    """
    distance = np.asarray(distance, dtype=float)
    if distance.size == 0:
        return 0.0, 0.0
    d0, d1 = float(distance[0]), float(distance[-1])
    if edge_trim_m <= 0 or (d1 - d0) <= 2 * edge_trim_m:
        return d0, d1
    return d0 + edge_trim_m, d1 - edge_trim_m


def _contiguous_zones(mask, distance, min_length):
    """Contiguous True regions of `mask` spanning at least `min_length` meters.

    Returns a list of (start_distance_m, end_distance_m) tuples.
    """
    mask     = np.asarray(mask, dtype=bool)
    distance = np.asarray(distance, dtype=float)
    if mask.size == 0:
        return []

    changes = np.diff(mask.astype(int))
    starts  = np.where(changes == 1)[0] + 1
    ends    = np.where(changes == -1)[0] + 1
    if mask[0]:
        starts = np.concatenate([[0], starts])
    if mask[-1]:
        ends = np.concatenate([ends, [len(mask)]])

    zones = []
    for s, e in zip(starts, ends):
        d_start = distance[s]
        d_end   = distance[min(e, len(distance) - 1)]
        if (d_end - d_start) >= min_length:
            zones.append((float(d_start), float(d_end)))
    return zones


def detect_shallowing_zones(distance, depth_bp, *, threshold_m=0.05, min_length_m=0.5,
                            edge_trim_m=0.0):
    """Coherent shallowing zones on the depth residual.

    A deposit raises the bed → smaller water depth → NEGATIVE residual, so the
    shallowing mask is (depth_bp < -threshold_m). The min-length contiguity check is the
    coherence spike-rejection. NaN (no reading) never clears the threshold.

    edge_trim_m drops zones lying entirely within edge_trim_m of either survey end
    (launch/recovery wall artifacts); a zone extending into the interior is kept.

    Each zone dict (all meters; matches the existing zone schema so downstream
    severity/geojson/map/CLI keep working):
        start_distance_m, end_distance_m, length_m,
        max_offset_m  (abs(min(depth_bp)) in the zone = peak shallowing),
        mean_offset_m (abs(mean(depth_bp)) in the zone),
        direction = "shallowing".
    """
    distance = np.asarray(distance, dtype=float)
    depth_bp = np.asarray(depth_bp, dtype=float)
    mask = depth_bp < -threshold_m

    lo, hi = _interior_bounds(distance, edge_trim_m)
    zones = []
    for start_d, end_d in _contiguous_zones(mask, distance, min_length_m):
        if end_d < lo or start_d > hi:      # entirely inside a trimmed edge → artifact
            continue
        seg = depth_bp[(distance >= start_d) & (distance <= end_d) & mask]
        zones.append({
            "start_distance_m": float(start_d),
            "end_distance_m":   float(end_d),
            "length_m":         float(end_d - start_d),
            "max_offset_m":     float(abs(np.min(seg))),
            "mean_offset_m":    float(abs(np.mean(seg))),
            "direction":        "shallowing",
        })
    return zones


def classify_section(zones, distance, *, window_m=10.0,
                     edge_trim_m=0.0, valid_mask=None):
    """How much of the section the shallowing zones cover — no clean/dirty call.

    The binary verdict was dropped 2026-09-02. The corpus labels are ADMINISTRATIVE
    (a survey is "dirty" because it is scheduled for cleaning, not because sediment
    was measured), so they cannot validate a classifier; and the cutoff never
    separated honestly — at the old 25 m window the classes overlapped and
    newsite_reach1_0707 was reported DIRTY. Report the fraction; the operator triages.

    Tiles the interior [distance[0]+edge_trim_m, distance[-1]-edge_trim_m] into
    non-overlapping window_m windows starting at the interior origin (the final window
    may be shorter). A window is FLAGGED when any zone overlaps it, on a half-open test
    (zone.start < window.end and zone.end > window.start) — so a zone ending exactly on
    a window edge does not flag the next window. edge_trim_m keeps the window tiling and
    the zones_per_100m length consistent with the same edge trimming used at detection.

    zones_per_100m is length-normalized and reported for context only, and does NOT
    correct the ping-density confound (spec §5k).
    """
    distance = np.asarray(distance, dtype=float)
    lo, hi = _interior_bounds(distance, edge_trim_m)
    total_length_m = hi - lo

    window_starts = np.arange(lo, hi, window_m) if hi > lo else np.array([lo])

    # Drop windows whose track is entirely interpolated bridge filler (an
    # --exclude-distance seam or a GPS dropout) so they neither dilute nor pad the
    # window count. total_length_m is likewise reduced to the real surveyed length.
    if valid_mask is not None:
        vm = np.asarray(valid_mask, dtype=bool)
        real = []
        bridged_len = 0.0
        for start in window_starts:
            start = float(start)
            end = min(start + window_m, hi)
            in_win = (distance >= start) & (distance < end)
            if in_win.any() and not vm[in_win].any():
                bridged_len += end - start
            else:
                real.append(start)
        window_starts = np.array(real) if real else window_starts
        total_length_m = max(0.0, total_length_m - bridged_len)

    flagged_windows = []
    for start in window_starts:
        start = float(start)
        end = min(start + window_m, hi)
        n_overlap = sum(
            1 for z in zones
            if z["start_distance_m"] < end and z["end_distance_m"] > start
        )
        if n_overlap:
            flagged_windows.append({"start_m": start, "end_m": float(end), "n_zones": int(n_overlap)})

    n_windows = int(len(window_starts))
    n_flagged = len(flagged_windows)
    flagged_fraction = (n_flagged / n_windows) if n_windows else 0.0
    zones_per_100m = (len(zones) / total_length_m * 100.0) if total_length_m > 0 else 0.0

    return {
        "flagged_fraction": float(flagged_fraction),
        "n_flagged_windows": int(n_flagged),
        "n_windows": n_windows,
        "window_m": float(window_m),
        "zones_per_100m": float(zones_per_100m),
        "total_length_m": float(total_length_m),
        "flagged_windows": flagged_windows,
    }
