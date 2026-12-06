import warnings

import numpy as np
from scipy.ndimage import maximum_filter1d
from scipy.signal import butter, filtfilt


def clean_depth(
    depth: np.ndarray,
    spike_factor: float = 4.0,
    min_depth: float = 0.1,
    deep_window: int = 201,
    deep_k: float = 4.0,
    deep_floor_m: float = 0.30,
    return_mask: bool = False,
) -> "np.ndarray | tuple[np.ndarray, np.ndarray]":
    """Remove depth artifacts and interpolate over them.

    With ``return_mask=True`` the result is ``(cleaned, bad)``, where ``bad`` marks every
    sample that was replaced. Those samples are NOT readings: each run of them is a
    straight line drawn between the good sample before it and the good sample after it
    (see ``filled_span_mask``, which carries that onto the uniform grid).

    Three rules, then one interpolation:

    1. **Absurd values** (global backstop, unchanged): ``depth > spike_factor * median``
       or ``depth < min_depth`` — lost lock and startup/dropout noise.
    2. **Local deep-side outliers** (added 2026-09-03): a one-sided Hampel test against a
       rolling median. ``depth - rolling_median > max(deep_k * 1.4826 * rolling_MAD,
       deep_floor_m)``.
    3. Non-finite input.

    **Why rule 2 exists.** Rule 1 is global and relative, so it switches itself off as the
    canal deepens: measured 2026-08-21 it removed 322 pings on a 0.41 m-deep survey but
    **zero** on the 0.80 m and 0.95 m ones — which are precisely the runs carrying +164 cm
    and +125 cm false-deep excursions (second bottom return, lost lock on soft mud, or
    aeration). Those are sustained plateaus, median 22 pings and up to 66, not single-sample
    spikes, so a median-filter despiker misses them too.

    This was long believed harmless, because the shallowing detector reads only the
    NEGATIVE side of the bandpass residual behind a 0.5 m coherence gate. Measured
    2026-09-03, it is not: the filter rings off a missed plateau and the negative lobe can
    clear both the threshold and the length gate. Enabling this rule removed
    mesa_FullSpd1's ONLY zone — 3.22% -> 0.00% of canal affected, a *clean* survey that had
    been reading above three of the four scheduled-for-cleaning runs. Corpus-wide that is
    the only zone it changes; the other ten runs are bit-identical, which is the intended
    behaviour for a guard rather than a filter.

    **ASYMMETRIC by design.** Only DEEP excursions are rejected. A deposit raises the bed,
    which reads as a SHALLOW excursion — that is the signal the detector exists to find, so
    a symmetric outlier filter would delete it. ``deep_floor_m`` additionally keeps the test
    from biting on a quiet bed where the local MAD collapses toward zero.

    The reference bed (``bed_envelope``, 2026-09-23) is the deepest reading in a sliding
    window, so it leans on this rule: a false-deep reading that survives here becomes the
    bed for a whole window and makes the ordinary bed around it read as shallowing.

    ``deep_window`` is in PINGS, not metres: ``clean_depth`` runs before
    ``resample_uniform``, and the artifact itself is a run of pings during which the bottom
    tracker was wrong. It must be several times the longest artifact so the rolling median
    stays dominated by good data — 201 against a 66-ping worst case is ~33% contamination,
    inside the median's 50% breakdown point.
    """
    from scipy.ndimage import median_filter

    depth = np.asarray(depth, dtype=float)
    if depth.size == 0:
        return (depth, np.zeros(0, dtype=bool)) if return_mask else depth
    finite = np.isfinite(depth)
    if not finite.any():
        return (depth, ~finite) if return_mask else depth
    median = float(np.nanmedian(depth))

    # Rule 1 + 3: absurd and non-finite.
    with np.errstate(invalid="ignore"):
        bad = (~finite) | (depth > spike_factor * median) | (depth < min_depth)

    # Rolling stats are computed on a working copy with the KNOWN-bad samples already
    # interpolated out, so a lost-lock spike cannot poison its own local median.
    work = _interp_over(depth, bad)
    w = int(deep_window)
    if w >= 3 and work.size >= w:
        if w % 2 == 0:
            w += 1
        med = median_filter(work, size=w, mode="nearest")
        mad = median_filter(np.abs(work - med), size=w, mode="nearest")
        thr = np.maximum(deep_k * 1.4826 * mad, float(deep_floor_m))
        bad = bad | ((work - med) > thr)      # ONE-SIDED: deep only, never shallow

    if not bad.any():
        return (depth, bad) if return_mask else depth
    out = _interp_over(depth, bad)
    return (out, bad) if return_mask else out


def _interp_over(values: np.ndarray, bad: np.ndarray) -> np.ndarray:
    """``values`` with ``bad`` samples replaced by linear interpolation of the rest."""
    out = np.asarray(values, dtype=float).copy()
    good = ~np.asarray(bad, dtype=bool) & np.isfinite(out)
    if not good.any():
        return out
    idx = np.arange(out.size)
    out[~good] = np.interp(idx[~good], idx[good], out[good])
    return out


def resample_uniform(
    distance: np.ndarray,
    values: np.ndarray,
    dx: float = 0.1,
) -> tuple[np.ndarray, np.ndarray]:
    """Resample unevenly-spaced data onto a uniform distance grid.

    Returns (d_uniform, v_uniform).
    """
    distance  = np.asarray(distance, dtype=float)
    values    = np.asarray(values,   dtype=float)
    # Interpolate in a frame relative to the first sample. When the distance axis is anchored
    # to a far-away reference point (tens of km), building the grid at that large magnitude
    # injects float-precision noise (~1e-8) into the resampled values, which is enough to flip
    # borderline detections and make the verdict depend on the arbitrary anchor. Detection is
    # origin-invariant, so we compute on a 0-based grid and shift it back to the input frame.
    d0        = float(distance[0])
    rel       = distance - d0
    grid      = np.arange(0.0, rel[-1], dx)
    v_uniform = np.interp(grid, rel, values)
    return grid + d0, v_uniform


def bridge_gap_mask(distance: np.ndarray, grid: np.ndarray,
                    gap_m: float = 8.0) -> np.ndarray:
    """Flag uniform-``grid`` points that exist only by interpolating across a gap
    in the real ``distance`` samples larger than ``gap_m``.

    Such points are interpolation filler spanning an ``--exclude-distance`` seam
    (a portage where the boat left and re-entered the water far apart) or a GPS
    dropout — not real survey positions. Returns a boolean array over ``grid``
    (True = bridged). ``distance`` must be sorted ascending.
    """
    distance = np.asarray(distance, dtype=float)
    grid     = np.asarray(grid, dtype=float)
    if distance.size < 2:
        return np.zeros(grid.shape, dtype=bool)
    # For each grid point, the enclosing real interval [left, right]. Flag only
    # points that fall STRICTLY inside a large interval (grid == a real sample is
    # not filler, so a sample sitting on either edge of the gap is not flagged).
    j = np.clip(np.searchsorted(distance, grid, side="right"), 1, len(distance) - 1)
    left, right = distance[j - 1], distance[j]
    return (right - left > gap_m) & (grid > left) & (grid < right)


def filled_span_mask(distance: np.ndarray, bad: np.ndarray,
                     grid: np.ndarray) -> np.ndarray:
    """Flag uniform-``grid`` points whose depth was filled in by ``clean_depth``.

    ``clean_depth`` replaces each run of bad samples (lost lock, a false-deep plateau)
    with a straight line from the good sample before the run to the good sample after
    it. After ``resample_uniform``, every grid point strictly between those two good
    samples carries that line, so it is interpolation, not a reading. Left in, it goes
    through the bandpass like real bed: when the last good reading before a dropout is
    on the shallow side, the line carries it forward as a plateau and the detector flags
    it (measured 2026-09-23 on mesa_reach1_1107: two zones, 4.6 m, sat on filled spans).

    A run at the very start (end) of the survey flags everything before the first
    (after the last) good sample. ``distance`` must be ascending and aligned with ``bad``.
    Returns a boolean array over ``grid`` (True = no reading).
    """
    distance = np.asarray(distance, dtype=float)
    bad      = np.asarray(bad, dtype=bool)
    grid     = np.asarray(grid, dtype=float)
    out = np.zeros(grid.shape, dtype=bool)
    if not bad.any():
        return out
    if bad.all():
        out[:] = True
        return out
    idx = np.flatnonzero(bad)
    for run in np.split(idx, np.flatnonzero(np.diff(idx) > 1) + 1):
        a, b = run[0] - 1, run[-1] + 1
        lo = distance[a] if a >= 0 else -np.inf
        hi = distance[b] if b < distance.size else np.inf
        out |= (grid > lo) & (grid < hi)
    return out


def mask_runs(mask: np.ndarray) -> list[tuple[int, int]]:
    """``(first, last)`` index pairs, inclusive, of each contiguous True run in ``mask``."""
    mask = np.asarray(mask, dtype=bool)
    if not mask.any():
        return []
    idx = np.flatnonzero(mask)
    return [(int(r[0]), int(r[-1])) for r in np.split(idx, np.flatnonzero(np.diff(idx) > 1) + 1)]


def bed_envelope(values: np.ndarray, dx: float, window_m: float,
                 percentile: float = 100.0) -> np.ndarray:
    """Reference bed: the DEEPEST value within a centred ``window_m`` window at each point.

    ``percentile`` < 100 takes that percentile of the window's readings instead of the
    strict max. Measured 2026-09-23: with the strict max, ~1 m deep blips too small for
    the despiker's 0.30 m floor hold the bed for a whole window and the ordinary bed
    around them reads as shallowing (cleaned Mesa Feb runs 0% -> 3-10% at 20 m). The
    95th percentile of a 20 m window ignores any deep run shorter than 1 m.

    ``values`` is the bandpass residual (positive = deeper) on a uniform ``dx`` grid, with
    NaN wherever there is no reading (despiked dropout fill, bridged seams). The zero line
    of that residual is the 50 m low-pass floor, a running mean, so a deposit lifts it and
    is under-called. A deposit can only make the bed shallower, and the despiker has
    already removed the false-deep readings, so the deepest surviving reading nearby is
    taken as the clean bed instead. Each point has its own window, so the bed moves along
    the run. A deposit longer than the window fills it and becomes the bed there.

    NaN never sets the bed; a window holding no reading returns NaN. Windows are cut
    short at the survey ends. ``window_m <= 0`` returns zeros: the old zero line.
    """
    values = np.asarray(values, dtype=float)
    if window_m <= 0:
        return np.zeros(values.shape)
    n = max(1, int(round(window_m / dx)))
    n += (n + 1) % 2                                  # odd, so the window is centred
    if percentile < 100.0:
        return _rolling_nanpercentile(values, n, percentile)
    work = np.where(np.isfinite(values), values, -np.inf)
    bed = maximum_filter1d(work, size=n, mode="constant", cval=-np.inf)
    return np.where(np.isneginf(bed), np.nan, bed)


def _rolling_nanpercentile(values: np.ndarray, n: int, q: float,
                           chunk: int = 20_000) -> np.ndarray:
    """``q``-th percentile of the finite values in a centred ``n``-sample window (odd n).

    NaN-padded at both ends, so edge windows are cut short rather than padded; a window
    with no finite value returns NaN. Chunked to bound the (chunk, n) working copy.
    """
    half = n // 2
    padded = np.concatenate([np.full(half, np.nan), values, np.full(half, np.nan)])
    view = np.lib.stride_tricks.sliding_window_view(padded, n)
    out = np.full(values.shape, np.nan)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)       # all-NaN windows -> NaN
        for i in range(0, values.size, chunk):
            out[i:i + chunk] = np.nanpercentile(view[i:i + chunk], q, axis=1)
    return out


def bandpass_depth(
    distance: np.ndarray,
    depth: np.ndarray,
    cutoff_short: float = 0.3,
    cutoff_long: float = 50.0,
    order: int = 4,
) -> np.ndarray:
    """Butterworth bandpass filter on a uniformly sampled depth profile.

    Passes spatial wavelengths between cutoff_short and cutoff_long (meters).
    cutoff_short must be > 2 * sampling_interval (Nyquist constraint).
    Returns the filtered depth signal (same length as input).
    """
    distance = np.asarray(distance, dtype=float)
    depth    = np.asarray(depth,    dtype=float)
    dx       = distance[1] - distance[0]
    nyquist  = 2 * dx
    if cutoff_short < nyquist:
        raise ValueError(
            f"cutoff_short ({cutoff_short} m) < Nyquist wavelength ({nyquist} m). "
            f"Increase cutoff_short or decrease resample_dx."
        )
    # Normalized frequency = f / Nyquist = (1/λ) / (1/(2·dx)) = 2·dx/λ
    low  = np.clip(2 * dx / cutoff_long,  1e-6, 0.9999)
    high = np.clip(2 * dx / cutoff_short, 1e-6, 0.9999)
    b, a = butter(order, [low, high], btype="band", analog=False)
    return filtfilt(b, a, depth)


def depth_fft(
    distance: np.ndarray,
    depth: np.ndarray,
    window: str = "hann",
) -> tuple[np.ndarray, np.ndarray]:
    """Power spectral density of a depth profile as a function of wavelength.

    Returns (wavelengths, power) sorted by descending wavelength.
    Wavelengths in meters, power in depth^2 * meters.
    """
    distance = np.asarray(distance, dtype=float)
    depth    = np.asarray(depth,    dtype=float)
    n        = len(depth)
    dx       = distance[1] - distance[0]

    if window == "hann":
        win = np.hanning(n)
    else:
        win = np.ones(n)

    # Normalise window so PSD is in physical units
    win_norm = win / win.sum()
    spectrum = np.fft.rfft(depth * win_norm)
    power    = (np.abs(spectrum) ** 2) * 2 * dx * n  # two-sided → one-sided

    freqs       = np.fft.rfftfreq(n, d=dx)          # spatial frequency (cycles/m)
    # Avoid division by zero for the DC component
    with np.errstate(divide="ignore", invalid="ignore"):
        wavelengths = np.where(freqs > 0, 1.0 / freqs, np.inf)

    # Sort by descending wavelength (ascending frequency), skip DC
    order      = np.argsort(wavelengths[1:])[::-1]
    wavelengths = wavelengths[1:][order]
    power       = power[1:][order]

    return wavelengths, power


def sliding_window_psd(
    distance: np.ndarray,
    depth: np.ndarray,
    window_m: float = 20.0,
    step_m: float = 5.0,
    obstruction_band: tuple[float, float] = (0.5, 5.0),
) -> tuple[np.ndarray, np.ndarray]:
    """Compute spectral energy ratio in sliding windows along the profile.

    For each window position, computes the FFT and returns the ratio of
    spectral energy in the obstruction_band wavelength range to total energy.

    Returns:
        centers: 1-D array of window center distances (meters)
        ratios:  1-D array of obstruction-band energy ratios (0 to 1)
    """
    distance = np.asarray(distance, dtype=float)
    depth    = np.asarray(depth,    dtype=float)
    dx       = distance[1] - distance[0]

    half_win  = window_m / 2.0
    centers   = []
    ratios    = []

    center = distance[0] + half_win
    while center + half_win <= distance[-1]:
        mask = (distance >= center - half_win) & (distance < center + half_win)
        seg_d = distance[mask]
        seg_v = depth[mask]

        if len(seg_v) < 8:
            center += step_m
            continue

        wavelengths, power = depth_fft(seg_d, seg_v)

        band_lo, band_hi = obstruction_band
        in_band = (wavelengths >= band_lo) & (wavelengths <= band_hi)
        total_power = power.sum()
        band_power  = power[in_band].sum() if in_band.any() else 0.0
        ratio = band_power / total_power if total_power > 0 else 0.0

        centers.append(center)
        ratios.append(ratio)
        center += step_m

    return np.array(centers), np.array(ratios)
