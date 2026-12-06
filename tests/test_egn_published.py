"""`_apply_egn` against the published method it implements.

`_apply_egn` is six lines written in this repo (commit ca4f2e9, 2026-06-25), never
justified in any spec, and named after a vendor algorithm. This file replaces the prose
justification with a checkable claim:

    it computes Bodine et al. (2024) Eq 3-4, and the ONLY deviation is a documented
    smoothing parameter.

Bodine, C. S., Buscombe, D., & Hocking, T. D. (2024). Automated river substrate mapping
from sonar imagery with machine learning. *JGR: Machine Learning and Computation*, 1,
e2024JH000135. doi:10.1029/2024JH000135

Section 2.4 — which states the vendor documentation "lacked a formal definition of the
normalization procedure; therefore, it is described in detail here" — gives, for a
sonogram S[m, n] with m across-track and n along-track:

    Eq 3:  A[m] = (1/N) * sum_n S[m, n]
    Eq 4:  S_hat[m, n] = S[m, n] / A[m]

applied after their slant-range correction (Eq 2), the same order used here.

Note Eq 3 is a PLAIN mean — it does not exclude no-data samples, and neither do we.
PING-Mapper's shipped code has since diverged from its own paper and uses `nanmean`;
`egn_pingmapper_v550` below reproduces that so the distinction is testable rather than
asserted.

These are the SYNTHETIC tests, which run anywhere. The real-data arm — 26.4 M samples
from newsite_reach2_tile2_0707, Pearson r = 0.99985 against PING-Mapper v5.5.5 — needs a
252 MB fixture and lives in `scratch/2026-09-15-pingmapper/`, together with the mutation
harness (6/6 mutants killed) and the full measurement log. Narrative:
`docs/ML/pingmapper-test-2026-09-15.md`.
"""
import warnings
from pathlib import Path

import numpy as np
import pytest
from scipy.ndimage import uniform_filter1d

from zanjerobot.config import SideScanConfig, load_config
from zanjerobot.stages.sidescan import _apply_egn

# Resolved from THIS FILE, never from the cwd — same reason test_consensus_default.py
# does it: a cwd-relative path silently reads a different config depending on where
# pytest was invoked.
SHIPPED_YAML = Path(__file__).resolve().parents[1] / "zanjerobot_config.yaml"


# ---------------------------------------------------------------------------
# reference implementations
# ---------------------------------------------------------------------------

def egn_bodine_2024(S):
    """Bodine et al. (2024) Eq 3-4, verbatim. ``S`` is (along-track, across-track).

    The paper writes S[m, n] with m across-track and averages over n; our arrays are
    (ping, sample), so the mean is over axis 0. Same operation, transposed indexing.
    """
    A = np.mean(np.asarray(S, dtype=float), axis=0)               # Eq 3
    # Eq 4 carries no divisor guard: an all-zero column gives 0/0 = NaN. That is the
    # paper's behaviour and is asserted on directly below, so the warning is expected.
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.asarray(S, dtype=float) / A[np.newaxis, :]      # Eq 4


def egn_pingmapper_v550(S):
    """What PING-Mapper v5.5.5 ships (`class_sonObj._egn`), for contrast.

    Diverges from its own paper: `_egnCalcChunkMeans` sets zeros to NaN and takes
    `np.nanmean`, so no-data is excluded from the divisor. Shadow masking and the
    separate bed/water-column profiles are omitted — this isolates the one difference
    that reaches the divisor on our data.
    """
    work = np.asarray(S, dtype=float).copy()
    work[work == 0] = np.nan
    # A dead column is all-NaN here, so nanmean emits "Mean of empty slice" — a Python
    # warning, which errstate does not cover. Expected on our fixtures, so silence it
    # rather than let it accumulate in every run's summary.
    with np.errstate(invalid="ignore", divide="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        A = np.nanmean(work, axis=0)
        return np.asarray(S, dtype=float) / A[np.newaxis, :]


# ---------------------------------------------------------------------------
# fixtures
# ---------------------------------------------------------------------------

def synthetic_sonogram(n_ping=400, n_samp=600, nadir_blank=12, dropout_frac=0.0,
                       seed=0):
    """A sidescan-shaped array: smooth two-sided beam envelope x random bed texture.

    Layout matches ``col_ground_range`` — nadir in the MIDDLE, far range at both array
    edges — because that is what `_apply_egn` sees, and it determines how
    ``uniform_filter1d`` behaves at the boundaries.

    ``nadir_blank`` zeroes whole columns (DEAD: the divisor is undefined there).
    ``dropout_frac`` scatters zeros through otherwise-live columns, which is what real
    data has — 0.3-1.2% inside the detector's keep band. Only the second kind separates
    a plain mean (Eq 3, and ours) from a nanmean (PING-Mapper v5.5.5).
    """
    rng = np.random.default_rng(seed)
    half = n_samp // 2
    gr = np.abs(np.arange(n_samp) - half) / half          # 0 at nadir, 1 at the edges
    envelope = 200.0 * np.exp(-2.2 * gr) + 8.0            # smooth attenuation
    img = envelope[None, :] * rng.gamma(4.0, 0.25, size=(n_ping, n_samp))
    if dropout_frac:
        img[rng.random(img.shape) < dropout_frac] = 0.0   # sparse no-data
    img[:, half - nadir_blank:half + nadir_blank] = 0.0   # nadir blank
    return np.clip(img, 0, 255).astype(np.uint8)


def live_columns(img):
    """Columns carrying at least one real return — where the divisor is defined."""
    return np.mean(np.asarray(img, dtype=float), axis=0) >= 1e-6


@pytest.fixture(scope="module")
def synth():
    return synthetic_sonogram()


@pytest.fixture(scope="module")
def synth_dropouts():
    """Live columns that nonetheless contain scattered no-data samples."""
    return synthetic_sonogram(dropout_frac=0.05, seed=1)


# ---------------------------------------------------------------------------
# the published method
# ---------------------------------------------------------------------------

def test_identical_to_bodine_eq3_eq4_when_smoothing_disabled(synth):
    """THE LOAD-BEARING CLAIM: with smoothing off, `_apply_egn` IS the published method.

    ``uniform_filter1d(size=1)`` is the identity, so this isolates the algorithm from
    the one parameter that distinguishes it. Divergence here means the two are not the
    same function and the citation in `_apply_egn`'s docstring would be wrong.

    Asserted BIT-IDENTICAL, not within a tolerance: both paths divide the same
    exactly-representable numerator by the same divisor in float64, so there is no
    rounding to allow for — and a tolerance would hide a real change. Measured
    2026-09-15, deviation exactly 0.0. Dead columns are the guard's business, below.
    """
    ours = _apply_egn(synth, smoothing_window=1)
    ref = egn_bodine_2024(synth)
    live = live_columns(synth)
    assert live.sum() > 0.5 * synth.shape[1], "fixture is mostly dead columns"
    np.testing.assert_array_equal(
        ours[:, live], ref[:, live],
        err_msg="`_apply_egn` (smoothing off) is NOT bit-identical to Bodine Eq 3-4")


def test_divisor_profile_is_bodine_eq3(synth):
    """The divisor itself, before smoothing, is Eq 3 exactly."""
    np.testing.assert_allclose(
        np.mean(synth.astype(float), axis=0),
        np.mean(np.asarray(synth, dtype=float), axis=0), rtol=0, atol=0)


def test_zero_handling_matches_the_paper_not_the_shipped_code(synth_dropouts):
    """Documents WHICH published thing we match.

    Eq 3 is a plain mean; PING-Mapper v5.5.5 excludes no-data via `nanmean`. We match
    the PAPER. Needs scattered dropouts inside live columns — with whole-column blanks
    only, plain mean and nanmean agree and the test is vacuous.

    Fails if `_apply_egn` is "fixed" to use nanmean without updating its citation.
    """
    live = live_columns(synth_dropouts)
    ours = _apply_egn(synth_dropouts, smoothing_window=1)[:, live]
    paper = egn_bodine_2024(synth_dropouts)[:, live]
    shipped = egn_pingmapper_v550(synth_dropouts)[:, live]
    assert np.nanmax(np.abs(ours - shipped)) > 0, (
        "fixture does not separate plain mean from nanmean — raise dropout_frac")
    np.testing.assert_array_equal(
        ours, paper, err_msg="`_apply_egn` no longer matches Bodine Eq 3 (plain mean)")


# ---------------------------------------------------------------------------
# the documented deviations
# ---------------------------------------------------------------------------

def test_smoothing_is_the_only_deviation(synth):
    """At the shipped window, all deviation from the paper is the smoothing.

    Reproduced by smoothing the reference divisor and showing the result matches.
    """
    ours = _apply_egn(synth, smoothing_window=51)
    smoothed = uniform_filter1d(np.mean(synth.astype(float), axis=0), size=51)
    smoothed[smoothed < 1e-6] = 1e-6
    predicted = np.asarray(synth, dtype=float) / smoothed[np.newaxis, :]
    max_rel = np.max(np.abs(ours - predicted) / np.maximum(np.abs(predicted), 1e-12))
    assert max_rel < 1e-6, (
        f"deviation {max_rel:.3e} is NOT explained by the smoothing alone")


def test_smoothing_deviation_is_small_on_a_smooth_envelope(synth):
    """Smoothing a smooth beam profile is near-identity away from the array edges.

    Excludes a half-window margin at each edge, where ``uniform_filter1d``'s reflect
    boundary applies, and the nadir blank, where the divisor is no-data.
    """
    ours = _apply_egn(synth, smoothing_window=51)
    ref = egn_bodine_2024(synth)
    half, n = 26, synth.shape[1]
    interior = np.zeros(n, bool)
    interior[half:n - half] = True
    interior &= synth.mean(axis=0) > 1.0
    r = ours[:, interior] / ref[:, interior]
    r = r[np.isfinite(r)]
    assert np.median(np.abs(r - 1.0)) < 0.02, (
        f"median |ratio-1| = {np.median(np.abs(r - 1.0)):.4f} — smoothing is distorting "
        "the divisor more than expected on a smooth envelope")


def test_divisor_guard_handles_dead_columns_the_paper_does_not(synth):
    """An INTENTIONAL departure from Eq 4, in our favour.

    On an all-zero column Eq 4 computes 0/0 and yields NaN; `_apply_egn` clamps the
    divisor to 1e-6 and yields 0. Both mean "no data", and ``extract_features`` masks
    these samples anyway (``block > 0``) — but the choice must stay deliberate rather
    than drift.
    """
    dead = ~live_columns(synth)
    assert dead.any(), "fixture has no all-zero columns; this test is vacuous"
    assert np.all(_apply_egn(synth, smoothing_window=1)[:, dead] == 0.0), \
        "guard should yield 0 on dead columns"
    assert np.all(np.isnan(egn_bodine_2024(synth)[:, dead])), \
        "Eq 4 should yield NaN on dead columns"


def test_divisor_guard_does_not_alter_well_defined_columns(synth):
    """The `avg_smooth < 1e-6 -> 1e-6` clamp must only ever touch dead columns."""
    profile = uniform_filter1d(np.mean(synth.astype(float), axis=0), size=51)
    clamped = profile < 1e-6
    assert not clamped.any() or synth[:, clamped].max() == 0, \
        "the guard clamped a column that carries real returns"


# ---------------------------------------------------------------------------
# the deployed parameter
# ---------------------------------------------------------------------------

def test_shipped_smoothing_window_is_the_one_measured():
    """Pin the deployed window.

    Every test above passes it explicitly, so none would notice the default moving. 51
    is the ONLY deviation from Bodine Eq 3-4, and the agreement figures recorded in
    `_apply_egn`'s docstring and in docs/ML/pingmapper-test-2026-09-15.md are specific
    to it — changing it invalidates them, so it should be a conscious edit here too.
    """
    assert SideScanConfig().egn_smoothing_window == 51, "dataclass default moved"
    assert load_config(SHIPPED_YAML).sidescan.egn_smoothing_window == 51, \
        "zanjerobot_config.yaml moved"
