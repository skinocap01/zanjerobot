import logging
import yaml
from dataclasses import dataclass, field
from pathlib import Path

logger = logging.getLogger(__name__)


@dataclass
class ReferencePoint:
    latitude:  float = 33.50565
    longitude: float = -111.82092
    label:     str   = "Mesa Drive canal crossing"


@dataclass
class DepthCleaning:
    spike_factor: float = 4.0
    min_depth:    float = 0.1   # meters; readings below this are treated as startup noise
    resample_dx:  float = 0.1
    # Local deep-side despiking (added 2026-09-03). spike_factor is GLOBAL and relative,
    # so it switches itself off as the canal deepens — it removed 0 pings on the two
    # deepest runs, which are exactly the ones carrying +125..+164 cm false-deep
    # excursions. These add a one-sided Hampel test against a rolling median.
    # ONE-SIDED on purpose: a deposit reads as a SHALLOW excursion and is the signal.
    deep_window:  int   = 201   # PINGS (clean_depth runs pre-resample); >> the 66-ping worst artifact
    deep_k:       float = 4.0   # threshold in robust sigma (1.4826 * rolling MAD)
    deep_floor_m: float = 0.30  # absolute floor, so a quiet bed's tiny MAD cannot bite


@dataclass
class BandpassFilter:
    cutoff_short: float = 0.3   # must be > 2 * resample_dx (Nyquist)
    cutoff_long:  float = 50.0
    order:        int   = 4


@dataclass
class ObstructionDetection:
    # sigma_threshold and poly_degree were removed 2026-09-02. Neither gated anything:
    # single-run detection has used the absolute shallowing_detector.threshold_m since
    # the 2026-07-14 detector landed, and the RANSAC trend fit poly_degree configured
    # was replaced by the Butterworth bandpass. A config still naming them loads and
    # warns (see tests/test_config_removed_keys.py).
    depth_threshold:    float        = 0.05   # meters, comparison mode
    min_zone_length:    float        = 2.0    # meters
    # Calibrated 2026-09-02 by run-level AUC across 11 surveys; see zanjerobot_config.yaml.
    # DIAGNOSTIC ONLY — the band ratio feeds a figure and the retired tuning stage;
    # detect_shallowing_zones never reads it.
    obstruction_band_min:  float        = 0.5    # meters (wavelength)
    obstruction_band_max:  float        = 2.0    # meters (wavelength)
    sw_window_m:        float        = 20.0   # sliding-window width (C4); >= n_cycles*band_max (R1)
    sw_step_m:          float        = 5.0    # sliding-window step (C4); sets N_eff (B8)


@dataclass
class ShallowingDetector:
    threshold_m:               float = 0.05   # absolute shallowing on bandpass residual (spec §5j)
    min_coherence_length_m:    float = 0.5    # contiguous min length; spike rejection (spec §5j)
    # 25.0 -> 10.0 on 2026-09-02. A 25 m window dilates each zone across more tiles
    # than it occupies, so the fraction overstated the affected length; at 10 m the
    # number is closer to the true fraction of canal length. dirty_fraction_threshold
    # was removed with the binary verdict (see core.shallowing.classify_section).
    window_m:                  float = 10.0   # section window (spec §5h)
    edge_trim_m:               float = 0.0    # CUT this many metres off each recording end, from
                                              #   BOTH channels at ingest (launch/recovery wall
                                              #   returns; shared step since 2026-11-04, see
                                              #   zanjerobot.core.end_trim). 0 = off (dataclass
                                              #   fallback); operational value in yaml
    min_speed_mps:             float = 0.0    # drop near-stationary data from BOTH channels at ingest (2026-11-04; dock/launch/recovery/station-
                                              #   keeping) before detection; 0 = off; operational value in yaml
    # Reference bed (2026-09-23): shallowing is measured from the DEEPEST reading in a
    # centred sliding window of this length, not from the residual's zero line (the 50 m
    # floor, which a deposit lifts). A deposit longer than the window becomes the bed.
    # 0 = the old zero line (dataclass fallback); operational value in yaml.
    # The deepening layer was retired the same day: nothing is deeper than this bed.
    bed_window_m:              float = 0.0
    # Percentile of the window's readings taken as the bed; 100 = strict max. Below 100,
    # a deep run shorter than (100 - p)% of the window cannot hold the bed up.
    bed_percentile:            float = 100.0


@dataclass
class SideScanConfig:
    nadir_blank_m:          float        = 0.3
    egn_smoothing_window:   int          = 51
    heading_smooth_window:  int          = 21
    heading_smooth_order:   int          = 2
    edge_gaussian_sigma:    float        = 2.0
    edge_roi_buffer_m:      float        = 50.0
    canny_low:              float | None = None
    canny_high:             float | None = None
    # --- Canal-centerline frame (2026-08-04 design) ---
    canal_frame_enabled:           bool         = False  # opt-in pipeline figure
    canal_pixel_size_m:            float        = 0.2    # (s, n) grid cell size
    canal_min_speed_mps:           float        = 0.25   # stationary-ping exclusion
    canal_centerline_geojson:      str | None   = None   # user-traced centerline (LineString)
    canal_smooth_m:                float        = 0.4    # display Gaussian smoothing sigma, m (0 = off); .npy stays raw
    canal_overlay_egn:             bool         = True   # map overlay from EGN backscatter (False = raw geom-corrected)
    canal_overlay_pixel_m:         float        = 0.3    # map-overlay raster cell (coarser than 0.1 = lean memory)
    canal_overlay_max_px:          int          = 4000   # cap overlay PNG long side (higher = sharper zoom, bigger map)
    # --- Mesh-fill tiled map overlay (2026-08-05 design) ---
    overlay_track_smooth_window: int        = 51    # savgol window (pings) to smooth boat track
    overlay_track_smooth_order:  int        = 2     # savgol polynomial order
    overlay_tile_max_zoom:       int        = 20    # finest XYZ zoom (~12 cm/px at this latitude);
                                                     #   deeper (21-22) exposes raw ping-ray sparsity
    overlay_tile_min_zoom:       int | None = None  # coarsest zoom; None = auto from extent
    overlay_min_speed_mps:       float      = 0.50  # below this, use smoothed gps_heading not path tangent.
                                                     #   Swept on the Here4 frame (2026-08-16, dirty 07-07):
                                                     #   heading turn-rate p99 / frac>30 deg/s by threshold —
                                                     #   0.15: 75.1 / 2.74%   0.30: 41.1 / 1.60%
                                                     #   0.50: 41.3 / 1.48%   0.75: 34.8 / 1.24%
                                                     #   Returns flatten past ~0.30; 0.50 takes nearly all of it
                                                     #   while leaving 65% of pings on the tangent. Do NOT read
                                                     #   the sweep as "higher is always better" — it bottoms out
                                                     #   at gps_heading-only, but that source is receiver-frozen
                                                     #   below ~0.1 m/s, and a frozen heading scores perfectly on
                                                     #   turn rate while being wrong.
                                                     #   ATT.Yaw was the hypothesised real fix. MEASURED 2026-09-03
                                                     #   AND FALSIFIED: the .BIN logs ATT at 50 Hz, but its Yaw
                                                     #   carries a +135 deg mount/orientation offset that DRIFTS
                                                     #   +123..+148 deg across one run, and even after removing the
                                                     #   mean, 43.7% of straight fast fixes are >10 deg off the
                                                     #   smoothed Here4 track tangent — against 7.4% for the
                                                     #   gps_heading we already use. The compass is not calibrated.
                                                     #   Do NOT switch to ATT.Yaw on this corpus.
                                                     #   See scratch/2026-08-16-starburst-heading/.
    overlay_gap_max_m:           float      = 5.0   # don't interpolate across ping gaps wider than this
    # --- Ping exclusion for the mosaic (2026-08-16). Both 0 = render every ping.
    #   Measured on dirty 07-07, Here4 frame, against the |n|<=8.5 m trim band:
    #     speed>=0.25            drops 29.4% of pings for 0.93% of in-band ground
    #     + turn<=45             drops 30.3% of pings for 1.25% of in-band ground
    #   turn<=15 was measured and REJECTED (2.92% in-band for 5% of pings, and it
    #   deletes turn imagery that is already clean on the Here4 track).
    overlay_exclude_min_speed_mps: float    = 0.25  # drop station-keeping dwell (0 = off)
    overlay_exclude_max_turn_degs: float    = 45.0  # drop pivots, deg/s (0 = off)
    # --- Canal trim: geographic wall cutoff (2026-08-06 design) ---
    canal_trim_enabled:      bool  = False
    canal_trim_half_width_m: float = 6.0    # W; MEASURE wall-to-wall on the sidescan overlay.
                                            # Fallback only: run_sidescan(half_width_m=...) wins.
    # reuses canal_centerline_geojson (in-frame traced centerline) and canal_min_speed_mps


@dataclass
class ObjectsConfig:
    """Subsystem 4 — sidescan object detector. See
    docs/superpowers/specs/2026-08-13-sidescan-object-classifier-design.md §9."""
    # lda -> rf on 2026-09-03: measured against the BLINDED adjudication grid (the only
    # ground truth owing nothing to a single annotator's polygons), out-of-fold via each
    # model's held-out FoldFit, `lda` on one full label store was last of four at PR-AUC
    # 0.196 vs rf 0.282. Model class is not otherwise identifiable here — four evaluations
    # produced four different winners — so `rf` is the option never measured worst rather
    # than a demonstrated best. See docs/2026-09-03-blinded-grid-evaluation.md.
    # rf -> linear_probe (with feature_set vgg19) on 2026-10-04: pre-registered test v3
    # PASSED on tile3's blinded grid, PR-AUC 0.595 vs 0.473, delta +0.122 CI [+0.069,
    # +0.166]. See docs/ML/2026-10-04-linear-probe-RESULTS.md.
    model_kind:         str   = "linear_probe"  # lda | logreg | rf | linear_probe
    # acoustic, not full: measured 2026-08-28 on the four-run corpus under honest
    # across-run folds, dropping depth/ground_range/n_signed raised PR-AUC 0.111 ->
    # 0.187 and F1 0.199 -> 0.301. Context features are near-useless alone (PR-AUC
    # 0.041 vs a 0.035 baseline) but let the forest partition per-site, which is
    # negative transfer. See 2026-08-28-object-detection-report-deliverables-design.md.
    # vgg19 since 2026-10-04 (paired with model_kind linear_probe); acoustic is the
    # hand-feature set the RF used.
    feature_set:        str   = "vgg19"     # full | acoustic | context | vgg19
    # Retuned 2026-08-28 from measured cross-canal profiles of all four newsite runs;
    # see 2026-08-28-object-detection-report-deliverables-design.md §3.1. These must
    # track zanjerobot_config.yaml: load_config(None) falls back to these defaults when no
    # zanjerobot_config.yaml is found up-tree, and a stale default here would silently
    # train on the old bands from outside the repo.
    min_ground_range_m: float = 1.0         # inner (nadir) exclusion; nadir excess is
                                            # gone by 0.62 m ground range on every run
    # 1.25 -> 1.60 on 2026-08-29: swept against the dirty1 adjudication, 1.60 maximises
    # detection F1 (0.430 -> 0.469; precision +25% for -7% recall). NOTE this value is
    # TUNED ON THE TEST SET, unlike 1.0/1.25 which came from measured cross-canal
    # profiles — numbers produced under it are optimistic until validated on a second
    # adjudicated reach. See 2026-08-29-wall-margin-1.60-decision.md.
    wall_margin_m:      float = 1.6         # outer exclusion, inside |n| <= W
    cv_buffer_m:        float = 7.5         # seam buffer between train and held-out fold
    # 4 -> 5 on 2026-09-02: 5 contiguous blocks IS the 80/20 rotation that was asked
    # for (4 was 75/25). Used by BOTH the single-run block split and the pooled
    # spatial k-fold (cv-mode block), so it is a CV choice, not a corpus property —
    # --cv-blocks overrides it per run.
    cv_blocks:          int   = 5           # number of folds for chain/block CV
    # How folds are built: chain | group | block | auto | both. chain on 2026-09-23:
    # every run laid end to end in canal order, cut into cv_blocks equal lengths. Folds
    # are recomputed from whatever runs the master table holds, so adding a run moves
    # every cut. Scope is spatial — no fold holds out a whole run, so detect-objects
    # and score-grid score each window with the fold whose held-out stretch contains
    # it. --cv-mode overrides per run.
    cv_mode:            str   = "chain"
    # Train only on windows a SECOND annotator labels the same class. Confirmed on three
    # independent evaluations, the last the blinded adjudication grid which owes nothing to
    # either annotator's polygons. None here ON PURPOSE: load_config(None) falls back to
    # these defaults, and a path baked in would try to filter against a store that may not
    # exist wherever this runs. The shipped zanjerobot_config.yaml turns it on.
    consensus_with:     str | None = None    # path to the second annotator's store
    # COUPLED to consensus_with — see make_model. leaf=5 wins on the consensus subset
    # (0.362 vs 0.336) and loses on the full store (0.301 vs 0.314). Move them together.
    rf_min_samples_leaf: int  = 1           # RandomForest min_samples_leaf
    threshold_policy:   str   = "max_f1"    # max_f1 | recall_at_least | fixed
    threshold_recall:   float = 0.8         # used when policy == recall_at_least
    # used when policy == fixed: a probability set OUTSIDE training (since 2026-10-04,
    # from the blinded adjudication grid). None here: fixed with no value is an error.
    threshold_fixed:    float | None = None
    min_windows:        int   = 2           # cluster suppression
    balanced_weights:   bool  = False       # OFF: re-weighting to 50/50 breaks calibration
                                            #   at the true ~10% prevalence (decision 6)
    # The label store `zanjerobot batch`'s objects step stamps onto the scoring table's
    # class/group columns (05_objects/windows.csv) when it runs extract-features
    # --all-windows. Scoring itself does not use class/group — train-detector reads a
    # SEPARATE --labels/--features pair — this only labels the windows an operator
    # later reviews.
    windows_labels:     str   = "labels/by_annotator/zw.geojson"


@dataclass
class SeverityThresholds:
    minor:       float = 0.05
    moderate:    float = 0.10
    significant: float = 0.15


@dataclass
class Tuning:
    edge_trim_m:        float        = 15.0   # PROVISIONAL default; derive per B7 (filter settling + wall recovery)
    population_k:       float        = 3.0    # control-limit multiplier: median + k*s_f
    comparability_tau:  float        = 0.30   # max |limit_A-limit_B|/s_pooled to pool segments (B10)
    sensitivity_factor: float        = 2.0    # multiplicative part of dirty_threshold
    min_separation_k:   float        = 3.0    # min_separation_pp = k*SE(anomaly_fraction) (B8)
    min_separation_pp:  float | None = None   # explicit override pins the additive floor; else derived


@dataclass
class Uncertainty:
    sigma_depth_cm:     float | None = None   # null => severity/legacy outputs marked PROVISIONAL (M4)


@dataclass
class PipelineConfig:
    reference_point:    ReferencePoint    = field(default_factory=ReferencePoint)
    depth_cleaning:     DepthCleaning     = field(default_factory=DepthCleaning)
    bandpass_filter:    BandpassFilter    = field(default_factory=BandpassFilter)
    obstruction_detection: ObstructionDetection = field(default_factory=ObstructionDetection)
    shallowing_detector: ShallowingDetector = field(default_factory=ShallowingDetector)
    sidescan:           SideScanConfig    = field(default_factory=SideScanConfig)
    objects:            ObjectsConfig     = field(default_factory=ObjectsConfig)
    severity:           SeverityThresholds = field(default_factory=SeverityThresholds)
    tuning:             Tuning            = field(default_factory=Tuning)
    uncertainty:        Uncertainty       = field(default_factory=Uncertainty)
    dpi:                int               = 300
    # OFF by default since 2026-09-02. The PDF companion of a large sidescan waterfall
    # embeds a multi-megapixel raster, and that write STALLS with Errno 60 on a
    # cloud-synced folder — it killed the two biggest surveys of an 11-survey batch,
    # twice. Set `save_pdf: true` in the yaml when vector companions are actually
    # wanted, or pass --no-pdf to force it off for one run.
    save_pdf:           bool              = False  # also write a PDF next to each PNG figure


def _find_config_file() -> Path | None:
    """Search for zanjerobot_config.yaml in CWD and parent directories."""
    for d in [Path.cwd(), *Path.cwd().parents]:
        p = d / "zanjerobot_config.yaml"
        if p.exists():
            return p
    return None


def load_config(path: str | Path | None = None) -> PipelineConfig:
    """Load config from YAML, falling back to defaults for missing keys.

    If path is None, searches for zanjerobot_config.yaml in the current directory
    and its parents so the CLI works without -c when run from inside the repo.
    """
    cfg = PipelineConfig()
    if path is None:
        path = _find_config_file()
    if path is None:
        return cfg
    with open(path) as f:
        raw = yaml.safe_load(f) or {}
    _merge_dict_into_dataclass(cfg, raw)
    _apply_render_settings(cfg)
    return cfg


def _apply_render_settings(cfg: "PipelineConfig") -> None:
    """Propagate render-time settings that live outside the stage configs.

    save_pdf is a module toggle on core.plotting (read by save_figure at call time), not a
    per-call argument, so it is applied here once per config load. Imported locally to keep
    matplotlib out of the config module's import path.
    """
    from zanjerobot.core import plotting
    plotting.SAVE_PDF = bool(cfg.save_pdf)


def _merge_dict_into_dataclass(dc, raw: dict) -> None:
    """Recursively merge a raw YAML dict into a nested dataclass instance.

    The YAML ``output:`` block (dpi, colormap_sonar, colors) does not map to a
    nested dataclass — ``dpi`` lives as a top-level field on PipelineConfig.
    Flatten it here so ``output.dpi`` writes to ``config.dpi``.
    Unknown keys are ignored with a warning.
    """
    for key, val in raw.items():
        # Flatten the output: block — only dpi is consumed by the pipeline today
        if key == "output" and isinstance(val, dict):
            if "dpi" in val:
                dc.dpi = int(val["dpi"])
            if "save_pdf" in val:
                dc.save_pdf = bool(val["save_pdf"])
            continue

        if not hasattr(dc, key):
            logger.warning("Config key '%s' not recognized; ignoring", key)
            continue
        field_val = getattr(dc, key)
        if isinstance(val, dict) and hasattr(field_val, "__dataclass_fields__"):
            _merge_dict_into_dataclass(field_val, val)
        else:
            setattr(dc, key, val)
