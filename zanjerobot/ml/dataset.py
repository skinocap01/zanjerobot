"""Design-matrix assembly for the sidescan object detector.

Pure pandas + numpy. Every filter here is applied IDENTICALLY at train and score
time — the model's sidecar records the parameters, and scoring reads them back
rather than re-deriving them from config (decision 2).
"""
import logging

import numpy as np

from zanjerobot.ml.embeddings import FEATURE_COLS as _VGG19_COLS

logger = logging.getLogger(__name__)

# Never in any feature set: these locate a window, they do not describe it.
PROVENANCE = ["run", "side", "ping_start", "ping_end", "samp_start", "samp_end",
              "centroid_lat", "centroid_lon", "s_along"]
# Where the window sits. The `context`-only ablation exists because ground_range
# alone scores AUC 0.750 — object labels were drawn further from nadir than
# background ones, so a good headline number could be labeling habit, not sonar.
CONTEXT = ["depth", "ground_range", "n_signed"]
# What the sonar saw: first-order + shadow/highlight + GLCM texture.
#
# DEAD MEMBER — `order_score` carries no signal. Measured 2026-08-13 on the redone
# table: AUC 0.458, i.e. very slightly WORSE than a coin flip, while the shadow
# features it sits beside reach ~0.93. It is kept in this list ONLY because dropping
# it changes the frozen 31-column feature schema and so invalidates every existing
# features_*.csv and every model sidecar trained against them; removing it is a
# schema migration, not an edit. Do not read a coefficient or an importance for it
# as meaningful, and do not spend tuning effort on its order_k_m knob.
# See project memory `project_subsys4_prebuild_findings`.
ACOUSTIC = ["mean", "std", "skew", "kurtosis",
            "bg_median", "highlight_p95", "highlight_ratio", "shadow_p05",
            "frac_below", "shadow_run_m", "order_score",   # <- DEAD, see above
            "glcm_entropy", "glcm_homogeneity", "glcm_variance", "glcm_contrast",
            "glcm_energy", "glcm_correlation"]
# NOT in ACOUSTIC: resid_min / resid_max / resid_contrast. They are still extracted
# (core.object_features.alongtrack_background_at_offset) and still land in the CSV, but
# adding them to the training set was falsified TWICE against a pre-registered
# criterion — acoustic PR-AUC 0.187 -> 0.169 (wrong axis) -> 0.175 (corrected axis), a
# 6% LOSS rather than a gain. See
# docs/superpowers/specs/2026-08-29-alongtrack-background-features-decision.md.
# Re-adding them requires a new pre-registered hypothesis, not a re-run.
FEATURE_SETS = {"full": ACOUSTIC + CONTEXT, "acoustic": ACOUSTIC, "context": CONTEXT,
                "vgg19": list(_VGG19_COLS)}


def attach_label_ids(df, labels_path):
    """Add an int ``label_id`` column: index into ``load_label_polys(labels_path)``,
    or ``-1`` where the window centroid matches no polygon.

    Recomputed here rather than carried as a CSV column, so the 31-column feature
    schema stays frozen (decision 9). The object-over-background precedence comes
    from subsystem 3's ``label_index_for_centroid`` — one implementation, shared.
    """
    from zanjerobot.core.object_features import load_label_polys, label_index_for_centroid
    polys = load_label_polys(labels_path)
    lat = df["centroid_lat"].to_numpy(float)
    lon = df["centroid_lon"].to_numpy(float)
    ids = np.empty(len(df), dtype=int)
    for k in range(len(df)):
        i = label_index_for_centroid(lat[k], lon[k], polys)
        ids[k] = -1 if i is None else i
    out = df.copy()
    out["label_id"] = ids
    return out


def consensus_filter(df, other_labels_path):
    """Keep only rows a SECOND annotator labelled the SAME class at the same centroid.

    Returns ``(filtered_df, stats)``. ``df`` must already carry the primary annotator's
    ``class`` column, as ``extract-features`` writes it.

    **Why this exists.** Measured 2026-09-03, holding the evaluation set fixed and varying
    only the training labels: training on the consensus subset beat training on one
    annotator's full store by +0.208 (lda) and +0.225 (logreg) on a consensus test set, and
    still tied or beat it on the OTHER store — the test biased against it. It also ranked
    the polygons it never trained on HIGHER, for three of four model classes, so the
    excluded labels were costing accuracy rather than supplying it.

    **The distinction that matters.** A window the second store never covered with any
    polygon is UNADJUDICATED, not a confirmed negative. It is dropped, and counted as
    ``uncovered``, separately from a real ``disputed`` conflict where the two stores name
    different classes. Folding uncovered rows into background would manufacture false
    negatives out of the fact that nobody looked there, and reporting them as conflicts
    would overstate how much the annotators actually disagree.

    This filter deliberately **abstains** on conflicts rather than resolving them: picking
    a winner is the adjudication workflow's job (``zanjerobot adjudicate-grid``), and doing it
    here on model evidence would be circular.
    """
    from zanjerobot.core.object_features import load_label_polys, label_index_for_centroid
    polys = load_label_polys(other_labels_path)
    lat = df["centroid_lat"].to_numpy(float)
    lon = df["centroid_lon"].to_numpy(float)
    own = df["class"].astype(str).to_numpy()

    agree = np.zeros(len(df), dtype=bool)
    disputed = np.zeros(len(df), dtype=bool)
    for k in range(len(df)):
        i = label_index_for_centroid(lat[k], lon[k], polys)
        if i is None:
            continue                      # uncovered: neither agreement nor conflict
        if str(polys[i]["cls"]) == own[k]:
            agree[k] = True
        else:
            disputed[k] = True

    out = df.loc[agree].reset_index(drop=True)
    stats = {
        "rows_in": int(len(df)),
        "rows_out": int(len(out)),
        "agreed_object": int((agree & (own == "object")).sum()),
        "agreed_background": int((agree & (own == "background")).sum()),
        "disputed": int(disputed.sum()),
        "uncovered": int((~agree & ~disputed).sum()),
    }
    return out, stats


def attach_excluded_band(df, run_dir, run_id=None):
    """Add a bool ``in_excluded_band`` column: does this window sit in a stretch the
    run's ``EXCLUDE`` (or ``KEEP_ONLY``) dropped from sediment detection?

    Matched on ``ping_start``/``ping_end`` against the ping-index ranges recorded in
    ``<run_dir>/03_sidescan/excluded_bands.json``. Not on metres: the operator's band
    numbers live on downscan's own axis, which spans a different set of pings than any
    sidescan-side axis. Ping index is exact and is already in the table.

    Recomputed here rather than carried as a CSV column, so the 31-column feature
    schema stays frozen (decision 9) — same reasoning as :func:`attach_label_ids`.

    A FLAG, not a filter: no row is dropped, and the column is absent from every
    :data:`FEATURE_SETS` entry, so it can never reach the design matrix. The sidescan
    in an excluded band is real imagery — downscan dropped it because the *depth*
    profile there was unusable, which is a different question. Filter on it yourself
    if you decide it matters for a given experiment.

    ``run_id`` scopes the match (default: ``run_dir``'s name). Rows from any other run
    flag False — a ping index only means something inside its own run's ping array.
    Runs with no record flag every row False, with one warning.
    """
    from pathlib import Path

    from zanjerobot.core.excluded_bands import ExcludedBands, load_excluded_bands
    from zanjerobot.core.object_features import load_ping_geometry
    out = df.copy()
    if load_excluded_bands(run_dir) is None:
        logger.warning("%s has no excluded-band record — flagging every row False "
                       "(re-run the sidescan cell to write one)", run_dir)
        out["in_excluded_band"] = False
        return out
    run_id = Path(run_dir).name if run_id is None else run_id
    geom = load_ping_geometry(run_dir)
    bands = ExcludedBands.from_run(run_dir, geom["lat"], geom["lon"])
    mine = out["run"].astype(str).to_numpy() == str(run_id)
    lo = out["ping_start"].to_numpy(int)
    hi = out["ping_end"].to_numpy(int)
    out["in_excluded_band"] = [bool(m) and bands.contains_ping_range(a, b)
                               for m, a, b in zip(mine, lo, hi)]
    return out


def attach_turn_rate(df, run_dir, run_id=None):
    """Add a float ``max_turn_degs`` column: the fastest heading turn rate, in deg/s,
    over the pings each window spans.

    **Why it exists.** Returns are placed at a bearing derived from the heading, and
    that heading is course-over-ground, smoothed — both of which lag hardest exactly
    when the boat turns. Measured on ``newsite_reach2_tile3_0707``, the two candidate
    headings disagree by a median 2.9 deg below 2 deg/s but 13.0 deg (p95 93.8 deg)
    between 20 and 45 deg/s. At the canal half-width that displaces a return by over a
    metre CROSS-track, because ``gr*(1 - cos d)`` stops being second-order once ``d``
    is tens of degrees. 22.5% of the corpus's feature rows span a ping turning faster
    than 10 deg/s, so their centroid can be ~1 m out — on a 2 m window.

    **MAX, not mean**, over the pings in the window: one badly-placed ping is enough to
    move what the window describes.

    **A FLAG, not a filter.** No row is dropped, and the column is absent from every
    :data:`FEATURE_SETS` entry, so it can never reach the design matrix — the same
    contract :func:`attach_excluded_band` keeps. It exists so an experiment can filter
    or weight on it, and so the effect can be MEASURED before anyone decides to discard
    a fifth of the corpus.

    Recomputed from run artifacts rather than carried as a CSV column, so the frozen
    31-column schema is untouched and no re-extraction is needed (decision 9).

    The heading used is the one persisted in ``sidescan_pings.npz`` — i.e. the heading
    that ACTUALLY placed the returns and that ``window_centroid_latlon`` used — not a
    separately re-derived one. Ping times come from ``01_ingest/sidescan.csv``, which
    ``run_sidescan`` keeps row-aligned with that sidecar.

    ``run_id`` scopes the match (default: ``run_dir``'s name). Rows from any other run
    get NaN: a ping index only means something inside its own run.
    """
    from pathlib import Path

    out = df.copy()
    run_dir = Path(run_dir)
    run_id = run_dir.name if run_id is None else run_id
    out["max_turn_degs"] = np.nan

    npz = run_dir / "03_sidescan" / "sidescan_pings.npz"
    csv = run_dir / "01_ingest" / "sidescan.csv"
    if not npz.exists() or not csv.exists():
        logger.warning("%s lacks %s — cannot compute the per-window turn rate; "
                       "flagging every row NaN", run_dir,
                       "sidescan_pings.npz" if not npz.exists() else "01_ingest/sidescan.csv")
        return out

    import pandas as pd
    heading = np.load(npz)["heading"]
    # Force to ns FIRST: pd.to_datetime may return s/ms/us/ns resolution, and a bare
    # .astype("int64") would then be in the wrong unit — a silent 1000x error in the
    # turn rate. Same trap gps_compare.apply_here4_positions documents.
    times = pd.to_datetime(pd.read_csv(csv, usecols=["datetime"])["datetime"])
    t = times.astype("datetime64[ns]").astype("int64").to_numpy() / 1e9
    if len(t) != len(heading):
        logger.warning("%s: %d ping time(s) against %d heading(s) — the sidecar and "
                       "the ingest CSV have drifted apart; flagging every row NaN",
                       run_dir, len(t), len(heading))
        return out

    # Unwrap before differencing so a track crossing 0/360 turns by 2 deg, not 358.
    hu = np.degrees(np.unwrap(np.radians(np.asarray(heading, float))))
    rate = np.abs(np.gradient(hu) / np.maximum(np.abs(np.gradient(t)), 1e-6))

    mine = out["run"].astype(str).to_numpy() == str(run_id)
    lo = out["ping_start"].to_numpy(int)
    hi = out["ping_end"].to_numpy(int)
    vals = np.full(len(out), np.nan)
    for k in np.where(mine)[0]:
        a, b = lo[k], min(hi[k], len(rate) - 1)
        if 0 <= a <= b:
            vals[k] = float(rate[a:b + 1].max())
    out["max_turn_degs"] = vals
    return out


def artifact_filter(df, *, min_ground_range_m, wall_margin_m, half_width_m):
    """Drop the nadir and wall artifact zones (decisions 2-3).

    Inner: ``ground_range < min_ground_range_m``. Outer: ``|n_signed| > W -
    wall_margin_m`` — distance to the CENTERLINE, not ground range, because the
    trim criterion is distance-to-centerline and the boat can sit off-centre, so a
    ground-range cut would be boat-position dependent (decision 3).

    Rows with ``n_signed = NaN`` (no configured centerline) are KEPT with one
    warning: the outer filter is simply inactive for them.
    """
    keep = df["ground_range"].to_numpy(float) >= float(min_ground_range_m)
    have_w = half_width_m is not None and np.isfinite(float(half_width_m))
    if have_w:
        n = df["n_signed"].to_numpy(float)
        limit = float(half_width_m) - float(wall_margin_m)
        unknown = ~np.isfinite(n)
        keep &= unknown | (np.abs(n) <= limit)
        if unknown.any():
            logger.warning("%d row(s) have n_signed = NaN (no centerline configured) — "
                           "the outer (wall) filter is inactive for them", int(unknown.sum()))
    else:
        logger.warning("half_width_m unresolved — the outer (wall) filter is inactive "
                       "for every row")
    return df.loc[keep].reset_index(drop=True)


def feature_matrix(df, feature_set):
    """``(X, y, groups, s_along)`` for one feature set. y = 1 where class == 'object'.

    ``y`` is meaningful only for labeled rows. Task 2's ``all_windows=True`` scoring
    rows carry a blank ``class`` (no ground truth) and encode as ``y = 0`` here — the
    same bit as a real background label. Do not treat ``y`` from unlabeled rows as
    truth (e.g. to compute a metric); it is a filler value, not a background call.
    """
    if feature_set not in FEATURE_SETS:
        raise ValueError(f"feature_set must be one of {sorted(FEATURE_SETS)}, "
                         f"got {feature_set!r}")
    cols = FEATURE_SETS[feature_set]
    missing = [c for c in cols if c not in df.columns]
    if missing:
        raise ValueError(f"feature table is missing column(s): {missing}")
    X = df[cols].to_numpy(float)
    y = (df["class"].astype(str).to_numpy() == "object").astype(int)
    groups = df["group"].astype(str).to_numpy()
    s_along = df["s_along"].to_numpy(float)
    return X, y, groups, s_along


def resolve_half_width(run_dir, config, override=None):
    """``(W, source)`` — ``override`` > run's ``canal_trim.json`` > ``config``.

    The persisted meta wins over config because it is the exact W the run's trim
    actually used. When the two disagree this WARNS and continues — it never fails a
    run (for ``newsite_dirty_0707`` the meta is stale at 8.625 against a true 8.5,
    i.e. 12.5 cm against a 1 m wall margin: noise).
    """
    from zanjerobot.core.canal_trim import load_canal_trim_meta
    cfg_w = float("nan")
    if config is not None:
        cfg_w = float(getattr(config.sidescan, "canal_trim_half_width_m", float("nan")))
    meta = load_canal_trim_meta(run_dir) if run_dir is not None else None
    meta_w = None
    if meta is not None and meta.get("half_width_m") is not None:
        try:
            meta_w = float(meta["half_width_m"])
        except (TypeError, ValueError):
            logger.warning("canal_trim.json half_width_m=%r is not numeric — "
                           "ignoring and falling back to config", meta["half_width_m"])
    if meta_w is not None and np.isfinite(cfg_w) and abs(meta_w - cfg_w) > 1e-6:
        logger.warning("canal_trim.json half_width_m=%.3f disagrees with config %.3f "
                       "— continuing", meta_w, cfg_w)
    if override is not None:
        return float(override), "override"
    if meta_w is not None:
        return meta_w, "canal_trim.json"
    if np.isfinite(cfg_w):
        return cfg_w, "config"
    return float("nan"), "unresolved"
