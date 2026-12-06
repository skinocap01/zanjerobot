"""Detections: connected clusters of above-threshold windows, and run scoring.

Windows overlap 50% in both axes, so one object lights up roughly four of them. A
per-window count would quadruple-count every object, and "hit rate" / "false positives
per 100 m" are only definable on clusters — so a DETECTION is a cluster, and the map
gets one countable marker per object rather than a smear (decision 8).
"""
import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

DETECTION_COLUMNS = ["run", "side", "n_windows", "p_max", "p_mean",
                     "centroid_lat", "centroid_lon", "s_along", "s_min", "s_max",
                     "ground_range", "gr_min", "gr_max", "window_idx"]


def _components(ping_lo, ping_hi, samp_lo, samp_hi):
    """Union-find over interval overlap; returns a component root per row.

    Two windows are adjacent when their PING intervals and their SAMPLE-column
    intervals both overlap or touch. Sweeping in ping_lo order keeps the candidate
    set to windows that can still overlap, so this stays near-linear even on the
    ~18k-window whole-run table.
    """
    n = len(ping_lo)
    parent = np.arange(n)

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return int(a)

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[max(ra, rb)] = min(ra, rb)

    active = []
    for i in np.argsort(ping_lo, kind="stable"):
        i = int(i)
        # Anything whose ping interval already ended before this window starts can
        # never overlap this or any later window (ping_lo only increases from here),
        # so dropping it now is what keeps the active set — and this loop — small.
        active = [j for j in active if ping_hi[j] >= ping_lo[i]]
        for j in active:
            if samp_lo[j] <= samp_hi[i] and samp_lo[i] <= samp_hi[j]:
                union(i, j)
        active.append(i)
    return np.array([find(i) for i in range(n)], dtype=int)


def cluster_windows(df, p, threshold, *, min_windows=2):
    """Above-threshold windows -> one row per connected cluster, within (run, side).

    ``min_windows`` (default 2) suppresses isolated single-window hits; it is a
    reported knob, not a hidden constant. Non-finite ``p`` (a window whose features
    were degenerate) is ignored rather than treated as a miss.

    Centroid lat/lon (and s_along, ground_range) are probability-weighted means of
    the member windows, so a stronger detection inside a cluster pulls the marker
    toward it. If every member's p happens to be exactly 0 (threshold <= 0, an
    unusual call), the weighted mean is undefined, so this falls back to the plain
    mean rather than dividing by zero or silently collapsing to 0.0.

    ``threshold`` is a scalar, or one value per window (a chain model judges each
    window against the threshold of the fold that scored it); a NaN threshold never
    fires.

    CONTRACT: the returned frame is sorted by ``p_max`` descending. This is
    guaranteed, not incidental — ``report_panel.py``'s "Top N detections" table
    relies on it to show the strongest detections first without re-sorting.
    """
    p = np.asarray(p, float)
    thr = np.broadcast_to(np.asarray(threshold, float), p.shape)
    with np.errstate(invalid="ignore"):
        hot = np.where(np.isfinite(p) & (p >= thr))[0]
    rows = []
    if hot.size:
        sub = df.iloc[hot].reset_index(drop=True)
        ph = p[hot]
        for (run, side), pos in sub.groupby(["run", "side"], sort=True).indices.items():
            pos = np.asarray(pos, dtype=int)
            g = sub.iloc[pos]
            roots = _components(g["ping_start"].to_numpy(int), g["ping_end"].to_numpy(int),
                                g["samp_start"].to_numpy(int), g["samp_end"].to_numpy(int))
            for r in np.unique(roots):
                m = np.where(roots == r)[0]
                if len(m) < int(min_windows):
                    continue
                w = ph[pos][m]
                sel = g.iloc[m]
                wsum = float(w.sum())
                if wsum > 0:
                    wavg = lambda col: float((sel[col].to_numpy(float) * w).sum() / wsum)
                else:
                    wavg = lambda col: float(sel[col].to_numpy(float).mean())
                rows.append({
                    "run": run, "side": side, "n_windows": int(len(m)),
                    "p_max": float(w.max()), "p_mean": float(w.mean()),
                    "centroid_lat": wavg("centroid_lat"), "centroid_lon": wavg("centroid_lon"),
                    "s_along": wavg("s_along"),
                    "s_min": float(sel["s_along"].min()), "s_max": float(sel["s_along"].max()),
                    "ground_range": wavg("ground_range"),
                    "gr_min": float(sel["ground_range"].min()),
                    "gr_max": float(sel["ground_range"].max()),
                    "window_idx": ",".join(str(int(i)) for i in np.sort(hot[pos][m])),
                })
    out = pd.DataFrame(rows, columns=DETECTION_COLUMNS)
    return out.sort_values("p_max", ascending=False).reset_index(drop=True)


def detections_geojson(detections_df):
    """A ``FeatureCollection`` of ``Point``s — the map layer's input.

    Coordinates are ``[lon, lat]`` (GeoJSON order, not the lat/lon a human would say).
    """
    feats = []
    for _, r in detections_df.iterrows():
        feats.append({
            "type": "Feature",
            "geometry": {"type": "Point",
                         "coordinates": [float(r["centroid_lon"]), float(r["centroid_lat"])]},
            "properties": {"p_max": float(r["p_max"]), "p_mean": float(r["p_mean"]),
                           "n_windows": int(r["n_windows"]), "side": str(r["side"]),
                           "s_along": float(r["s_along"]),
                           "ground_range": float(r["ground_range"])},
        })
    return {"type": "FeatureCollection", "features": feats}


def score_run(run_dir, model_path, *, config, threshold=None, half_width_m=None,
              fold_group=None):
    """Score one run's window table and cluster the hits. ``(windows, detections, info)``.

    Reads ``<run_dir>/05_objects/windows.csv`` — written by
    ``extract-features --all-windows``, so training and scoring windows come out of the
    same geometry code path (decision 1). The artifact filter parameters come from the
    MODEL SIDECAR, not from config: the model is only valid on the domain it was trained
    on, and that domain travels with it. ``W`` still resolves per-run, because each run
    recorded the half-width its own trim used.

    Windows whose features are not all finite (degenerate slivers where GLCM cannot be
    computed) get ``p_object = NaN`` rather than being silently dropped or scored on
    garbage; clustering ignores them.

    This function only READS ``windows.csv`` — it never writes it. The returned
    ``windows`` frame is the POST-artifact-filter subset with ``p_object`` attached;
    a caller that writes it back to the same ``windows.csv`` path would silently
    destroy the rows the filter excluded, which a later call with a wider
    ``half_width_m`` could otherwise have recovered. Callers must write it to a
    different path (``detect-objects`` uses ``windows_scored.csv``).

    This is a SCORING path: ``windows.csv`` carries a ``class`` column (blank for
    every unlabeled row that ``--all-windows`` wrote) purely because it shares the
    feature-table schema, but it is never read here. Scoring rows have no ground
    truth — only the feature columns named in the model sidecar are used to build X.

    WINDOWING PROVENANCE: if the model sidecar carries a ``windowing`` block
    (recorded by ``train-detector`` from the corpus's ``windows_meta.json``) and
    ``win_csv``'s own sidecar (``<win_csv's dir>/windows_meta.json``, written by
    ``extract-features``) exists, the two are compared and a mismatch raises —
    scale-dependent features (``shadow_run_m``, ``frac_below``, ``glcm_*``) are
    silently mis-scaled if ``windows.csv`` was extracted at a different
    ``--window-m``/``--range-m``/``--stride-frac``/``--nadir-blank-m``/
    ``--k-shadow``/``--glcm-levels``/``--glcm-distance`` than the model trained on.
    Either side missing the record (tables/models built before this check existed)
    is NOT an error — there is nothing to compare, so scoring proceeds, with a
    warning logged when the model has a record to check but the table doesn't.
    """
    from zanjerobot.ml import dataset as _ds
    from zanjerobot.ml import model as _model
    run_dir = Path(run_dir)
    win_csv = run_dir / "05_objects" / "windows.csv"
    if not win_csv.exists():
        raise FileNotFoundError(
            f"{win_csv} not found — build the scoring table first:\n"
            f"  zanjerobot extract-features --run-dir {run_dir} --labels labels/labels.geojson "
            f"--config zanjerobot_config.yaml --all-windows --out {win_csv}")
    # keep_default_na=False, na_values=[""]: without this, pandas turns the blank
    # class/group `--all-windows` wrote into inconsistent NaN/"nan" string forms
    # depending on dtype inference. Not that it matters for scoring — see the
    # docstring above, this path never reads class/group — but it keeps windows.csv
    # round-tripping identically to how extract-features and train-detector read it.
    df = pd.read_csv(win_csv, keep_default_na=False, na_values=[""])
    detector, meta = _model.load(model_path)

    # Which fit actually scores these rows. A run that was IN the training corpus must
    # be scored by the fold that HELD IT OUT, or the resulting detection map is
    # in-sample and cannot be presented as a generalization result. Falling back to the
    # base model is safe for a genuinely new run but must be visible, so the choice
    # travels in `info` and on into detections_meta.json.
    scorer, scored_by, fold_threshold = detector, "base-model", None
    # A CHAIN model has no fold that held a whole run out, but it does record which
    # stretch each fold held out. For a run in its chain, every window is scored by the
    # fold whose stretch contains it — see the chain branch below.
    cvm = meta.get("cv") or {}
    chain = cvm.get("chain")
    by_chain = (fold_group is not None and chain is not None
                and str(fold_group) in chain["chain_layout"]["runs"])
    if by_chain:
        scored_by = "chain-folds"
    elif fold_group is not None:
        try:
            fold = _model.fold_model_for_group(detector, fold_group)
        except KeyError:
            logger.warning(
                "no fold held out %r — scoring with the base model, which saw every "
                "training row. This is IN-SAMPLE for any run that was in the corpus.",
                fold_group)
        else:
            scorer, scored_by = fold, f"fold:{fold_group}"
            fold_threshold = float(fold.threshold)

    feats = list(meta["features"])
    model_windowing = meta.get("windowing")
    if model_windowing:
        win_meta_path = win_csv.parent / "windows_meta.json"
        if win_meta_path.exists():
            run_windowing = json.loads(win_meta_path.read_text())
            mismatches = {k: (v, run_windowing.get(k)) for k, v in model_windowing.items()
                         if run_windowing.get(k) != v}
            if mismatches:
                raise ValueError(
                    f"windowing geometry mismatch between {win_csv} and the model at "
                    f"{model_path}: {mismatches} (model: recorded, table: actual). "
                    f"Re-extract {win_csv} with the same --window-m/--range-m/"
                    "--stride-frac/--nadir-blank-m/--k-shadow/--glcm-levels/"
                    "--glcm-distance the model was trained on, or re-train against "
                    "this table's geometry.")
        else:
            logger.warning(
                "%s has no windows_meta.json (built before windowing provenance was "
                "recorded) — cannot verify it matches the geometry %s was trained on. "
                "Scoring without the check.", win_csv, model_path)

    W, src = _ds.resolve_half_width(run_dir, config, override=half_width_m)
    filt = meta.get("filters")
    if filt is None or "min_ground_range_m" not in filt or "wall_margin_m" not in filt:
        raise ValueError(
            f"model sidecar for {model_path} is missing filters "
            "(min_ground_range_m, wall_margin_m) — cannot score without them. "
            "Re-train with the current train-detector, which always writes them.")
    n_before = len(df)
    df = _ds.artifact_filter(df, min_ground_range_m=filt["min_ground_range_m"],
                             wall_margin_m=filt["wall_margin_m"], half_width_m=W)
    # VGG19 models read their features from the run's embedding file, joined by key into
    # a SEPARATE frame: the returned table (-> windows_scored.csv) keeps its own columns.
    # Joined AFTER artifact_filter (which drops rows and resets the index) so feat_df's
    # rows line up with df's — joining before would leave X built from the pre-filter
    # row set while every downstream array (finite, p, chain folds) sizes off len(df).
    from zanjerobot.ml.embeddings import (needs_embeddings, reembedded_since_training,
                                      with_model_features)
    feat_df = with_model_features(df, feats, lambda _r: run_dir, strict=False)
    # H2: warn, never refuse, when this run's embeddings were re-embedded after the
    # model was trained on them -- scores would then differ slightly from the
    # features the model actually learned. Key always present, None when there is
    # nothing to warn about (including every hand-feature model).
    embedding_warning = (reembedded_since_training(meta, run_dir.name, run_dir)
                         if needs_embeddings(feats) else None)
    missing = [c for c in feats if c not in feat_df.columns]
    if missing:
        raise ValueError(
            f"feature-list mismatch: {win_csv} is missing {missing}, which this model "
            "was trained on. Re-extract the window table, or re-train.")
    X = feat_df[feats].to_numpy(float)
    finite = np.isfinite(X).all(axis=1)
    p = np.full(len(df), np.nan)
    extra = {}
    if by_chain:
        from zanjerobot.ml.cv import chain_fold_of
        fold = chain_fold_of(chain, np.full(len(df), str(fold_group)),
                             df["s_along"].to_numpy(float),
                             buffer_m=float(cvm.get("buffer_m", 0.0)))
        for k, f in enumerate(detector.folds):
            m = finite & (fold == k)
            if m.any():
                p[m] = f.predict_proba(X[m])
        # Withheld, not scored in-sample: these sit within the CV buffer of a cut,
        # right against the neighbouring fold's training ground.
        withheld = finite & (fold < 0)
        used = sorted({int(k) for k in fold[finite & (fold >= 0)]})
        fold_thr = {k: float(detector.folds[k].threshold) for k in used}
        per_window = np.array([fold_thr.get(int(k), np.nan) for k in fold])
        extra = {"n_withheld_near_cut": int(withheld.sum()), "fold_thresholds": fold_thr}
        finite = finite & ~withheld
    elif finite.any():
        p[finite] = scorer.predict_proba(X[finite])
    df = df.assign(p_object=p)
    # Precedence: explicit override, then the scoring fold's own operating point (fit
    # without this run's rows), then the sidecar's deployment threshold. A chain run
    # uses EACH window's fold threshold; the scalar recorded is the fold covering the
    # most scored windows, for display only, and the source says so.
    threshold_source = None
    if threshold is not None:
        thr = thr_hits = float(threshold)
        threshold_source = "override"
    elif by_chain and extra["fold_thresholds"]:
        thr_hits = per_window
        counts = {k: int(((fold == k) & finite).sum()) for k in extra["fold_thresholds"]}
        thr = extra["fold_thresholds"][max(counts, key=counts.get)]
        threshold_source = "chain-folds (per window)"
    elif fold_threshold is not None and np.isfinite(fold_threshold):
        thr = thr_hits = fold_threshold
    else:
        thr = thr_hits = float(meta["threshold"])
    min_windows = int(meta.get("min_windows", 2))
    dets = cluster_windows(df, p, thr_hits, min_windows=min_windows)
    info = {"threshold": thr, "scored_by": scored_by, "half_width_m": None if not np.isfinite(W) else float(W),
            "half_width_source": src, "n_windows": int(n_before),
            "n_scored": int(finite.sum()),
            "n_undecidable": int((~np.isfinite(X).all(axis=1)).sum()),
            "min_windows": min_windows, "embedding_warning": embedding_warning, **extra}
    if threshold_source is not None:
        info["threshold_source"] = threshold_source
    return df, dets, info
