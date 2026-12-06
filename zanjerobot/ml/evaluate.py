"""Honest evaluation of the object detector.

Every number here comes from OUT-OF-FOLD predictions — never from a model scoring its
own training rows. Accuracy is deliberately absent: at ~10% prevalence "always
background" scores 90%, so PR-AUC is the headline and the operating point is stated.
"""
import numpy as np
import pandas as pd

from zanjerobot.ml import dataset
from zanjerobot.ml import detect

POLICIES = ("max_f1", "recall_at_least", "fixed")


def cluster_ids(label_id):
    """Bootstrap cluster ids from ``label_id``: the polygon id where >= 0, a unique
    singleton id per row where -1.

    A -1 means the window matched no drawn polygon. Pooling those into one cluster would
    make the bootstrap resample them all-or-nothing and wildly inflate the interval, so
    each becomes its own cluster — the conservative reading is that they are independent
    of each other, which for background far from any label is close enough.
    """
    lab = np.asarray(label_id, dtype=int)
    out = lab.copy()
    nxt = int(lab.max()) + 1 if lab.size else 0
    for i in np.where(lab < 0)[0]:
        out[i] = nxt
        nxt += 1
    return out


def bootstrap_metric(y, p, clusters, *, metric=None, n_boot=1000, alpha=0.05, seed=0):
    """Cluster-bootstrap confidence interval for a threshold-free metric.

    Resamples whole CLUSTERS with replacement and takes every row belonging to each, so
    within-cluster correlation is preserved because the cluster moves as a unit.

    **Why not resample rows.** Windows overlap 50% in both axes, so one drawn object
    yields ~7 near-identical rows. Resampling rows pretends those are 7 independent
    observations. Measured on the corpus that makes the interval 5.2x too narrow:
    0.242-0.287 by row against 0.150-0.391 by polygon. Under the naive interval the
    model looks like a clear improvement on the previously recorded 0.187; under the
    honest one, 0.187 lies inside the interval and no such claim is available.

    ``clusters`` is the independent unit — use :func:`cluster_ids` on ``label_id`` for
    the per-object interval, or the ``group`` column for the per-run one. Per-run is what
    leave-one-run-out's claim strictly implies, but with 4 runs it is too wide to be
    useful; report it as the limit, not as the working interval.

    This holds the model FIXED and resamples the evaluation only, so it is the
    uncertainty of the performance estimate given this model — not the variance of
    refitting, which would need the whole pipeline inside the loop.

    Resamples whose draw is single-class are skipped (the metric is undefined there);
    ``n_used`` reports how many contributed. Returns ``{"point", "lo", "hi", "n_boot",
    "n_used", "n_clusters", "alpha"}``, with NaN bounds when nothing usable survived.
    """
    from sklearn.metrics import average_precision_score

    metric = average_precision_score if metric is None else metric
    y = np.asarray(y, int)
    p = np.asarray(p, float)
    ok = np.isfinite(p)
    y, p = y[ok], p[ok]
    clusters = np.asarray(clusters)[ok]

    point = float(metric(y, p)) if np.unique(y).size >= 2 else float("nan")
    keys, inv = np.unique(clusters, return_inverse=True)
    rows_by_cluster = [np.where(inv == k)[0] for k in range(len(keys))]

    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(int(n_boot)):
        pick = rng.integers(0, len(keys), len(keys))
        sel = np.concatenate([rows_by_cluster[k] for k in pick])
        if np.unique(y[sel]).size < 2:
            continue
        vals.append(float(metric(y[sel], p[sel])))

    if not vals:
        lo = hi = float("nan")
    else:
        lo, hi = (float(v) for v in np.percentile(vals, [100 * alpha / 2,
                                                        100 * (1 - alpha / 2)]))
    return {"point": point, "lo": lo, "hi": hi, "n_boot": int(n_boot),
            "n_used": len(vals), "n_clusters": int(len(keys)), "alpha": float(alpha)}


def window_metrics(y, p, threshold):
    """PR-AUC (headline), precision / recall / F1 at ``threshold``, ROC-AUC secondary.

    Rows with a non-finite ``p`` (never held out by any fold, or degenerate features)
    are excluded rather than counted as misses — ``n`` reports how many actually scored.
    """
    from sklearn.metrics import (average_precision_score, f1_score, precision_score,
                                 recall_score, roc_auc_score)
    y = np.asarray(y, int); p = np.asarray(p, float)
    m = np.isfinite(p)
    y, p = y[m], p[m]
    out = {"n": int(y.size), "threshold": float(threshold),
           "prevalence": float(y.mean()) if y.size else float("nan")}
    if y.size == 0 or np.unique(y).size < 2:
        out.update({k: float("nan") for k in
                    ("pr_auc", "roc_auc", "precision", "recall", "f1")})
        return out
    yhat = (p >= float(threshold)).astype(int)
    out.update({"pr_auc": float(average_precision_score(y, p)),
                "roc_auc": float(roc_auc_score(y, p)),
                "precision": float(precision_score(y, yhat, zero_division=0)),
                "recall": float(recall_score(y, yhat, zero_division=0)),
                "f1": float(f1_score(y, yhat, zero_division=0))})
    return out


def nested_predictions(y, oof_p_nested, folds):
    """Per-row 0/1 decisions, each taken at the threshold of the fold that TESTED it.

    Returns ``-1`` for a row no fold scored (never held out, or degenerate features),
    so callers exclude it rather than silently count it as a miss — the same rule
    :func:`window_metrics` applies to a non-finite ``p``.

    This assembly is what makes precision/recall free of threshold-selection bias:
    fold k's threshold was fit on rows outside fold k's test set (see
    ``model.fit_calibrated``), so no decision here was tuned on the row it decides.
    """
    p = np.asarray(oof_p_nested, float)
    yhat = np.full(len(np.asarray(y)), -1, dtype=int)
    for f in folds:
        idx = np.asarray(f.test_idx, int)
        if idx.size == 0:
            continue
        ok = idx[np.isfinite(p[idx])]
        yhat[ok] = (p[ok] >= float(f.threshold)).astype(int)
    return yhat


def nested_window_metrics(y, oof_p_nested, folds):
    """Window metrics at per-fold operating points.

    PR-AUC and ROC-AUC are threshold-free and come from the scores directly;
    precision/recall/F1 come from the assembled per-fold decisions. ``thresholds``
    holds the values actually used. ``threshold`` is their MEDIAN and exists only
    because ``_fmt_window`` and ``report_panel.detections_panel_html`` both index this
    key — no decision above was taken at it.
    """
    from sklearn.metrics import average_precision_score, roc_auc_score
    y = np.asarray(y, int)
    p = np.asarray(oof_p_nested, float)
    yhat = nested_predictions(y, p, folds)
    m = yhat >= 0
    thrs = [float(f.threshold) for f in folds if np.isfinite(f.threshold)]
    out = {"n": int(m.sum()), "threshold_mode": "nested-per-fold",
           "n_folds": int(len(folds)), "thresholds": thrs,
           "threshold": float(np.median(thrs)) if thrs else float("nan"),
           "prevalence": float(y[m].mean()) if m.any() else float("nan")}
    if not m.any() or np.unique(y[m]).size < 2:
        out.update({k: float("nan") for k in
                    ("pr_auc", "roc_auc", "precision", "recall", "f1")})
        out.update({"tp": 0, "fp": 0, "fn": 0})
        return out
    tp = int(((yhat == 1) & (y == 1) & m).sum())
    fp = int(((yhat == 1) & (y == 0) & m).sum())
    fn = int(((yhat == 0) & (y == 1) & m).sum())
    prec = tp / (tp + fp) if (tp + fp) else 0.0
    rec = tp / (tp + fn) if (tp + fn) else 0.0
    out.update({"pr_auc": float(average_precision_score(y[m], p[m])),
                "roc_auc": float(roc_auc_score(y[m], p[m])),
                "precision": float(prec), "recall": float(rec),
                "f1": float(2 * prec * rec / (prec + rec)) if (prec + rec) else 0.0,
                "tp": tp, "fp": fp, "fn": fn})
    return out


def choose_threshold(y, p, policy, *, recall_at_least=0.8, fixed=None):
    """Operating point from the out-of-fold PR curve.

    ``max_f1`` is the default; ``recall_at_least`` takes the highest-precision threshold
    that still meets the recall floor. This is a SCREENING tool — a missed object costs
    more than an operator dismissing a marker — so both points are reported together
    and the choice stays visible instead of buried.

    ``fixed`` returns ``fixed`` and ignores ``y``/``p``: the value is set OUTSIDE
    training. Since 2026-10-04 that is the blinded adjudication grid, because the
    polygons the other two policies read miss about half the objects, which pushes
    their threshold high (scratch/2026-10-04-tile3-comparisons/threshold_sweep.py).
    """
    from sklearn.metrics import precision_recall_curve
    if policy not in POLICIES:
        raise ValueError(f"policy must be one of {POLICIES}, got {policy!r}")
    if policy == "fixed":
        if fixed is None or not np.isfinite(fixed) or not 0.0 < float(fixed) < 1.0:
            raise ValueError("threshold_policy 'fixed' needs objects.threshold_fixed, a "
                             f"probability strictly between 0 and 1; got {fixed!r}")
        return float(fixed)
    y = np.asarray(y, int); p = np.asarray(p, float)
    m = np.isfinite(p)
    y, p = y[m], p[m]
    if y.size == 0 or np.unique(y).size < 2:
        return 0.5
    prec, rec, thr = precision_recall_curve(y, p)
    prec, rec = prec[:-1], rec[:-1]              # curve has one more point than thresholds
    if thr.size == 0:
        return 0.5
    if policy == "max_f1":
        f1 = 2.0 * prec * rec / np.clip(prec + rec, 1e-12, None)
        return float(thr[int(np.argmax(f1))])
    ok = np.where(rec >= float(recall_at_least))[0]
    if ok.size == 0:
        return float(thr.min())
    return float(thr[ok[int(np.argmax(prec[ok]))]])


def covered_extent_m(s_along, window_m=2.0):
    """Length of the UNION of per-window along-track intervals ``[s - w/2, s + w/2]``.

    The denominator for false-positives-per-100 m. Not ``max - min``: the labeled
    stretches have real gaps in them, and charging false positives against water that
    was never labeled would understate the rate.
    """
    s = np.asarray(s_along, float)
    s = np.sort(s[np.isfinite(s)])
    if s.size == 0:
        return 0.0
    half = float(window_m) / 2.0
    lo, hi = s - half, s + half
    total = 0.0
    cur_lo, cur_hi = lo[0], hi[0]
    for a, b in zip(lo[1:], hi[1:]):
        if a > cur_hi:
            total += cur_hi - cur_lo
            cur_lo, cur_hi = a, b
        else:
            cur_hi = max(cur_hi, b)
    return float(total + cur_hi - cur_lo)


def object_metrics(df, p, threshold, *, label_polys, min_windows=2, window_m=2.0):
    """Cluster-level truth: polygon hit rate and false-positive clusters per 100 m.

    202 object ROWS come from 49 object POLYGONS at ~4 correlated windows each, so
    window metrics overstate the effective N (~49) even with an honest split. A polygon
    is HIT when at least one of a detection cluster's MEMBER window centroids falls
    inside it — not the cluster's probability-weighted centroid, which for a thin or
    concave polygon can fall OUTSIDE it and would then double-penalize one genuine
    detection as a miss AND a false positive. A detection with no member window in
    any object polygon is a false positive. The object-over-background precedence is
    subsystem 3's, reused per member (decision 9).

    ``fp_per_100m`` is normalized by the along-track extent COVERED BY LABELED WINDOWS
    THAT WERE ACTUALLY SCORED (finite ``p``) — outside the polygons there is no ground
    truth, and on a window that no fold held out (or whose features were degenerate) a
    false positive is impossible, so its metres must not dilute the rate. The
    denominator is returned alongside the rate so it is always printed with it.

    ``hit_rate`` (= ``n_hit / n_object_polys``) counts EVERY object polygon in the
    label store, including ones with fewer than ``min_windows`` feature rows in
    ``df`` at all — ``cluster_windows`` can never turn those into a detection
    (decision 8: a detection is a cluster of >= ``min_windows`` touching windows),
    so they are structurally unhittable no matter how good the model is, and
    counting them makes the metric read worse than the detector can possibly be.
    ``hit_rate_reachable`` / ``n_object_polys_reachable`` restrict the denominator
    to polygons with >= ``min_windows`` rows present in ``df`` (regardless of
    score or threshold) — the polygons a detection could in principle hit. Both
    are returned; neither replaces the other, so the gap between them is visible
    and explainable rather than baked silently into one number.
    """
    from zanjerobot.core.object_features import label_index_for_centroid
    dets = detect.cluster_windows(df, p, threshold, min_windows=min_windows)
    object_ids = [i for i, poly in enumerate(label_polys) if poly["cls"] == "object"]
    lat_arr = df["centroid_lat"].to_numpy(float)
    lon_arr = df["centroid_lon"].to_numpy(float)
    hit_ids, n_fp = set(), 0
    for _, r in dets.iterrows():
        members = [int(k) for k in str(r["window_idx"]).split(",")]
        owned = {label_index_for_centroid(lat_arr[k], lon_arr[k], label_polys)
                 for k in members}
        hits = {i for i in owned if i is not None and label_polys[i]["cls"] == "object"}
        if hits:
            hit_ids |= hits
        else:
            n_fp += 1
    poly_window_counts = {i: 0 for i in object_ids}
    for lat_i, lon_i in zip(lat_arr, lon_arr):
        idx = label_index_for_centroid(lat_i, lon_i, label_polys)
        if idx is not None and idx in poly_window_counts:
            poly_window_counts[idx] += 1
    reachable_ids = [i for i in object_ids if poly_window_counts[i] >= int(min_windows)]
    scored = np.isfinite(np.asarray(p, float))
    extent = covered_extent_m(df["s_along"].to_numpy(float)[scored], window_m)
    return {"n_object_polys": len(object_ids),
            "n_hit": len(hit_ids),
            "hit_rate": (len(hit_ids) / len(object_ids)) if object_ids else float("nan"),
            "n_object_polys_reachable": len(reachable_ids),
            # Numerator restricted to the SAME set as the denominator: the member
            # rule can genuinely hit an unreachable polygon (its lone window joins
            # a neighbour's cluster) — that counts in hit_rate, but counting it
            # here produced 31/30 on the real corpus. n_hit_reachable is returned
            # so consumers print the fraction the rate is actually computed from.
            "n_hit_reachable": len(hit_ids & set(reachable_ids)),
            "hit_rate_reachable": (len(hit_ids & set(reachable_ids)) / len(reachable_ids))
                                  if reachable_ids else float("nan"),
            "n_detections": int(len(dets)),
            "n_fp_clusters": int(n_fp),
            "labeled_extent_m": float(extent),
            "fp_per_100m": float(100.0 * n_fp / extent) if extent > 0 else float("nan"),
            "min_windows": int(min_windows)}


def ablation_table(df, split, *, kinds=("lda",), feature_sets=("full", "acoustic", "context"),
                   policy="max_f1", recall_at_least=0.8, balanced_weights=False,
                   fixed=None):
    """One out-of-fold row per (kind, feature_set). The three hand sets (full,
    acoustic, context) are ALWAYS reported; callers may append the model's own
    feature_set (e.g. "vgg19") as a further entry in ``feature_sets`` when it is not
    already one of the three -- train-detector does this (zanjerobot/cli.py's
    ``_ablation_sets``) so the saved table always includes a row for whatever the
    model actually trained on, not just the three hand sets.

    The ablation is not an optional extra pass: ``ground_range`` alone reaches AUC 0.750
    because object labels were drawn further from nadir than background ones, so a
    context-only model landing near the full model would mean the headline number
    reflects labeling habit rather than acoustics.

    This is a DIAGNOSTIC pass over ``df`` as given, independent of whatever non-finite
    drop the caller already applied to ITS OWN training columns (e.g. train-detector
    drops rows non-finite in a vgg19 model's v000..v511 only) — so each feature set here
    drops its own non-finite rows and reports how many, rather than assuming ``df`` is
    already clean for every hand-feature set too.
    """
    from zanjerobot.ml.cv import Split
    from zanjerobot.ml.model import fit_calibrated
    rows = []
    for kind in kinds:
        for fs in feature_sets:
            cols = dataset.FEATURE_SETS[fs]
            X, y, _, _ = dataset.feature_matrix(df, fs)
            finite = np.isfinite(X).all(axis=1)
            n_dropped = int((~finite).sum())
            if finite.all():
                # Exactly the prior code path -- byte-identical numbers for every
                # existing hand-feature model, none of which ever hit this branch.
                fit_X, fit_y, fit_split = X, y, split
            else:
                newidx = np.cumsum(finite) - 1
                new_folds = [(newidx[tr[finite[tr]]], newidx[te[finite[te]]])
                             for tr, te in split.folds]
                fit_split = Split(folds=new_folds, mode=split.mode, scope=split.scope,
                                  meta=split.meta)
                fit_X, fit_y = X[finite], y[finite]
            det = fit_calibrated(fit_X, fit_y, fit_split, kind=kind,
                                 balanced_weights=balanced_weights, feature_names=cols)
            m = det.oof_mask
            thr = choose_threshold(fit_y[m], det.oof_p[m], policy,
                                   recall_at_least=recall_at_least, fixed=fixed)
            rows.append({"kind": kind, "feature_set": fs, "n_features": len(cols),
                         "scope": split.scope, "n_dropped_nonfinite": n_dropped,
                         **window_metrics(fit_y[m], det.oof_p[m], thr)})
    return pd.DataFrame(rows)
