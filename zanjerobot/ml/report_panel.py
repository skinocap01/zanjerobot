"""The detections panel, as one HTML fragment shared by both reports.

`stages/report.py` renders `05_report/report.html` from a Jinja template;
`notebooks/reprocess.ipynb` cell 30 assembles the self-contained
`report_bundle.html`. Both call this, so the honesty qualifiers are written once and
cannot drift apart.
"""
import html as _html
import json
import math
from pathlib import Path

import pandas as pd

SCOPE_QUALIFIER = {
    "within-survey-spatial":
        "Within-survey spatial generalization: held-out contiguous stretches of the SAME "
        "survey — same water, same day, same sonar settings, same sediment state. "
        "Strictly weaker than leave-one-stretch-out.",
    "across-run":
        "Across-run generalization: each run held out in turn (leave-one-stretch-out).",
    "pooled-spatial":
        "Pooled spatial k-fold: fold k held out contiguous block k of EVERY run. This "
        "is 80/20 rotated on ground rather than at random, so overlapping windows "
        "cannot straddle the boundary — but the same runs appear on both sides, so it "
        "claims 'a new stretch of water we have already surveyed', not 'a new reach'. "
        "Weaker than across-run; read the two together.",
    "chained-spatial":
        "Chained spatial k-fold: the runs were laid end to end in canal order and cut "
        "into k equal lengths, each held out once. Each fold holds out one long "
        "continuous stretch, but no fold holds out a whole run, so it claims 'a new "
        "stretch of water we have already surveyed', not 'a new reach'. Weaker than "
        "across-run; read the two together.",
}

_TOP_COLUMNS = [("p_max", "p max"), ("p_mean", "p mean"), ("n_windows", "windows"),
                ("side", "side"), ("s_along", "s along (m)"),
                ("ground_range", "ground range (m)"),
                ("centroid_lat", "lat"), ("centroid_lon", "lon")]


def _table(headers, rows):
    th = "".join(f'<th style="text-align:left;padding:4px 8px">{_html.escape(h)}</th>'
                 for h in headers)
    trs = "".join("<tr>" + "".join(
        f'<td style="padding:4px 8px">{_html.escape(str(c))}</td>' for c in r) + "</tr>"
        for r in rows)
    return ('<div style="overflow-x:auto"><table style="border-collapse:collapse;'
            f'font-size:13px;white-space:nowrap"><thead><tr style="border-bottom:2px '
            f'solid #ddd">{th}</tr></thead><tbody>{trs}</tbody></table></div>')


def _model_line(model):
    """Which detector made these detections — kind, feature set, feature count.
    ``""`` for a sidecar that records neither (older detections_meta.json)."""
    kind, fset = model.get("kind"), model.get("feature_set")
    if kind is None and fset is None:
        return ""
    n = len(model.get("features") or [])
    return (f'<p>Model: <code>{_html.escape(str(kind or "?"))}</code> on feature set '
            f'<code>{_html.escape(str(fset or "?"))}</code>'
            + (f" ({n} features)" if n else "") + ".</p>")


def detections_panel_html(run_dir, *, top_n=10):
    """HTML fragment for one run's object detections, or ``""`` if it has none —
    including when either file exists but is truncated/corrupt (a crash mid-write,
    a killed process): this degrades to ``""`` rather than taking report
    generation down with it.

    Reads only run-local files (``05_objects/detections.csv`` +
    ``detections_meta.json``), so neither report needs to locate the trained model.
    """
    d = Path(run_dir) / "05_objects"
    csv_path, meta_path = d / "detections.csv", d / "detections_meta.json"
    if not csv_path.exists() or not meta_path.exists():
        return ""
    try:
        dets = pd.read_csv(csv_path)
        meta = json.loads(meta_path.read_text())
    except (pd.errors.EmptyDataError, pd.errors.ParserError, json.JSONDecodeError, OSError):
        return ""
    # Everything model-derived is nested under "model": those metrics are out-of-fold
    # TRAINING performance, not a measurement of this run. Keeping the two apart in the
    # data structure is what stops the panel from presenting one as the other.
    model = meta.get("model") or {}
    scope = (model.get("cv") or {}).get("scope", "?")
    win = (model.get("metrics") or {}).get("window", {})
    obj = (model.get("metrics") or {}).get("object", {})
    g = lambda src, k, default=float("nan"): src.get(k, default)

    run_threshold = g(meta, "threshold", 0.0)
    threshold_source = str(meta.get("threshold_source", "?"))
    train_threshold = g(win, "threshold", float("nan"))

    head = (f'<h2>Detected objects</h2>'
            f'<p><strong>{len(dets)} detected object(s)</strong> — clusters of touching '
            f'windows scoring p &ge; {run_threshold:.3f} '
            f'(from {_html.escape(threshold_source)}; policy '
            f'<code>{_html.escape(str(model.get("threshold_policy", "?")))}</code>, '
            f'min_windows {meta.get("min_windows", "?")}). '
            f'{meta.get("n_scored", "?")} of {meta.get("n_windows", "?")} in-canal windows '
            f'were scorable.</p>'
            + _model_line(model) +
            f'<p style="color:#666;font-size:13px">These are OBJECTS on the canal bed. '
            f'Sediment coverage is measured by the downscan pipeline and is reported '
            f'separately — nothing here is a "% sedimented" figure.</p>')

    # The window precision/recall/F1 below are measured at the TRAINING threshold,
    # not necessarily at run_threshold (e.g. under --threshold). When the two
    # differ, the head states one operating point while the metrics table reports
    # another — call that out explicitly rather than leaving it implicit.
    thr_note = ""
    if isinstance(train_threshold, float) and math.isfinite(train_threshold) and \
            abs(train_threshold - run_threshold) > 1e-9:
        thr_note = (
            '<p style="background:#fde8e8;border-left:4px solid #d9534f;'
            'padding:8px 12px;font-size:13px"><strong>Note:</strong> this run scored at '
            f'threshold {run_threshold:.3f} (from {_html.escape(threshold_source)}), but '
            'the window precision/recall/F1 below were measured at the model\'s '
            f'TRAINING threshold {train_threshold:.3f} — a DIFFERENT operating point.</p>')

    scope_block = (f'<p style="background:#fff8e1;border-left:4px solid #f0ad4e;'
                   f'padding:8px 12px;font-size:13px"><strong>CV scope: '
                   f'{_html.escape(scope)}.</strong> '
                   f'{_html.escape(SCOPE_QUALIFIER.get(scope, ""))} '
                   f'The metrics below were measured on the model\'s TRAINING survey '
                   f'(the run(s) used to fit and cross-validate it), which may differ '
                   f'from the run being reported here. All metrics below are '
                   f'out-of-fold.</p>')

    metrics = _table(
        ["level", "metric", "value"],
        [["window", "PR-AUC (headline at "
          f"{g(win, 'prevalence', float('nan')):.3f} prevalence)", f"{g(win, 'pr_auc'):.3f}"],
         ["window", "ROC-AUC", f"{g(win, 'roc_auc'):.3f}"],
         ["window", "precision / recall / F1",
          f"{g(win, 'precision'):.3f} / {g(win, 'recall'):.3f} / {g(win, 'f1'):.3f}"],
         ["object", "polygon hit rate",
          f"{g(obj, 'hit_rate'):.3f} ({obj.get('n_hit', '?')}/"
          f"{obj.get('n_object_polys', '?')} polygons)"],
         ["object", "polygon hit rate (reachable polygons only)",
          # literal glyph, NOT the '&ge;' entity: _table escapes every cell, so an
          # entity here would double-escape and render as the text '&ge;'
          f"{g(obj, 'hit_rate_reachable'):.3f} ({obj.get('n_hit_reachable', '?')}/"
          f"{obj.get('n_object_polys_reachable', '?')} polygons with "
          f"≥{obj.get('min_windows', '?')} feature windows)"],
         ["object", "false-positive clusters per 100 m",
          f"{g(obj, 'fp_per_100m'):.2f} over {g(obj, 'labeled_extent_m'):.0f} m of "
          f"LABELED extent ({obj.get('n_fp_clusters', '?')} cluster(s))"]])

    # Mark the row matching the model's OWN trained feature_set -- for ANY model,
    # including a hand-feature one, where the marker lands on its own "full"/
    # "acoustic"/"context" row. Without this the saved table reads as three
    # independent candidates rather than "here is what was actually deployed, plus
    # two comparisons".
    own_feature_set = model.get("feature_set")
    abl_rows = [[a.get("feature_set", "?")
                 + (" (this model)" if a.get("feature_set") == own_feature_set else ""),
                 a.get("n_features", "?"),
                 f"{a.get('pr_auc', float('nan')):.3f}",
                 f"{a.get('roc_auc', float('nan')):.3f}",
                 f"{a.get('f1', float('nan')):.3f}"]
                for a in model.get("ablation", [])]
    ablation = _table(["feature set", "n features", "PR-AUC", "ROC-AUC", "F1"], abl_rows)

    top = dets.head(int(top_n))
    top_rows = [[f"{r[k]:.3f}" if isinstance(r[k], float) else r[k] for k, _ in _TOP_COLUMNS]
                for _, r in top.iterrows()] if len(top) else []

    # The operating point is tuned on the same pooled out-of-fold scores the point
    # metrics are measured on. Said HERE, next to the numbers, not left to the
    # thesis text — measured bias on the real corpus: nested per-fold selection
    # moves F1 by about one point (0.870 vs 0.878).
    selection_note = (
        '<p style="color:#666;font-size:13px">The operating threshold (policy '
        f'<code>{_html.escape(str(model.get("threshold_policy", "?")))}</code>) is '
        '<strong>selected in-sample</strong> on the same pooled out-of-fold scores '
        'the precision/recall/F1 above are measured on, which biases those three '
        'numbers optimistically (~1 point of F1 on the training corpus, by nested '
        'selection). PR-AUC and ROC-AUC are threshold-free and unaffected.</p>')
    if model.get("threshold_policy") == "fixed":
        # A fixed threshold is NOT chosen on these scores, so the caveat above would
        # be false. Say where it came from instead.
        selection_note = (
            '<p style="color:#666;font-size:13px">The operating threshold is '
            f'<strong>fixed</strong> at {float(model.get("threshold_fixed", float("nan"))):.3f} '
            '(policy <code>fixed</code>), set from a recall target on the blinded '
            'adjudication grid, not on the training scores above. Precision/recall/F1 '
            'above are the training polygons scored at that threshold. The polygons miss '
            'about half the objects, so these numbers are not what the grid measures. '
            'PR-AUC and ROC-AUC are threshold-free.</p>')

    return (head + thr_note + scope_block
            + "<h3>Metrics</h3>" + metrics + selection_note
            + "<h3>Feature-set ablation</h3>"
            + '<p style="color:#666;font-size:13px">The <code>context</code> row uses only '
              'depth, ground range and distance-from-centerline — where the window sits, '
              'not what the sonar saw. If it scores near <code>full</code>, the headline '
              'reflects where the operator chose to draw. Every hand-feature row here is '
              'fit with the same model kind as the trained detector, for a like-for-like '
              'comparison; the row marked <strong>(this model)</strong> is the feature '
              'set actually deployed.</p>' + ablation
            + f"<h3>Top {min(int(top_n), len(dets))} detection(s)</h3>"
            + _table([label for _, label in _TOP_COLUMNS], top_rows))


NEAR_WALL_NOTE = (
    "The <strong>near-wall</strong> stratum is the band the artifact filter removes "
    "(|n| &gt; W &minus; wall_margin_m), where the canal-wall return counterfeits the "
    "bright&rarr;dark object signature. The detector does <strong>not cover</strong> it, "
    "so its recall there is zero by construction &mdash; that row measures the size of a "
    "blind spot, it is not a detector failure. Its specificity of 1.000 is meaningless "
    "for the same reason and should not be quoted.")


def evaluation_panel_html(run_dir, *, image_mode="link"):
    """HTML fragment for one run's ADJUDICATED confusion matrix, or ``""``.

    Distinct from :func:`detections_panel_html`, which reports what the model did.
    This reports what a human found when scoring the same reach blind, so it is the
    only panel carrying a measurement of the detector rather than a claim by it.

    Degrades to ``""`` on a missing or corrupt file for the same reason the detections
    panel does: a half-written JSON from a killed process must not take report
    generation down with it.
    """
    import base64
    import math

    d = Path(run_dir) / "05_objects"
    path = d / "confusion_matrix.json"
    if not path.exists():
        return ""
    try:
        r = json.loads(path.read_text())
    except (json.JSONDecodeError, OSError):
        return ""
    if "pooled" not in r:
        return ""

    def fmt(v):
        if v is None or (isinstance(v, float) and math.isnan(v)):
            return "&mdash;"
        return f"{v:.3f}" if isinstance(v, float) else str(v)

    blocks = [("pooled", r["pooled"])] + sorted((r.get("by_stratum") or {}).items())
    headers = ["stratum", "TP", "FP", "TN", "FN", "precision", "recall",
               "specificity", "FP/100 m", "unassessable"]
    rows = [[name, b["tp"], b["fp"], b["tn"], b["fn"], fmt(b["precision"]),
             fmt(b["recall"]), fmt(b["specificity"]), fmt(b["fp_per_100m"]),
             f'{b["n_unassessable"]} ({fmt(b.get("unassessable_rate"))})']
            for name, b in blocks]

    parts = [
        "<h2>Detector evaluation (blind manual adjudication)</h2>",
        f'<p>Counts are <strong>cells of {r.get("cell_m", "?")} m</strong> along track, '
        "per side &mdash; not objects. A cell counts as a predicted positive when at "
        "least one detection cluster overlaps it. Verdicts were recorded without sight "
        "of the model&rsquo;s output.</p>",
        _table(headers, rows),
        f'<p style="color:#666;font-size:13px">{NEAR_WALL_NOTE}</p>',
    ]

    ex = (r.get("excluding_straddle") or {}).get("pooled")
    if ex and r.get("n_straddle"):
        parts.append(
            f'<p style="color:#666;font-size:13px">Excluding the '
            f'{r["n_straddle"]} cell(s) flagged <code>straddle</code> &mdash; where the '
            f'verdict turned on an object lying across a cell boundary &mdash; gives '
            f'precision {fmt(ex["precision"])}, recall {fmt(ex["recall"])}. A headline '
            f'that moves little between these is not an artefact of where the grid '
            f'happened to fall.</p>')

    n_unk = r.get("n_unassessable") or 0
    if n_unk:
        adj_n = r.get("n_unassessable_adjacent_to_object", 0)
        rate = r.get("unassessable_adjacent_rate")
        pct = "&mdash;" if rate is None or (isinstance(rate, float) and math.isnan(rate)) \
            else f"{rate * 100:.0f}%"
        parts.append(
            f'<p style="color:#666;font-size:13px"><strong>{adj_n} of {n_unk}</strong> '
            f'unassessable cell(s) ({pct}) touch a cell holding a confirmed object. The '
            f'excluded band abuts the object population, so &ldquo;unassessable&rdquo; '
            f'must not be read as &ldquo;empty&rdquo;.</p>')

    kappa = r.get("kappa")
    if kappa:
        parts.append(
            f'<p style="color:#666;font-size:13px">Inter-annotator agreement on the '
            f'double-adjudicated subset: &kappa; = {fmt(kappa.get("value"))} over '
            f'{kappa.get("n", "?")} cell(s).</p>')

    parts.append(
        '<p style="color:#666;font-size:13px">Adjacent cells are not independent '
        '(2 m windows at 1 m stride), so the Wilson intervals in '
        '<code>confusion_matrix.json</code> read slightly tight. Accuracy is omitted: '
        'at this prevalence, calling everything background scores well.</p>')

    fig = d / "fig_detector.png"
    if fig.exists():
        if image_mode == "embed":
            src = ("data:image/png;base64,"
                   + base64.b64encode(fig.read_bytes()).decode())
        else:
            src = "../05_objects/fig_detector.png"
        parts.append(f'<img src="{src}" alt="Labels and detections on the canal frame" '
                     'style="max-width:100%;height:auto;border:1px solid #ddd">')
    return "".join(parts)
