import json

import pandas as pd

from zanjerobot.ml.report_panel import detections_panel_html


def _run(tmp_path, n_dets=2, scope="within-survey-spatial", threshold=0.42,
        threshold_source="sidecar", feature_set="full"):
    d = tmp_path / "05_objects"
    d.mkdir(parents=True)
    pd.DataFrame({
        "run": ["r"] * n_dets, "side": ["port", "starboard"][:n_dets],
        "n_windows": [4, 2][:n_dets], "p_max": [0.91, 0.62][:n_dets],
        "p_mean": [0.80, 0.55][:n_dets],
        "centroid_lat": [33.0, 33.01][:n_dets], "centroid_lon": [-112.0, -112.0][:n_dets],
        "s_along": [12.5, 480.0][:n_dets], "s_min": [11.0, 479.0][:n_dets],
        "s_max": [14.0, 481.0][:n_dets], "ground_range": [3.3, 4.3][:n_dets],
        "gr_min": [2.3, 3.3][:n_dets], "gr_max": [4.3, 5.3][:n_dets],
        "window_idx": ["1,2,3,4", "9,10"][:n_dets],
    }).to_csv(d / "detections.csv", index=False)
    (d / "detections_meta.json").write_text(json.dumps({
        # Model-derived values are nested under "model" so nothing in this per-run file
        # can be misread as a measurement OF this run. Everything under "model.metrics"
        # is out-of-fold TRAINING performance, possibly from a different survey.
        "model": {
            "kind": "lda", "feature_set": feature_set, "threshold_policy": "max_f1",
            "cv": {"mode": "s_along-blocks", "scope": scope, "n_folds": 4},
            "filters": {"min_ground_range_m": 2.3, "wall_margin_m": 1.0},
            "metrics": {"window": {"pr_auc": 0.81, "roc_auc": 0.95, "precision": 0.7,
                                   "recall": 0.66, "f1": 0.68, "n": 1907,
                                   "prevalence": 0.101, "threshold": 0.42, "scope": scope},
                        "object": {"hit_rate": 0.63, "n_hit": 31, "n_object_polys": 49,
                                   "n_object_polys_reachable": 40,
                                   "n_hit_reachable": 30,
                                   "hit_rate_reachable": 30 / 40,
                                   "n_detections": 40, "n_fp_clusters": 9,
                                   "labeled_extent_m": 640.0, "fp_per_100m": 1.4,
                                   "min_windows": 2, "scope": scope}},
            "ablation": [{"feature_set": "full", "n_features": 20, "pr_auc": 0.81,
                          "roc_auc": 0.95, "f1": 0.68},
                         {"feature_set": "acoustic", "n_features": 17, "pr_auc": 0.79,
                          "roc_auc": 0.94, "f1": 0.66},
                         {"feature_set": "context", "n_features": 3, "pr_auc": 0.41,
                          "roc_auc": 0.76, "f1": 0.35}],
        },
        # Genuinely run-specific:
        "threshold": threshold, "threshold_source": threshold_source, "min_windows": 2,
        "n_windows": 18480, "n_scored": 18400, "n_undecidable": 80, "n_detections": n_dets,
    }))
    return tmp_path


def test_panel_reports_count_metrics_scope_and_ablation(tmp_path):
    html = detections_panel_html(_run(tmp_path))
    assert "2 detected object" in html
    assert "within-survey-spatial" in html
    assert "same water, same day" in html          # the qualifier travels with the scope
    assert "0.81" in html and "0.63" in html       # PR-AUC and hit rate
    assert "1.40" in html and "640" in html        # FP/100 m printed WITH its denominator
    assert "acoustic" in html and "context" in html


def test_panel_shows_reachable_hit_rate_alongside_the_raw_one(tmp_path):
    """I4: the panel must show BOTH hit_rate (49-polygon denominator) and
    hit_rate_reachable (the min_windows-reachable subset), not just one of them --
    the fixture's reachable rate (30/40 = 0.75) reads noticeably better than the
    raw one (0.63) and both numbers must be visible so the difference is explained,
    not hidden. The printed fraction must use n_hit_reachable (the numerator the
    rate is actually computed from), not the total n_hit -- the member-window rule
    can hit polygons outside the reachable set, so 31/40 would misstate 0.75."""
    html = detections_panel_html(_run(tmp_path))
    assert "0.63" in html                 # raw hit_rate, still present
    assert "0.750" in html                # reachable hit_rate (30/40)
    assert "30/40" in html                # fraction printed from n_hit_reachable
    assert "31/40" not in html            # never the mismatched total-hits fraction


def test_panel_discloses_in_sample_threshold_selection(tmp_path):
    """The operating threshold is chosen (policy max_f1) on the same pooled
    out-of-fold scores that precision/recall/F1 are then measured on — an in-sample
    selection with a measured ~1-point optimistic F1 bias on the real corpus
    (nested selection: F1 0.870 vs 0.878). PR-AUC/ROC-AUC are threshold-free and
    unaffected. The panel must say so where the point metrics appear, not leave
    the caveat to the thesis text."""
    html = detections_panel_html(_run(tmp_path))
    assert "selected in-sample" in html
    assert "threshold-free" in html


def test_panel_says_a_fixed_threshold_was_not_selected_on_these_scores(tmp_path):
    """A `fixed` threshold is set from the blinded adjudication grid, not on the
    training scores, so the in-sample caveat would be false; the panel says where it
    came from instead."""
    run = _run(tmp_path)
    meta_path = run / "05_objects" / "detections_meta.json"
    meta = json.loads(meta_path.read_text())
    meta["model"].update(threshold_policy="fixed", threshold_fixed=0.063)
    meta_path.write_text(json.dumps(meta))
    html = detections_panel_html(run)
    assert "selected in-sample" not in html
    assert "fixed" in html and "0.063" in html
    assert "adjudication grid" in html


def test_panel_marks_the_ablation_row_matching_the_models_own_feature_set(tmp_path):
    """2026-10-01 brief, requirement 3: the ablation table must make the model's own
    row identifiable, for ANY model -- including a hand-feature one (feature_set
    'full' here), where the marker on the 'acoustic'/'full' row is harmless and
    clarifying, not just a vgg19-only annotation."""
    html = detections_panel_html(_run(tmp_path, feature_set="full"))
    assert "full (this model)" in html
    assert "acoustic (this model)" not in html
    assert "context (this model)" not in html


def test_panel_marks_a_different_row_when_the_models_feature_set_differs(tmp_path):
    html = detections_panel_html(_run(tmp_path, feature_set="acoustic"))
    assert "acoustic (this model)" in html
    assert "full (this model)" not in html


def test_panel_names_the_model_kind_and_feature_set(tmp_path):
    """The 2026-10-01 dry run found the report never said WHICH detector made the
    detections — only the ablation marker hinted at it."""
    html = detections_panel_html(_run(tmp_path, feature_set="acoustic"))
    assert "Model: <code>lda</code> on feature set <code>acoustic</code>" in html


def test_panel_omits_the_model_line_for_a_sidecar_without_kind_or_feature_set(tmp_path):
    run = _run(tmp_path)
    p = run / "05_objects" / "detections_meta.json"
    meta = json.loads(p.read_text())
    del meta["model"]["kind"], meta["model"]["feature_set"]
    p.write_text(json.dumps(meta))
    html = detections_panel_html(run)
    assert "<p>Model:" not in html and "full (this model)" not in html
    assert "2 detected object" in html


def test_panel_explains_hand_rows_share_the_models_kind(tmp_path):
    html = detections_panel_html(_run(tmp_path))
    assert "same model kind" in html


def test_panel_does_not_double_escape_entities_in_table_cells(tmp_path):
    """_table escapes every cell, so an HTML entity like '&ge;' inside a cell string
    double-escapes to '&amp;ge;' and renders as the literal text '&ge;' in both
    reports. Cell strings must use the literal glyph and let _table escape it."""
    html = detections_panel_html(_run(tmp_path))
    assert "&amp;ge;" not in html
    assert "≥2 feature windows" in html


def test_panel_surfaces_threshold_source(tmp_path):
    """I3: threshold_source is written into detections_meta.json (cli.py) but was
    never read by the panel. An operator reading the report has no way to tell
    whether the threshold shown came from the model sidecar or a --threshold
    override -- surface it explicitly."""
    html = detections_panel_html(_run(tmp_path, threshold_source="override"))
    assert "override" in html.lower()


def test_panel_shows_training_threshold_when_it_differs_from_the_run_threshold(tmp_path):
    """I3: model.metrics.window.{precision,recall,f1} were measured at the TRAINING
    threshold (0.42 in the fixture), not necessarily at this run's operating
    threshold. With --threshold overridden to 0.10, the panel must show BOTH
    numbers -- otherwise it states one operating point in the head and reports
    metrics measured at a silently different one."""
    html = detections_panel_html(_run(tmp_path, threshold=0.10, threshold_source="override"))
    assert "0.10" in html            # this run's actual operating threshold
    assert "0.42" in html            # the TRAINING threshold the metrics were measured at
    assert "TRAINING threshold" in html


def test_panel_omits_the_training_threshold_note_when_thresholds_match(tmp_path):
    """The training-threshold callout is conditional: when the run used the
    sidecar's own threshold (the common case), there is only one operating point
    and nothing to disambiguate."""
    run = _run(tmp_path, threshold=0.42, threshold_source="sidecar")
    html = detections_panel_html(run)
    assert "TRAINING threshold" not in html


def test_panel_scope_block_notes_metrics_are_from_the_training_survey(tmp_path):
    """I3: the scope block already says the split is within-survey; it must ALSO
    say the metrics were measured on the model's TRAINING survey, which may not be
    the run being reported here (true today only because the trained and scored
    runs happen to coincide -- the very next planned action, scoring a different
    run, makes the un-qualified reading wrong)."""
    html = detections_panel_html(_run(tmp_path))
    assert "training" in html.lower()
    assert "may differ" in html.lower() or "may not be" in html.lower()


def test_panel_lists_top_detections_capped_at_top_n(tmp_path):
    html = detections_panel_html(_run(tmp_path), top_n=1)
    assert "0.91" in html and "0.62" not in html


def test_panel_is_empty_when_the_run_has_no_detections_artifacts(tmp_path):
    assert detections_panel_html(tmp_path) == ""
    (tmp_path / "05_objects").mkdir()
    assert detections_panel_html(tmp_path) == ""


def test_panel_degrades_to_empty_string_on_a_truncated_detections_meta_json(tmp_path):
    """D5: the docstring promises this degrades to '' -- a truncated write (crash
    mid-write, disk full, killed process) must not take down report generation
    with an uncaught json.JSONDecodeError."""
    run = _run(tmp_path)
    meta_path = run / "05_objects" / "detections_meta.json"
    meta_path.write_text(meta_path.read_text()[:20])
    assert detections_panel_html(run) == ""


def test_panel_degrades_to_empty_string_on_a_truncated_detections_csv(tmp_path):
    """D5: same guarantee for a truncated/empty detections.csv (pandas raises
    EmptyDataError on a zero-byte file)."""
    run = _run(tmp_path)
    (run / "05_objects" / "detections.csv").write_bytes(b"")
    assert detections_panel_html(run) == ""


def test_panel_says_zero_rather_than_vanishing_when_nothing_was_detected(tmp_path):
    run = _run(tmp_path, n_dets=0)
    pd.DataFrame(columns=["run", "side", "n_windows", "p_max", "p_mean", "centroid_lat",
                          "centroid_lon", "s_along", "s_min", "s_max", "ground_range",
                          "gr_min", "gr_max", "window_idx"]).to_csv(
        run / "05_objects" / "detections.csv", index=False)
    html = detections_panel_html(run)
    assert "0 detected object" in html and "within-survey-spatial" in html


def _write_report_prereqs(run):
    # The template's Survey Metadata table (pre-existing, unrelated to this panel)
    # reads these unconditionally, so the fixture must supply them or Jinja raises
    # on `metadata.date_range[0]` before it ever reaches the detections guard.
    (run / "01_ingest").mkdir(parents=True, exist_ok=True)
    (run / "01_ingest" / "metadata.json").write_text(json.dumps({
        "has_sidescan": False, "source_file": "test.sl3",
        "date_range": ["2026-01-01T00:00:00", "2026-01-01T01:00:00"],
        "downscan_rows": 100,
        "gps_bbox": {"lat_min": 33.0, "lat_max": 33.01, "lon_min": -112.0, "lon_max": -112.0},
    }))
    (run / "04_integration").mkdir(parents=True, exist_ok=True)
    (run / "04_integration" / "summary.json").write_text(json.dumps({
        "n_obstruction_zones": 0, "zones": [],
        "total_survey_length_m": 500.0, "obstructed_length_m": 0.0,
        "obstructed_fraction": 0.0,
    }))


def test_report_html_includes_the_panel_when_the_run_has_detections(tmp_path):
    """The Jinja report gains the panel — mirrors how the map gains its layer."""
    from zanjerobot.stages.report import run_report
    run = _run(tmp_path)
    _write_report_prereqs(run)
    html = run_report(run).read_text(encoding="utf-8")
    assert "Detected objects" in html and "within-survey-spatial" in html


def test_report_html_omits_the_panel_without_detections(tmp_path):
    from zanjerobot.stages.report import run_report
    _write_report_prereqs(tmp_path)
    assert "Detected objects" not in run_report(tmp_path).read_text(encoding="utf-8")


# ---------------------------------------------------------------------------
# Evaluation panel: the adjudicated confusion matrix
# ---------------------------------------------------------------------------

from zanjerobot.ml.report_panel import evaluation_panel_html  # noqa: E402


def _block(tp, fp, tn, fn, n_unassessable=0, cell_m=5.0):
    n = tp + fp + tn + fn
    div = lambda a, b: (float(a) / b) if b else float("nan")
    return {"tp": tp, "fp": fp, "tn": tn, "fn": fn, "n_cells": n,
            "n_unassessable": n_unassessable,
            "unassessable_rate": div(n_unassessable, n + n_unassessable),
            "precision": div(tp, tp + fp), "recall": div(tp, tp + fn),
            "specificity": div(tn, tn + fp), "accuracy": div(tp + tn, n),
            "f1": div(2 * tp, 2 * tp + fp + fn), "extent_m": n * cell_m,
            "fp_per_100m": div(100.0 * fp, n * cell_m), "ci": {}}


def _confusion(run_dir, *, kappa=None, adjacent=152, n_unassessable=272):
    d = run_dir / "05_objects"
    d.mkdir(parents=True, exist_ok=True)
    r = {"cell_m": 5.0,
         "pooled": _block(60, 89, 130, 39, n_unassessable),
         "by_stratum": {"mid-canal": _block(60, 89, 119, 23, 3),
                        "near-wall": _block(0, 0, 11, 16, 269)},
         "n_straddle": 53, "n_straddle_on_unassessable": 9,
         "excluding_straddle": {"pooled": _block(55, 80, 120, 36, 0),
                                "by_stratum": {}},
         "n_unassessable": n_unassessable,
         "n_unassessable_adjacent_to_object": adjacent,
         "unassessable_adjacent_rate": adjacent / n_unassessable}
    if kappa is not None:
        r["kappa"] = kappa
    (d / "confusion_matrix.json").write_text(json.dumps(r))
    (d / "fig_detector.png").write_bytes(b"\x89PNG\r\n\x1a\n" + b"0" * 64)
    return d


def test_evaluation_panel_is_empty_without_a_confusion_matrix(tmp_path):
    assert evaluation_panel_html(tmp_path) == ""


def test_evaluation_panel_survives_a_truncated_matrix(tmp_path):
    d = tmp_path / "05_objects"
    d.mkdir(parents=True)
    (d / "confusion_matrix.json").write_text("{not json")
    assert evaluation_panel_html(tmp_path) == ""


def test_evaluation_panel_reports_both_strata_and_the_cell_size(tmp_path):
    _confusion(tmp_path)
    html = evaluation_panel_html(tmp_path)
    assert "mid-canal" in html and "near-wall" in html and "pooled" in html
    assert "5" in html and "cell" in html.lower()
    for h in ("TP", "FP", "TN", "FN"):
        assert h in html


def test_evaluation_panel_labels_the_near_wall_stratum_as_uncovered(tmp_path):
    """near-wall recall is 0 BY CONSTRUCTION — the filter removes that band, so the
    detector never scores it. Presenting it as detector failure would be wrong."""
    _confusion(tmp_path)
    html = evaluation_panel_html(tmp_path).lower()
    assert "not covered" in html or "blind spot" in html


def test_evaluation_panel_reports_the_informative_censoring_check(tmp_path):
    """If the excluded cells abut the object population, 'unassessable' must not be
    read as 'empty'."""
    html = evaluation_panel_html(_confusion(tmp_path).parent)
    assert "56%" in html or "56 %" in html
    assert "unassessable" in html.lower()


def test_evaluation_panel_reports_the_straddle_sensitivity_rescore(tmp_path):
    _confusion(tmp_path)
    html = evaluation_panel_html(tmp_path)
    assert "53" in html and "straddle" in html.lower()


def test_evaluation_panel_shows_kappa_only_when_present(tmp_path):
    _confusion(tmp_path)
    assert "kappa" not in evaluation_panel_html(tmp_path).lower()
    _confusion(tmp_path, kappa={"n": 120, "value": 0.71})
    assert "0.71" in evaluation_panel_html(tmp_path)


def test_evaluation_panel_embeds_the_figure_in_embed_mode(tmp_path):
    _confusion(tmp_path)
    assert "data:image/png;base64," in evaluation_panel_html(tmp_path,
                                                             image_mode="embed")


def test_evaluation_panel_links_the_figure_in_link_mode(tmp_path):
    _confusion(tmp_path)
    html = evaluation_panel_html(tmp_path, image_mode="link")
    assert "data:image" not in html
    assert "05_objects/fig_detector.png" in html


def _minimal_run(run_dir):
    """The two JSON files run_report reads, with the fields report.html dereferences."""
    (run_dir / "01_ingest").mkdir(parents=True, exist_ok=True)
    (run_dir / "04_integration").mkdir(parents=True, exist_ok=True)
    (run_dir / "01_ingest" / "metadata.json").write_text(json.dumps({
        "source_file": "test.sl3",
        "date_range": ["2026-07-07T20:00:00Z", "2026-07-07T20:30:00Z"],
        "downscan_rows": 100, "has_sidescan": False, "sidescan_rows": 0,
        "gps_bbox": {"lat_min": 33.0, "lat_max": 33.1,
                     "lon_min": -112.1, "lon_max": -112.0}}))
    (run_dir / "04_integration" / "summary.json").write_text(json.dumps({
        "total_survey_length_m": 1000.0, "section_verdict": None,
        "n_obstruction_zones": 0, "obstructed_length_m": 0.0,
        "obstructed_fraction": 0.0, "zones": []}))
    return run_dir


def test_report_stage_renders_the_evaluation_panel(tmp_path):
    from zanjerobot.stages.report import run_report
    _minimal_run(tmp_path)
    _confusion(tmp_path)
    html = run_report(tmp_path).read_text()
    assert "Detector evaluation" in html
    assert "mid-canal" in html and "near-wall" in html


def test_report_stage_omits_the_panel_when_there_is_no_matrix(tmp_path):
    """A run that was never adjudicated must still produce a report."""
    from zanjerobot.stages.report import run_report
    _minimal_run(tmp_path)
    html = run_report(tmp_path).read_text()
    assert "Detector evaluation" not in html
    assert "Zanjerobot Canal Inspection Report" in html
