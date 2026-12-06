import json

import numpy as np
import pandas as pd
import pytest
from click.testing import CliRunner

from zanjerobot.cli import load_config, main
from zanjerobot.ml import dataset as ds


def _synthetic_features(tmp_path, n=600, seed=0):
    """A tiny features.csv + labels.geojson with a real planted signal, one group,
    laid out along s_along so the block splitter has something contiguous to cut."""
    rng = np.random.default_rng(seed)
    s = np.arange(n, dtype=float)
    y = ((s.astype(int) // 20) % 7 == 0).astype(int)          # clumped objects, ~14%
    lat = 33.0 + 1e-5 * np.arange(n)
    data = {"run": ["r"] * n, "side": ["port"] * n,
            "ping_start": np.arange(n) * 4, "ping_end": np.arange(n) * 4 + 8,
            "samp_start": [100] * n, "samp_end": [288] * n,
            "centroid_lat": lat, "centroid_lon": [-112.0] * n, "s_along": s,
            "depth": rng.normal(1.5, 0.1, n), "ground_range": [3.3] * n,
            "n_signed": rng.normal(0.0, 2.0, n),
            "class": np.where(y == 1, "object", "background"), "group": ["r"] * n}
    for c in ds.ACOUSTIC:
        data[c] = rng.normal(size=n) + y * 2.0
    feats = tmp_path / "features.csv"
    pd.DataFrame(data).to_csv(feats, index=False)
    # one object polygon per object clump, sized to contain those centroids
    polys = []
    for k in np.where(np.diff(np.concatenate([[0], y])) == 1)[0]:
        lo, hi = lat[k] - 1e-6, lat[min(k + 19, n - 1)] + 1e-6
        polys.append({"type": "Feature", "properties": {"class": "object", "group": "r"},
                      "geometry": {"type": "Polygon", "coordinates": [[
                          [-112.001, lo], [-111.999, lo], [-111.999, hi],
                          [-112.001, hi], [-112.001, lo]]]}})
    labels = tmp_path / "labels.geojson"
    labels.write_text(json.dumps({"type": "FeatureCollection", "features": polys}))
    return feats, labels


def test_train_detector_end_to_end_writes_model_and_reports_scope(tmp_path):
    feats, labels = _synthetic_features(tmp_path)
    out = tmp_path / "models" / "object_detector.joblib"
    # --cv-mode auto: this test is about the one-run within-survey path, which the
    # objects.cv_mode default (chain) no longer selects on its own.
    r = CliRunner().invoke(main, ["train-detector", "--no-consensus", "--features", str(feats),
                                  "--labels", str(labels), "--out", str(out),
                                  "--half-width-m", "8.5", "--cv-mode", "auto"])
    assert r.exit_code == 0, r.output
    assert out.exists() and out.with_suffix(".json").exists()
    meta = json.loads(out.with_suffix(".json").read_text())
    # The sidecar records the feature list it ACTUALLY trained on, which follows
    # objects.feature_set — compare against resolved config rather than pinning
    # "full", so a deliberate change of default is not reported as a regression.
    cfg_fset = load_config(None).objects.feature_set
    assert meta["feature_set"] == cfg_fset
    assert meta["features"] == ds.FEATURE_SETS[cfg_fset]
    assert meta["cv"]["scope"] == "within-survey-spatial"
    assert meta["cv"]["mode"] == "s_along-blocks"
    assert len(meta["ablation"]) == 3
    assert {a["feature_set"] for a in meta["ablation"]} == {"full", "acoustic", "context"}
    assert 0.0 <= meta["threshold"] <= 1.0
    # The sidecar must record the filters THIS RUN actually used, so compare against
    # the resolved config rather than pinning literals — otherwise a deliberate
    # retune of the artifact zones fails here as if it were a regression.
    cfg_objects = load_config(None).objects
    assert meta["filters"] == {
        "min_ground_range_m": pytest.approx(cfg_objects.min_ground_range_m),
        "wall_margin_m": pytest.approx(cfg_objects.wall_margin_m)}
    assert meta["half_width_m"]["r"]["source"] == "override"
    # the qualifier must be in the OPERATOR-VISIBLE output, not just the sidecar
    assert "within-survey-spatial" in r.output
    assert "same water, same day" in r.output
    assert "acoustic" in r.output and "context" in r.output
    assert "recall" in r.output.lower()
    # 2026-10-01: the heading now names the three sets as HAND feature sets, and a
    # hand-feature model (feature_set == "full" here) adds no fourth row/line.
    assert "hand-feature sets" in r.output
    assert "own feature set" not in r.output


def test_ablation_sets_adds_the_models_own_feature_set_once(tmp_path):
    """CLI helper extracted for train-detector's ablation call (2026-10-01 brief):
    the three hand sets are always returned, in order, and a model's own feature_set
    is appended as a fourth ONLY when it isn't already one of them -- so a hand model
    (full/acoustic/context) gets exactly the three, unchanged, and a vgg19 model gets
    four."""
    from zanjerobot.cli import _ablation_sets
    assert _ablation_sets("full") == ("full", "acoustic", "context")
    assert _ablation_sets("acoustic") == ("full", "acoustic", "context")
    assert _ablation_sets("context") == ("full", "acoustic", "context")
    assert _ablation_sets("vgg19") == ("full", "acoustic", "context", "vgg19")


def test_train_detector_kind_flag_overrides_config_and_is_recorded(tmp_path):
    feats, labels = _synthetic_features(tmp_path)
    out = tmp_path / "m.joblib"
    r = CliRunner().invoke(main, ["train-detector", "--no-consensus", "--features", str(feats),
                                  "--labels", str(labels), "--out", str(out),
                                  "--kind", "rf", "--half-width-m", "8.5"])
    assert r.exit_code == 0, r.output
    assert json.loads(out.with_suffix(".json").read_text())["kind"] == "rf"
    assert "rf" in r.output


def test_train_detector_records_kind_source_for_override_and_config_default(tmp_path):
    """A flag that shadows an objects: config key must record not just the
    effective value but WHETHER it was an explicit override or inherited from
    config — both in the sidecar and in the operator-visible terminal output."""
    feats, labels = _synthetic_features(tmp_path)

    out_override = tmp_path / "override.joblib"
    r_override = CliRunner().invoke(main, ["train-detector", "--no-consensus", "--features", str(feats),
                                           "--labels", str(labels),
                                           "--out", str(out_override),
                                           "--kind", "rf", "--half-width-m", "8.5"])
    assert r_override.exit_code == 0, r_override.output
    meta_override = json.loads(out_override.with_suffix(".json").read_text())
    assert meta_override["kind_source"] == "override"
    assert "rf (from override)" in r_override.output

    out_default = tmp_path / "default.joblib"
    r_default = CliRunner().invoke(main, ["train-detector", "--no-consensus", "--features", str(feats),
                                          "--labels", str(labels),
                                          "--out", str(out_default),
                                          "--half-width-m", "8.5"])
    assert r_default.exit_code == 0, r_default.output
    meta_default = json.loads(out_default.with_suffix(".json").read_text())
    assert meta_default["kind_source"] == "config"
    assert "(from config)" in r_default.output


def test_train_detector_drops_nonfinite_feature_rows_with_a_named_count(tmp_path):
    """Score-side parity: score_run marks windows whose features are not all finite
    'undecidable' (p = NaN) rather than scoring them, and fit_calibrated now
    refuses non-finite X by name — so train-detector must pre-drop the same rows
    LOUDLY (count in the terminal, count in the sidecar) instead of crashing
    mid-fold inside sklearn or hiding the drop."""
    feats, labels = _synthetic_features(tmp_path)
    df = pd.read_csv(feats)
    df.loc[3, "glcm_entropy"] = np.nan            # degenerate GLCM window
    df.loc[11, "skew"] = np.inf                   # flat-window moment blow-up
    df.loc[[3, 11], "n_signed"] = 0.5             # keep both inside the wall filter
    df.to_csv(feats, index=False)
    out = tmp_path / "m.joblib"
    r = CliRunner().invoke(main, ["train-detector", "--no-consensus", "--features", str(feats),
                                  "--labels", str(labels), "--out", str(out),
                                  "--half-width-m", "8.5"])
    assert r.exit_code == 0, r.output
    assert "2 row(s) with non-finite feature" in r.output
    meta = json.loads(out.with_suffix(".json").read_text())
    assert meta["n_nonfinite_dropped"] == 2


def test_train_detector_refuses_a_table_with_blank_class_rows(tmp_path):
    """I1: a features.csv containing blank-class rows -- the --all-windows SCORING
    table, or a labeled corpus --out accidentally overwrote with one -- must be
    refused outright. Silently training on it turns every blank row into y=0
    (background), which for a table dominated by unlabeled rows means the ~10%
    prevalence corpus becomes a ~1% prevalence corpus of mostly pseudo-background
    with no visible error, only a quieter prevalence line."""
    feats, labels = _synthetic_features(tmp_path)
    df = pd.read_csv(feats)
    scoring_rows = df.iloc[:5].copy()
    scoring_rows["class"] = ""
    scoring_rows["group"] = ""
    pd.concat([df, scoring_rows], ignore_index=True).to_csv(feats, index=False)
    r = CliRunner().invoke(main, ["train-detector", "--no-consensus", "--features", str(feats),
                                  "--labels", str(labels),
                                  "--out", str(tmp_path / "m.joblib"),
                                  "--half-width-m", "8.5"])
    assert r.exit_code != 0
    assert "Traceback" not in r.output
    assert "5" in r.output
    assert "blank" in r.output.lower()
    assert "--all-windows" in r.output


def test_train_detector_refuses_a_table_it_cannot_split_honestly(tmp_path):
    """No group and no s_along -> DegenerateSplitError surfaces as a clean CLI error,
    never as a silently-random fold."""
    feats, labels = _synthetic_features(tmp_path)
    df = pd.read_csv(feats)
    df["group"] = ""
    df["s_along"] = np.nan
    df.to_csv(feats, index=False)
    r = CliRunner().invoke(main, ["train-detector", "--no-consensus", "--features", str(feats),
                                  "--labels", str(labels),
                                  "--out", str(tmp_path / "m.joblib"),
                                  "--half-width-m", "8.5"])
    assert r.exit_code != 0
    assert "Traceback" not in r.output
    # Assert the actual clean-error message text, not an incidental substring —
    # "group" also appears in the unrelated per-group W echo line ("group '': W = ..."),
    # so a regression that silenced the DegenerateSplitError message specifically
    # would still pass a bare "group" in r.output check.
    assert "no labeled group in the table" in r.output
    assert "cannot build an honest split" in r.output


def _train(tmp_path, kind="lda"):
    feats, labels = _synthetic_features(tmp_path)
    out = tmp_path / "m.joblib"
    # --cv-mode auto: pinned to the one-run within-survey split the detect tests assume.
    r = CliRunner().invoke(main, ["train-detector", "--no-consensus", "--features", str(feats),
                                  "--labels", str(labels), "--out", str(out),
                                  "--kind", kind, "--half-width-m", "8.5",
                                  "--cv-mode", "auto"])
    assert r.exit_code == 0, r.output
    return out, feats


def _windows_table(tmp_path, feats):
    """The scoring table: the same schema with class/group blanked, as --all-windows writes."""
    run = tmp_path / "results" / "r"
    (run / "05_objects").mkdir(parents=True)
    df = pd.read_csv(feats)
    df["class"] = ""
    df["group"] = ""
    df.to_csv(run / "05_objects" / "windows.csv", index=False)
    return run


def test_detect_objects_writes_windows_detections_and_meta(tmp_path):
    model, feats = _train(tmp_path)
    run = _windows_table(tmp_path, feats)
    win_csv = run / "05_objects" / "windows.csv"
    n_written = len(pd.read_csv(win_csv))
    r = CliRunner().invoke(main, ["detect-objects", "--run-dir", str(run),
                                  "--model", str(model), "--half-width-m", "8.5"])
    assert r.exit_code == 0, r.output
    out = run / "05_objects"
    # windows.csv is the extraction artifact and must be untouched by scoring: no
    # p_object column, same row count as what --all-windows wrote.
    untouched = pd.read_csv(win_csv)
    assert "p_object" not in untouched.columns
    assert len(untouched) == n_written
    scored = pd.read_csv(out / "windows_scored.csv")
    assert "p_object" in scored.columns
    assert scored["p_object"].dropna().between(0, 1).all()
    dets = pd.read_csv(out / "detections.csv")
    assert list(dets.columns) == detect_columns()
    gj = json.loads((out / "detections.geojson").read_text())
    assert gj["type"] == "FeatureCollection" and len(gj["features"]) == len(dets)
    meta = json.loads((out / "detections_meta.json").read_text())
    # model-derived fields (training-time metrics/ablation/cv/etc) live under
    # "model" so they can't be mistaken for a measurement of THIS run.
    assert meta["model"]["cv"]["scope"] == "within-survey-spatial"
    assert len(meta["model"]["ablation"]) == 3
    assert "threshold" in meta and "metrics" not in meta
    assert "within-survey-spatial" in r.output
    # a hand-feature model has nothing to have re-embedded -- key present, value None.
    assert "embedding_warning" in meta and meta["embedding_warning"] is None


def detect_columns():
    from zanjerobot.ml.detect import DETECTION_COLUMNS
    return DETECTION_COLUMNS


def test_detect_objects_works_with_a_random_forest_proving_predict_proba_only(tmp_path):
    """Decision 5 tested concretely: a RandomForest exposes no coef_, so a green
    end-to-end scoring path proves nothing downstream reads coefficients."""
    import joblib
    model, feats = _train(tmp_path, kind="rf")
    run = _windows_table(tmp_path, feats)
    r = CliRunner().invoke(main, ["detect-objects", "--run-dir", str(run),
                                  "--model", str(model), "--half-width-m", "8.5"])
    assert r.exit_code == 0, r.output
    assert not hasattr(joblib.load(model)["pipeline"].named_steps["clf"], "coef_")
    assert (run / "05_objects" / "detections.geojson").exists()


def _vgg19_synthetic_features_and_embeddings(tmp_path, n=600, seed=0):
    """Like ``_synthetic_features``, but also writes the run's embedding file set
    under ``results/r/05_objects`` (spec 2026-09-29), for a linear_probe/vgg19 model.
    The embedding carries the same signal as the labeled ``class`` column, via
    the row's own class rather than re-deriving the clump rule, so it stays in sync
    with whatever labels ``_synthetic_features`` drew."""
    from zanjerobot.ml import embeddings as E
    feats, labels = _synthetic_features(tmp_path, n=n, seed=seed)
    df = pd.read_csv(feats)
    run_dir = tmp_path / "results" / "r"
    (run_dir / "05_objects").mkdir(parents=True)
    win = df.assign(**{"class": "", "group": ""})
    win.to_csv(run_dir / "05_objects" / "windows.csv", index=False)
    y = (df["class"] == "object").to_numpy(int)
    rng = np.random.default_rng(seed)
    emb = (rng.normal(size=(len(df), E.DIM)) + y[:, None] * 3.0).astype(np.float32)
    E.write_run_embeddings(run_dir / "05_objects", df[E.KEY], emb,
                           {"windows_csv_sha256": E.sha256_file(
                               run_dir / "05_objects" / "windows.csv"),
                            "weights_sha256": E.EXPECTED_WEIGHTS_SHA256})
    return feats, labels, run_dir


def test_detect_objects_echoes_the_reembedding_warning_for_vgg19_models(tmp_path):
    """H2: detect-objects must echo score_run's info['embedding_warning'] -- silent
    when the run's embeddings are unchanged since training, present and naming
    'retrain' once they have moved on."""
    from zanjerobot.ml import embeddings as E
    feats, labels, run = _vgg19_synthetic_features_and_embeddings(tmp_path)
    model = tmp_path / "m.joblib"
    r_train = CliRunner().invoke(main, ["train-detector", "--no-consensus",
                                        "--features", str(feats), "--labels", str(labels),
                                        "--out", str(model), "--kind", "linear_probe",
                                        "--feature-set", "vgg19",
                                        "--results-dir", str(tmp_path / "results"),
                                        "--half-width-m", "8.5", "--cv-mode", "auto"])
    assert r_train.exit_code == 0, r_train.output

    r_before = CliRunner().invoke(main, ["detect-objects", "--run-dir", str(run),
                                         "--model", str(model), "--half-width-m", "8.5"])
    assert r_before.exit_code == 0, r_before.output
    assert "re-embedded" not in r_before.output
    meta_before = json.loads((run / "05_objects" / "detections_meta.json").read_text())
    assert meta_before["embedding_warning"] is None

    # Re-embed: rewrite the file set with the SAME windows.csv (unchanged, so the
    # staleness check still passes) but a different meta field, so
    # embeddings_vgg19.json's hash no longer matches what train-detector recorded.
    d = run / "05_objects"
    idx = pd.read_csv(d / E.INDEX)
    emb = np.load(d / E.NPY)
    meta = json.loads((d / E.META).read_text())
    meta["device"] = "a different device, to change embeddings_vgg19.json's hash"
    E.write_run_embeddings(d, idx, emb, meta)

    r_after = CliRunner().invoke(main, ["detect-objects", "--run-dir", str(run),
                                        "--model", str(model), "--half-width-m", "8.5"])
    assert r_after.exit_code == 0, r_after.output
    assert "re-embedded" in r_after.output and "retrain" in r_after.output
    meta_after = json.loads((run / "05_objects" / "detections_meta.json").read_text())
    assert meta_after["embedding_warning"] is not None
    assert "retrain" in meta_after["embedding_warning"]


def test_train_detector_ablation_adds_the_models_own_feature_set_for_vgg19(tmp_path):
    """Requirements 1+2 (2026-10-01 brief): a model trained with feature_set=vgg19
    gets a FOURTH ablation row -- its own set -- on top of the three hand sets
    (which must still be exactly those three), and the terminal heading identifies
    the fourth as the model's own feature set."""
    feats, labels, run = _vgg19_synthetic_features_and_embeddings(tmp_path)
    model = tmp_path / "m.joblib"
    r = CliRunner().invoke(main, ["train-detector", "--no-consensus",
                                  "--features", str(feats), "--labels", str(labels),
                                  "--out", str(model), "--kind", "linear_probe",
                                  "--feature-set", "vgg19",
                                  "--results-dir", str(tmp_path / "results"),
                                  "--half-width-m", "8.5", "--cv-mode", "auto"])
    assert r.exit_code == 0, r.output
    meta = json.loads(model.with_suffix(".json").read_text())
    assert len(meta["ablation"]) == 4
    assert {a["feature_set"] for a in meta["ablation"]} == \
        {"full", "acoustic", "context", "vgg19"}
    vgg_row = next(a for a in meta["ablation"] if a["feature_set"] == "vgg19")
    assert vgg_row["n_features"] == 512
    assert "hand-feature sets" in r.output
    assert "vgg19" in r.output and "own feature set" in r.output


def test_detect_objects_missing_windows_csv_exits_cleanly(tmp_path):
    model, _ = _train(tmp_path)
    run = tmp_path / "results" / "empty"; run.mkdir(parents=True)
    r = CliRunner().invoke(main, ["detect-objects", "--run-dir", str(run),
                                  "--model", str(model)])
    assert r.exit_code != 0 and "Traceback" not in r.output
    assert "--all-windows" in r.output


def test_detect_objects_threshold_flag_overrides_the_sidecar(tmp_path):
    model, feats = _train(tmp_path)
    run = _windows_table(tmp_path, feats)
    lo = CliRunner().invoke(main, ["detect-objects", "--run-dir", str(run),
                                   "--model", str(model), "--threshold", "0.05",
                                   "--half-width-m", "8.5"])
    n_lo = len(pd.read_csv(run / "05_objects" / "detections.csv"))
    hi = CliRunner().invoke(main, ["detect-objects", "--run-dir", str(run),
                                   "--model", str(model), "--threshold", "0.95",
                                   "--half-width-m", "8.5"])
    n_hi = len(pd.read_csv(run / "05_objects" / "detections.csv"))
    assert lo.exit_code == 0 and hi.exit_code == 0
    assert n_lo >= n_hi
    assert "0.05" in lo.output and "0.95" in hi.output


def test_detect_objects_threshold_source_and_nan_features_are_echoed(tmp_path):
    """Two load-bearing checks in one run: (1) --threshold's effective value is
    echoed WITH its source, same pattern as --kind's (from override)/(from config)
    in train-detector; (2) a window with a non-finite feature (a degenerate GLCM
    sliver, simulated here by corrupting one row) is scored p_object = NaN, counted
    as undecidable, and that count is echoed rather than silently dropped."""
    # Run 'r' must be a WHOLE held-out group for a fold to score it honestly: the
    # single-run _train corpus falls back to within-run blocks, whose folds all trained
    # on part of 'r' and so (correctly) name no held-out group.
    feats, labels = _synthetic_features(tmp_path)
    tbl = pd.read_csv(feats)
    g = np.where(np.arange(len(tbl)) < len(tbl) // 2, "r", "other")
    tbl["run"] = g
    tbl["group"] = g
    tbl.to_csv(feats, index=False)
    model = tmp_path / "m.joblib"
    r_train = CliRunner().invoke(main, ["train-detector", "--no-consensus",
                                        "--features", str(feats), "--labels", str(labels),
                                        "--out", str(model), "--kind", "lda",
                                        "--half-width-m", "8.5", "--cv-mode", "group"])
    assert r_train.exit_code == 0, r_train.output
    run = _windows_table(tmp_path, feats)
    win_csv = run / "05_objects" / "windows.csv"
    df = pd.read_csv(win_csv)
    df.loc[0, "mean"] = float("nan")
    df.to_csv(win_csv, index=False)

    # This fixture's run IS in the model's corpus, so the default path resolves to the
    # fold that held it out and the echoed source says so. "(from sidecar)" is still
    # reachable, but only by explicitly opting out of the fold — asserted below.
    r_fold = CliRunner().invoke(main, ["detect-objects", "--run-dir", str(run),
                                       "--model", str(model), "--half-width-m", "8.5"])
    assert r_fold.exit_code == 0, r_fold.output
    assert "(from fold)" in r_fold.output
    assert "1 undecidable" in r_fold.output
    r_sidecar = CliRunner().invoke(main, ["detect-objects", "--run-dir", str(run),
                                          "--model", str(model), "--half-width-m", "8.5",
                                          "--use-base-model"])
    assert r_sidecar.exit_code == 0, r_sidecar.output
    assert "(from sidecar)" in r_sidecar.output
    scored = pd.read_csv(run / "05_objects" / "windows_scored.csv")
    assert scored["p_object"].isna().sum() == 1
    # the corrupted NaN is still sitting in the untouched windows.csv, not scored
    # away by having been overwritten with the filtered/scored subset
    assert pd.read_csv(win_csv)["mean"].isna().sum() == 1

    r_override = CliRunner().invoke(main, ["detect-objects", "--run-dir", str(run),
                                           "--model", str(model), "--threshold", "0.3",
                                           "--half-width-m", "8.5"])
    assert r_override.exit_code == 0, r_override.output
    assert "(from override)" in r_override.output


def test_detect_objects_rerun_with_wider_half_width_recovers_rows(tmp_path):
    """detect-objects must never overwrite its own input. score_run reads
    05_objects/windows.csv; a first run at a NARROW half-width that trims some
    rows out via the wall filter must not destroy those rows on disk, because a
    later run at a WIDER half-width needs them back. This is the exact failure a
    reviewer reproduced against an earlier version of this command, which wrote
    the scored/filtered subset back over windows.csv itself."""
    model, feats = _train(tmp_path)
    run = _windows_table(tmp_path, feats)
    win_csv = run / "05_objects" / "windows.csv"
    n_total = len(pd.read_csv(win_csv))

    # narrow: limit = 3.0 - 1.0 = 2.0 m against n_signed ~ N(0, 2) -> real filtering
    narrow = CliRunner().invoke(main, ["detect-objects", "--run-dir", str(run),
                                       "--model", str(model), "--half-width-m", "3.0"])
    assert narrow.exit_code == 0, narrow.output
    after_narrow = pd.read_csv(win_csv)
    assert len(after_narrow) == n_total, "windows.csv must be untouched by scoring"
    assert "p_object" not in after_narrow.columns
    n_narrow_scored = len(pd.read_csv(run / "05_objects" / "windows_scored.csv"))
    assert n_narrow_scored < n_total, "the narrow trim should actually filter rows"

    # wide: limit = 20.0 - 1.0 = 19.0 m -> effectively no filtering
    wide = CliRunner().invoke(main, ["detect-objects", "--run-dir", str(run),
                                     "--model", str(model), "--half-width-m", "20.0"])
    assert wide.exit_code == 0, wide.output
    n_wide_scored = len(pd.read_csv(run / "05_objects" / "windows_scored.csv"))
    assert n_wide_scored > n_narrow_scored, (
        "the wider re-run must recover the rows the narrow run's filter excluded, "
        "not report the same truncated count")
    assert len(pd.read_csv(win_csv)) == n_total


def test_detect_objects_sidecar_missing_filters_is_a_clean_error(tmp_path):
    """A hand-edited or foreign sidecar without `filters` must not leak a bare
    KeyError traceback to the operator."""
    model, feats = _train(tmp_path)
    run = _windows_table(tmp_path, feats)
    sidecar = model.with_suffix(".json")
    meta = json.loads(sidecar.read_text())
    del meta["filters"]
    sidecar.write_text(json.dumps(meta))
    r = CliRunner().invoke(main, ["detect-objects", "--run-dir", str(run),
                                  "--model", str(model), "--half-width-m", "8.5"])
    assert r.exit_code != 0 and "Traceback" not in r.output
    assert "filters" in r.output


def test_detect_objects_zero_detections_writes_valid_empty_outputs(tmp_path):
    """threshold > 1.0 admits no window (p_object is always <= 1.0): detections.csv
    must still have the full header row and detections.geojson a valid empty
    FeatureCollection, not a missing/corrupt file."""
    model, feats = _train(tmp_path)
    run = _windows_table(tmp_path, feats)
    r = CliRunner().invoke(main, ["detect-objects", "--run-dir", str(run),
                                  "--model", str(model), "--threshold", "2.0",
                                  "--half-width-m", "8.5"])
    assert r.exit_code == 0, r.output
    dets = pd.read_csv(run / "05_objects" / "detections.csv")
    assert len(dets) == 0 and list(dets.columns) == detect_columns()
    gj = json.loads((run / "05_objects" / "detections.geojson").read_text())
    assert gj == {"type": "FeatureCollection", "features": []}
    meta = json.loads((run / "05_objects" / "detections_meta.json").read_text())
    assert meta["n_detections"] == 0


def test_detect_objects_missing_feature_column_is_a_clean_error(tmp_path):
    """A windows table missing a column the model was trained on (e.g. a re-extract
    with a different --glcm-levels, or a hand-edited CSV) must fail cleanly, naming
    the missing column — not a bare KeyError/Traceback."""
    model, feats = _train(tmp_path)
    run = _windows_table(tmp_path, feats)
    win_csv = run / "05_objects" / "windows.csv"
    df = pd.read_csv(win_csv).drop(columns=["glcm_entropy"])
    df.to_csv(win_csv, index=False)
    r = CliRunner().invoke(main, ["detect-objects", "--run-dir", str(run),
                                  "--model", str(model), "--half-width-m", "8.5"])
    assert r.exit_code != 0 and "Traceback" not in r.output
    assert "glcm_entropy" in r.output


# ---------------------------------------------------------------------------
# I2 — windowing provenance: train-detector reads windows_meta.json (written by
# extract-features next to --out) and records it in the model sidecar under
# "windowing", so score_run can later detect a geometry mismatch.
# ---------------------------------------------------------------------------

_WINDOWING = {"window_m": 2.0, "range_m": 2.0, "stride_frac": 0.5,
             "nadir_blank_m": 0.3, "k_shadow": 0.5, "glcm_levels": 64,
             "glcm_distance": 5}


def test_train_detector_records_windowing_provenance_when_present(tmp_path):
    feats, labels = _synthetic_features(tmp_path)
    (feats.parent / "windows_meta.json").write_text(json.dumps(_WINDOWING))
    out = tmp_path / "m.joblib"
    r = CliRunner().invoke(main, ["train-detector", "--no-consensus", "--features", str(feats),
                                  "--labels", str(labels), "--out", str(out),
                                  "--half-width-m", "8.5"])
    assert r.exit_code == 0, r.output
    meta = json.loads(out.with_suffix(".json").read_text())
    assert meta["windowing"] == _WINDOWING


def test_train_detector_warns_and_continues_when_windowing_provenance_is_absent(tmp_path):
    """A features.csv built before this change (or hand-assembled, as _synthetic_features
    does) has no windows_meta.json sitting next to it. train-detector must not fail --
    it warns on the terminal and records no windowing block, exactly the same leniency
    score_run extends to a pre-change scored table."""
    feats, labels = _synthetic_features(tmp_path)
    out = tmp_path / "m.joblib"
    r = CliRunner().invoke(main, ["train-detector", "--no-consensus", "--features", str(feats),
                                  "--labels", str(labels), "--out", str(out),
                                  "--half-width-m", "8.5"])
    assert r.exit_code == 0, r.output
    assert "windows_meta.json" in r.output
    meta = json.loads(out.with_suffix(".json").read_text())
    assert meta.get("windowing") is None


def test_train_detector_uses_recorded_window_m_for_object_metrics_extent(tmp_path):
    """evaluate.object_metrics's covered_extent_m denominator must use the window_m
    actually used at extraction (recorded in windows_meta.json), not evaluate.py's
    hardcoded 2.0 default -- otherwise labeled_extent_m (and therefore fp_per_100m)
    silently mis-scales whenever a run was extracted at a non-default --window-m.

    The extent now covers only the OOF-SCORED rows (straddle-dropped windows are
    excluded), so the exact value depends on which rows each fold holds out; the
    plumbing claim is tested definition-agnostically by training twice with only
    the recorded window_m differing (everything else deterministic): each
    contiguous scored segment contributes (span + window_m), so widening the
    window from 2.0 to 4.0 must grow the extent by 2 m per segment — a positive
    even multiple of 1.0, never zero."""
    feats, labels = _synthetic_features(tmp_path)
    extents = {}
    for w in (2.0, 4.0):
        (feats.parent / "windows_meta.json").write_text(
            json.dumps({**_WINDOWING, "window_m": w}))
        out = tmp_path / f"m_{int(w)}.joblib"
        r = CliRunner().invoke(main, ["train-detector", "--no-consensus", "--features", str(feats),
                                      "--labels", str(labels), "--out", str(out),
                                      "--half-width-m", "8.5"])
        assert r.exit_code == 0, r.output
        meta = json.loads(out.with_suffix(".json").read_text())
        extents[w] = meta["metrics"]["object"]["labeled_extent_m"]
    diff = extents[4.0] - extents[2.0]
    assert diff > 0, f"recorded window_m ignored: extents {extents}"
    n_segments = diff / 2.0
    assert n_segments == pytest.approx(round(n_segments)) and round(n_segments) >= 1


# ---------------------------------------------------------------------------
# D1 — the scope qualifier text must be ONE constant, imported (not duplicated)
# between cli.py and report_panel.py.
# ---------------------------------------------------------------------------

def test_scope_qualifier_text_is_imported_from_the_report_panel_and_matches_verbatim(tmp_path):
    from zanjerobot.ml.report_panel import SCOPE_QUALIFIER
    feats, labels = _synthetic_features(tmp_path)
    out = tmp_path / "m.joblib"
    r = CliRunner().invoke(main, ["train-detector", "--no-consensus", "--features", str(feats),
                                  "--labels", str(labels), "--out", str(out),
                                  "--half-width-m", "8.5", "--cv-mode", "auto"])
    assert r.exit_code == 0, r.output
    # distinctive substring, verbatim (case included) -- proves the CLI is printing
    # the SAME string report_panel.py uses, not an independently-worded near-copy.
    assert "Strictly weaker than leave-one-stretch-out" in r.output
    assert "Strictly weaker than leave-one-stretch-out" in \
        SCOPE_QUALIFIER["within-survey-spatial"]


# ---------------------------------------------------------------------------
# I4 — object hit rate: the CLI's _fmt_object must echo the reachable-only
# hit rate ALONGSIDE the raw one, not replace it.
# ---------------------------------------------------------------------------

def test_fmt_object_echoes_both_the_raw_and_reachable_hit_rate():
    from zanjerobot.cli import _fmt_object
    # n_hit (25) deliberately differs from n_hit_reachable (24): the member-window
    # rule can hit unreachable polygons, and the reachable fraction must be printed
    # from the numerator the rate is computed from, never from the total.
    m = {"hit_rate": 25 / 49, "n_hit": 25, "n_object_polys": 49,
        "hit_rate_reachable": 24 / 30, "n_object_polys_reachable": 30,
        "n_hit_reachable": 24,
        "n_detections": 40, "n_fp_clusters": 9, "fp_per_100m": 1.4,
        "labeled_extent_m": 640.0, "min_windows": 2}
    s = _fmt_object(m)
    assert "0.510" in s and "25/49" in s
    assert "0.800" in s and "24/30" in s


def test_train_detector_reports_nested_thresholds_and_a_separate_deployment_point(tmp_path):
    """The reported operating point must never be the one fit on the rows it scores.
    The sidecar therefore carries BOTH: per-fold thresholds behind the reported
    metrics, and one pooled deployment threshold used only for scoring new runs."""
    feats, labels = _synthetic_features(tmp_path)
    out = tmp_path / "m.joblib"
    r = CliRunner().invoke(main, ["train-detector", "--no-consensus", "--features", str(feats),
                                  "--labels", str(labels), "--out", str(out),
                                  "--half-width-m", "8.5"])
    assert r.exit_code == 0, r.output
    meta = json.loads(out.with_suffix(".json").read_text())
    assert meta["threshold_scope"] == "deployment"
    assert meta["metrics"]["window"]["threshold_mode"] == "nested-per-fold"
    assert len(meta["folds"]) == meta["cv"]["n_folds"]
    assert all(np.isfinite(f["threshold"]) for f in meta["folds"])
    # the biased pooled point is kept, but demoted and labelled
    assert "window_pooled" in meta["metrics"]
    assert "nested-per-fold" in r.output
    assert "BIASED" in r.output


def test_fixed_threshold_policy_sets_every_fold_and_the_deployment_threshold(tmp_path):
    """threshold_policy: fixed (2026-10-04) — the value comes from the config, not from
    the training scores, and it must reach EVERY fold too: a chain corpus run is scored
    with its fold's threshold, so a fold left on max_f1 would silently ignore it."""
    feats, labels = _synthetic_features(tmp_path)
    cfg = tmp_path / "cfg.yaml"
    cfg.write_text("objects:\n  model_kind: lda\n  feature_set: acoustic\n"
                   "  threshold_policy: fixed\n  threshold_fixed: 0.3\n")
    out = tmp_path / "m.joblib"
    r = CliRunner().invoke(main, ["train-detector", "--no-consensus", "--features", str(feats),
                                  "--labels", str(labels), "--out", str(out),
                                  "--half-width-m", "8.5", "--config", str(cfg)])
    assert r.exit_code == 0, r.output
    meta = json.loads(out.with_suffix(".json").read_text())
    assert meta["threshold_policy"] == "fixed"
    assert meta["threshold_fixed"] == 0.3
    assert meta["threshold"] == 0.3
    assert [f["threshold"] for f in meta["folds"]] == [0.3] * len(meta["folds"])
    # the pooled point is not "fit on the rows it scores" under a fixed threshold
    assert "not fit on these rows" in r.output and "BIASED" not in r.output


def test_detect_objects_scores_a_fixed_policy_model_at_that_threshold(tmp_path):
    """End to end: the fixed value is the threshold detect-objects applies, and the
    report panel can read it from detections_meta.json's model block."""
    feats, labels = _synthetic_features(tmp_path)
    cfg = tmp_path / "cfg.yaml"
    cfg.write_text("objects:\n  model_kind: lda\n  feature_set: acoustic\n"
                   "  threshold_policy: fixed\n  threshold_fixed: 0.3\n")
    model = tmp_path / "m.joblib"
    r = CliRunner().invoke(main, ["train-detector", "--no-consensus", "--features", str(feats),
                                  "--labels", str(labels), "--out", str(model),
                                  "--half-width-m", "8.5", "--cv-mode", "auto",
                                  "--config", str(cfg)])
    assert r.exit_code == 0, r.output
    run = _windows_table(tmp_path, feats)
    r = CliRunner().invoke(main, ["detect-objects", "--run-dir", str(run), "--model", str(model),
                                  "--half-width-m", "8.5", "--use-base-model"])
    assert r.exit_code == 0, r.output
    meta = json.loads((run / "05_objects" / "detections_meta.json").read_text())
    assert meta["threshold"] == 0.3
    assert meta["model"]["threshold_policy"] == "fixed"
    assert meta["model"]["threshold_fixed"] == 0.3


def test_fixed_threshold_policy_without_a_value_is_a_clean_error(tmp_path):
    feats, labels = _synthetic_features(tmp_path)
    cfg = tmp_path / "cfg.yaml"
    cfg.write_text("objects:\n  model_kind: lda\n  feature_set: acoustic\n"
                   "  threshold_policy: fixed\n")
    r = CliRunner().invoke(main, ["train-detector", "--no-consensus", "--features", str(feats),
                                  "--labels", str(labels), "--out", str(tmp_path / "m.joblib"),
                                  "--half-width-m", "8.5", "--config", str(cfg)])
    assert r.exit_code != 0
    assert "threshold_fixed" in r.output


def _detect_fixture(tmp_path, group_name="newsite_a"):
    from tests.test_ml_detect import _run_and_model
    return _run_and_model(tmp_path, groups=(group_name, "newsite_b"),
                          run_name=group_name)


def test_detect_objects_uses_the_holdout_fold_by_default_and_announces_it(tmp_path):
    run_dir, model_path = _detect_fixture(tmp_path)
    r = CliRunner().invoke(main, ["detect-objects", "--run-dir", str(run_dir),
                                  "--model", str(model_path)])
    assert r.exit_code == 0, r.output
    assert "scored by: fold:newsite_a" in r.output
    meta = json.loads((run_dir / "05_objects" / "detections_meta.json").read_text())
    assert meta["scored_by"] == "fold:newsite_a"
    assert meta["threshold_source"] == "fold"


def test_detect_objects_use_base_model_flag_overrides_and_warns(tmp_path):
    run_dir, model_path = _detect_fixture(tmp_path)
    r = CliRunner().invoke(main, ["detect-objects", "--run-dir", str(run_dir),
                                  "--model", str(model_path), "--use-base-model"])
    assert r.exit_code == 0, r.output
    assert "scored by: base-model" in r.output
    assert "IN-SAMPLE" in r.output
    meta = json.loads((run_dir / "05_objects" / "detections_meta.json").read_text())
    assert meta["scored_by"] == "base-model"


def test_train_detector_feature_set_defaults_to_config_and_is_recorded(tmp_path):
    """Mirrors --kind: the sidecar and the terminal must both show the effective
    feature set AND whether it came from config or an override, because the two
    produce materially different models (acoustic generalizes across runs; full
    does not - PR-AUC 0.187 vs 0.111 on the real corpus)."""
    feats, labels = _synthetic_features(tmp_path)
    out = tmp_path / "m.joblib"
    r = CliRunner().invoke(main, ["train-detector", "--no-consensus", "--features", str(feats),
                                  "--labels", str(labels), "--out", str(out),
                                  "--half-width-m", "8.5"])
    assert r.exit_code == 0, r.output
    meta = json.loads(out.with_suffix(".json").read_text())
    assert meta["feature_set"] == "acoustic"
    assert meta["feature_set_source"] == "config"
    assert meta["features"] == ds.FEATURE_SETS["acoustic"]
    assert "acoustic (from config)" in r.output


def test_train_detector_feature_set_override_reaches_the_design_matrix(tmp_path):
    """The chosen set must reach the DESIGN MATRIX, not just the sidecar — a model
    labelled 'full' but fit on 17 columns would be scored against the wrong feature
    list by score_run, which trusts meta['features'] unconditionally."""
    feats, labels = _synthetic_features(tmp_path)
    out = tmp_path / "m.joblib"
    r = CliRunner().invoke(main, ["train-detector", "--no-consensus", "--features", str(feats),
                                  "--labels", str(labels), "--out", str(out),
                                  "--half-width-m", "8.5", "--feature-set", "full"])
    assert r.exit_code == 0, r.output
    meta = json.loads(out.with_suffix(".json").read_text())
    assert meta["feature_set"] == "full"
    assert meta["feature_set_source"] == "override"
    assert meta["features"] == ds.FEATURE_SETS["full"]
    assert len(meta["features"]) == len(ds.FEATURE_SETS["full"])
    assert "full (from override)" in r.output


def test_train_detector_rejects_an_unknown_feature_set(tmp_path):
    feats, labels = _synthetic_features(tmp_path)
    r = CliRunner().invoke(main, ["train-detector", "--no-consensus", "--features", str(feats),
                                  "--labels", str(labels),
                                  "--out", str(tmp_path / "m.joblib"),
                                  "--half-width-m", "8.5", "--feature-set", "nope"])
    assert r.exit_code != 0


def test_train_detector_cv_blocks_flag_sets_the_fold_count(tmp_path):
    """80/20 rotated five times is 5 folds. The count used to come only from
    objects.cv_blocks, so asking for a spatial 5-fold meant editing the config —
    the fold count is a CV choice, not a property of the corpus."""
    feats, labels = _synthetic_features(tmp_path)
    out = tmp_path / "models" / "m.joblib"
    r = CliRunner().invoke(main, ["train-detector", "--no-consensus", "--features", str(feats),
                                  "--labels", str(labels), "--out", str(out),
                                  "--half-width-m", "8.5", "--cv-blocks", "3"])
    assert r.exit_code == 0, r.output
    meta = json.loads(out.with_suffix(".json").read_text())
    assert meta["cv"]["n_blocks"] == 3
    assert len(meta["folds"]) == 3


def test_cv_blocks_defaults_to_five_for_eighty_twenty():
    """The default was 4 (75/25); 80/20 was what was actually asked for."""
    from zanjerobot.config import ObjectsConfig

    assert ObjectsConfig().cv_blocks == 5


# --- --cv-mode both: the pair scored in one run -------------------------------------
#
# Leave-one-run-out and the pooled spatial fold answer different questions and the
# weaker one always scores higher (measured on the real corpus: 0.368 pooled-spatial
# against 0.262 across-run). Producing them in separate invocations is how a writeup
# ends up quoting whichever was run last, or two numbers taken against different
# tables. `both` makes them one artifact with a scope on each.

def _two_group_features(tmp_path):
    """The synthetic corpus, split into two runs so leave-one-run-out is well posed."""
    feats, labels = _synthetic_features(tmp_path)
    df = pd.read_csv(feats)
    half = len(df) // 2
    g = np.where(np.arange(len(df)) < half, "a", "b")
    df["run"] = g
    df["group"] = g
    df.to_csv(feats, index=False)
    return feats, labels


def _train_both(tmp_path, feats, labels, *extra):
    out = tmp_path / "models" / "d.joblib"
    r = CliRunner().invoke(main, ["train-detector", "--no-consensus",
                                  "--features", str(feats), "--labels", str(labels),
                                  "--out", str(out), *extra])
    return r, out.with_suffix(".json")


def test_cv_mode_both_scores_the_pair_in_one_run(tmp_path):
    feats, labels = _two_group_features(tmp_path)

    r, sidecar = _train_both(tmp_path, feats, labels, "--cv-mode", "both")

    assert r.exit_code == 0, r.output
    meta = json.loads(sidecar.read_text())
    assert meta["cv"]["scope"] == "across-run"                 # headline stays the claim
    assert meta["cv_secondary"]["scope"] == "pooled-spatial"
    assert meta["metrics"]["window"]["scope"] == "across-run"
    assert meta["metrics"]["window_secondary"]["scope"] == "pooled-spatial"
    # both carry a real PR-AUC and the companion carries its own interval
    assert 0.0 <= meta["metrics"]["window_secondary"]["pr_auc"] <= 1.0
    assert "lo" in meta["metrics"]["window_secondary"]["pr_auc_ci_object"]
    assert "Quote as a PAIR" in r.output


def test_cv_mode_both_leaves_the_default_run_untouched(tmp_path):
    """Without the flag there is no companion — and no empty key pretending to be one."""
    feats, labels = _two_group_features(tmp_path)

    r, sidecar = _train_both(tmp_path, feats, labels)

    assert r.exit_code == 0, r.output
    meta = json.loads(sidecar.read_text())
    assert meta["cv_secondary"] is None
    assert "window_secondary" not in meta["metrics"]


# --- the sidecar's n_train is the fold's REAL training slice ------------------------
#
# It used to be derived as len(oof_p) - len(test_idx), i.e. the complement of the test
# set. That silently ignores the straddling-polygon drop and the seam buffer, which
# remove rows from a fold WITHOUT moving them to the test set. Under leave-one-run-out
# the two remove nothing, so the derivation was accidentally right; under pooled
# spatial blocks they withhold 0.6-2.4% per fold on the real corpus, and the sidecar
# reported those rows as trained-on.

def test_sidecar_n_train_excludes_rows_the_buffer_withheld(tmp_path):
    feats, labels = _two_group_features(tmp_path)

    r, sidecar = _train_both(tmp_path, feats, labels, "--cv-mode", "block")

    assert r.exit_code == 0, r.output
    meta = json.loads(sidecar.read_text())
    total = meta["rows_after_filter"]
    folds = meta["folds"]
    assert folds, "no folds recorded"
    # Every fold: train + test <= total, and at least one fold is strictly less,
    # because a block boundary cutting continuous ground always strands something.
    for f in folds:
        assert f["n_train"] + f["n_test"] <= total, f
    assert any(f["n_train"] + f["n_test"] < total for f in folds), (
        "no fold withheld anything — the derived figure would have been fine, so this "
        "corpus cannot tell the two apart")


def test_sidecar_n_train_matches_the_splitter(tmp_path):
    """Pin it to the split itself, not to an arithmetic identity."""
    import pandas as pd
    from zanjerobot.ml import cv, dataset as ds
    from zanjerobot.cli import load_config

    feats, labels = _two_group_features(tmp_path)
    r, sidecar = _train_both(tmp_path, feats, labels, "--cv-mode", "block")
    assert r.exit_code == 0, r.output

    cfg = load_config(None)
    df = ds.attach_label_ids(pd.read_csv(feats), labels)
    split = cv.make_splitter(df, buffer_m=cfg.objects.cv_buffer_m,
                             n_blocks=cfg.objects.cv_blocks, mode="block")
    expected = sorted(len(tr) for tr, _ in split.folds)
    got = sorted(f["n_train"] for f in json.loads(sidecar.read_text())["folds"])
    assert got == expected, (got, expected)


# --- --cv-mode chain: runs laid end to end in canal order, cut into k equal lengths --

def test_cv_mode_chain_records_its_scope_fold_count_and_inferred_order(tmp_path):
    feats, labels = _two_group_features(tmp_path)   # 'a' then 'b', northward

    r, sidecar = _train_both(tmp_path, feats, labels, "--cv-mode", "chain",
                             "--cv-blocks", "4")

    assert r.exit_code == 0, r.output
    meta = json.loads(sidecar.read_text())
    assert meta["cv"]["mode"] == "chained-s_along-blocks"
    assert meta["cv"]["scope"] == "chained-spatial"
    assert meta["cv"]["n_folds"] == 4
    assert meta["cv"]["chain_order"] == ["a", "b"]
    assert meta["cv"]["chain_order_source"] == "geography"


def test_chain_order_flag_overrides_geography_and_is_recorded(tmp_path):
    feats, labels = _two_group_features(tmp_path)

    r, sidecar = _train_both(tmp_path, feats, labels, "--cv-mode", "chain",
                             "--chain-order", "b,a")

    assert r.exit_code == 0, r.output
    meta = json.loads(sidecar.read_text())
    assert meta["cv"]["chain_order"] == ["b", "a"]
    assert meta["cv"]["chain_order_source"] == "override"


def test_chain_order_naming_an_unknown_run_is_a_clean_error(tmp_path):
    feats, labels = _two_group_features(tmp_path)

    r, _ = _train_both(tmp_path, feats, labels, "--cv-mode", "chain",
                       "--chain-order", "a,zzz")

    assert r.exit_code != 0
    assert "chain_order" in r.output


def test_chain_order_without_chain_mode_is_refused_not_ignored(tmp_path):
    feats, labels = _two_group_features(tmp_path)

    r, _ = _train_both(tmp_path, feats, labels, "--cv-mode", "block",
                       "--chain-order", "b,a")

    # exit 1 = our refusal (ClickException); exit 2 would be click not knowing the flag
    assert r.exit_code == 1, r.output
    assert "--chain-order only applies to --cv-mode chain" in r.output


def test_detect_objects_on_a_single_run_corpus_does_not_claim_a_holdout_fold(tmp_path):
    """One run means within-run spatial blocks: every fold trained on most of that run.
    None of them held it out, so scoring it must fall back to the base model and say
    IN-SAMPLE — not borrow one block's fold and call the map out-of-sample."""
    model, feats = _train(tmp_path)
    run = _windows_table(tmp_path, feats)

    r = CliRunner().invoke(main, ["detect-objects", "--run-dir", str(run),
                                  "--model", str(model), "--half-width-m", "8.5"])

    assert r.exit_code == 0, r.output
    assert "scored by: base-model" in r.output
    assert "IN-SAMPLE" in r.output


# --- objects.cv_mode: the split is a config choice, chain by default ------------------

def test_cv_mode_defaults_to_chain_in_both_the_dataclass_and_the_shipped_config():
    from zanjerobot.config import ObjectsConfig

    assert ObjectsConfig().cv_mode == "chain"
    assert load_config(None).objects.cv_mode == "chain"


def test_train_detector_takes_cv_mode_from_config_and_records_the_source(tmp_path):
    feats, labels = _two_group_features(tmp_path)

    r, sidecar = _train_both(tmp_path, feats, labels)

    assert r.exit_code == 0, r.output
    meta = json.loads(sidecar.read_text())
    assert meta["cv"]["mode"] == "chained-s_along-blocks"
    assert meta["cv"]["mode_source"] == "config"
    assert "cv mode: chain (from config)" in r.output


def test_cv_mode_flag_overrides_config_and_is_recorded(tmp_path):
    feats, labels = _two_group_features(tmp_path)

    r, sidecar = _train_both(tmp_path, feats, labels, "--cv-mode", "group")

    assert r.exit_code == 0, r.output
    meta = json.loads(sidecar.read_text())
    assert meta["cv"]["mode"] == "leave-one-group-out"
    assert meta["cv"]["mode_source"] == "override"


def test_config_cv_blocks_sets_the_chain_fold_count(tmp_path):
    feats, labels = _two_group_features(tmp_path)
    cfg = tmp_path / "cfg.yaml"
    cfg.write_text("objects:\n  model_kind: rf\n  feature_set: acoustic\n"
                   "  cv_mode: chain\n  cv_blocks: 3\n")

    r, sidecar = _train_both(tmp_path, feats, labels, "--config", str(cfg))

    assert r.exit_code == 0, r.output
    meta = json.loads(sidecar.read_text())
    assert meta["cv"]["n_blocks"] == 3
    assert len(meta["folds"]) == 3


def test_an_unknown_config_cv_mode_is_a_clean_error(tmp_path):
    feats, labels = _two_group_features(tmp_path)
    cfg = tmp_path / "cfg.yaml"
    cfg.write_text("objects:\n  cv_mode: random\n")

    r, _ = _train_both(tmp_path, feats, labels, "--config", str(cfg))

    assert r.exit_code == 1, r.output
    assert "cv_mode" in r.output


def test_chain_order_works_when_chain_comes_from_config(tmp_path):
    feats, labels = _two_group_features(tmp_path)

    r, sidecar = _train_both(tmp_path, feats, labels, "--chain-order", "b,a")

    assert r.exit_code == 0, r.output
    assert json.loads(sidecar.read_text())["cv"]["chain_order"] == ["b", "a"]


def test_chain_sidecar_carries_its_layout_so_windows_can_be_scored_out_of_fold(tmp_path):
    from zanjerobot.ml.cv import chain_fold_of

    feats, labels = _two_group_features(tmp_path)

    r, sidecar = _train_both(tmp_path, feats, labels, "--cv-blocks", "3")

    assert r.exit_code == 0, r.output
    chain = json.loads(sidecar.read_text())["cv"]["chain"]
    assert chain["chain_layout"]["order"] == ["a", "b"]
    assert len(chain["fold_blocks"]) == 3
    # the persisted copy is usable on its own: run 'a' s=0 is the start of the chain
    assert chain_fold_of(chain, np.array(["a"]), np.array([0.0])).tolist() == [0]


def test_train_detector_reports_pr_auc_per_fold(tmp_path):
    """The pooled out-of-fold PR-AUC can sit below every single fold's when folds differ
    in prevalence (measured on the real chain split: pooled 0.445, folds 0.56-0.91). The
    per-fold numbers are what show that, so they are printed and kept."""
    feats, labels = _two_group_features(tmp_path)

    r, sidecar = _train_both(tmp_path, feats, labels, "--cv-blocks", "3")

    assert r.exit_code == 0, r.output
    per = json.loads(sidecar.read_text())["fold_metrics"]
    assert [f["fold"] for f in per] == [0, 1, 2]
    for f in per:
        assert f["n_test"] > 0 and f["n_object"] >= 0
        # sklearn's average precision can land a hair over 1.0 on a perfect fold
        assert f["pr_auc"] is None or 0.0 <= f["pr_auc"] <= 1.0 + 1e-9
    assert "PER FOLD" in r.output


def test_detect_objects_scores_a_chain_models_corpus_run_out_of_fold(tmp_path):
    from tests.test_ml_detect import _chain_run_and_model
    run_dir, model_path, _, _ = _chain_run_and_model(tmp_path, buffer_m=5.0)

    r = CliRunner().invoke(main, ["detect-objects", "--run-dir", str(run_dir),
                                  "--model", str(model_path)])

    assert r.exit_code == 0, r.output
    assert "scored by: chain-folds" in r.output
    assert "IN-SAMPLE" not in r.output
    meta = json.loads((run_dir / "05_objects" / "detections_meta.json").read_text())
    assert meta["scored_by"] == "chain-folds"
    assert meta["threshold_source"] == "chain-folds (per window)"
    assert set(meta["fold_thresholds"]) == {"0", "1"}
    assert meta["n_withheld_near_cut"] > 0
