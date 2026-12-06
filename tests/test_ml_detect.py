import json
import logging

import numpy as np
import pandas as pd
import pytest

from zanjerobot.ml import detect


def _windows(specs):
    """specs = [(ping_start, ping_end, samp_start, samp_end, side), ...] at fixed lat/lon."""
    return pd.DataFrame({
        "run": ["r"] * len(specs),
        "side": [s[4] for s in specs],
        "ping_start": [s[0] for s in specs], "ping_end": [s[1] for s in specs],
        "samp_start": [s[2] for s in specs], "samp_end": [s[3] for s in specs],
        "centroid_lat": [33.0 + 1e-5 * i for i in range(len(specs))],
        "centroid_lon": [-112.0] * len(specs),
        "s_along": [float(s[0]) for s in specs],
        "ground_range": [3.0] * len(specs),
    })


def test_two_separated_blobs_give_two_detections():
    df = _windows([(0, 10, 0, 20, "port"), (5, 15, 10, 30, "port"),
                   (900, 910, 0, 20, "port"), (905, 915, 10, 30, "port")])
    out = detect.cluster_windows(df, np.full(4, 0.9), 0.5, min_windows=1)
    assert len(out) == 2
    assert sorted(out["n_windows"]) == [2, 2]


def test_touching_windows_collapse_into_one_detection():
    """Overlap in BOTH axes is required; these overlap in ping and in sample."""
    df = _windows([(0, 10, 0, 20, "port"), (10, 20, 20, 40, "port"),
                   (20, 30, 40, 60, "port")])
    out = detect.cluster_windows(df, np.full(3, 0.9), 0.5, min_windows=1)
    assert len(out) == 1 and out["n_windows"].iloc[0] == 3


def test_windows_overlapping_in_only_one_axis_stay_separate():
    df = _windows([(0, 10, 0, 20, "port"), (0, 10, 500, 520, "port")])
    out = detect.cluster_windows(df, np.full(2, 0.9), 0.5, min_windows=1)
    assert len(out) == 2


def test_opposite_sides_never_merge():
    df = _windows([(0, 10, 0, 20, "port"), (0, 10, 0, 20, "starboard")])
    out = detect.cluster_windows(df, np.full(2, 0.9), 0.5, min_windows=1)
    assert len(out) == 2


def test_min_windows_suppresses_isolated_single_window_hits():
    df = _windows([(0, 10, 0, 20, "port"), (5, 15, 10, 30, "port"),
                   (900, 910, 0, 20, "port")])
    out = detect.cluster_windows(df, np.full(3, 0.9), 0.5, min_windows=2)
    assert len(out) == 1 and out["n_windows"].iloc[0] == 2


def test_below_threshold_and_nan_windows_are_ignored():
    df = _windows([(0, 10, 0, 20, "port"), (5, 15, 10, 30, "port"), (6, 16, 12, 32, "port")])
    out = detect.cluster_windows(df, np.array([0.9, 0.2, np.nan]), 0.5, min_windows=1)
    assert len(out) == 1 and out["n_windows"].iloc[0] == 1


def test_centroid_is_probability_weighted():
    df = _windows([(0, 10, 0, 20, "port"), (5, 15, 10, 30, "port")])
    out = detect.cluster_windows(df, np.array([0.9, 0.1]), 0.05, min_windows=1)
    assert np.isclose(out["centroid_lat"].iloc[0], 33.0 * 0.9 + 33.00001 * 0.1)
    assert out["p_max"].iloc[0] == 0.9
    assert np.isclose(out["p_mean"].iloc[0], 0.5)


def test_empty_input_returns_empty_frame_with_the_full_schema():
    out = detect.cluster_windows(_windows([(0, 10, 0, 20, "port")]), np.array([0.1]), 0.5)
    assert len(out) == 0 and list(out.columns) == detect.DETECTION_COLUMNS


def test_all_probabilities_nan_returns_empty_frame():
    """Non-finite p must be ignored outright, not crash the isfinite/threshold mask."""
    df = _windows([(0, 10, 0, 20, "port"), (5, 15, 10, 30, "port")])
    out = detect.cluster_windows(df, np.full(2, np.nan), 0.5, min_windows=1)
    assert len(out) == 0 and list(out.columns) == detect.DETECTION_COLUMNS


def test_zero_probability_cluster_centroid_falls_back_to_plain_mean():
    """threshold <= 0 can admit an all-p=0 cluster; the weighted mean's denominator
    is then 0, so this must fall back to a plain mean instead of dividing by zero
    or silently reporting a bogus (0, 0) centroid."""
    df = _windows([(0, 10, 0, 20, "port"), (5, 15, 10, 30, "port")])
    out = detect.cluster_windows(df, np.zeros(2), 0.0, min_windows=1)
    assert len(out) == 1
    assert np.isclose(out["centroid_lat"].iloc[0], (33.0 + 33.00001) / 2)
    assert np.isclose(out["centroid_lon"].iloc[0], -112.0)


def test_detections_geojson_structure():
    df = _windows([(0, 10, 0, 20, "port"), (5, 15, 10, 30, "port")])
    out = detect.cluster_windows(df, np.full(2, 0.8), 0.5, min_windows=1)
    gj = detect.detections_geojson(out)
    assert gj["type"] == "FeatureCollection" and len(gj["features"]) == 1
    feat = gj["features"][0]
    assert feat["geometry"]["type"] == "Point"
    lon, lat = feat["geometry"]["coordinates"]
    assert lon == -112.0 and 33.0 <= lat <= 33.001         # GeoJSON order is lon, lat
    assert set(feat["properties"]) == {"p_max", "p_mean", "n_windows", "side",
                                       "s_along", "ground_range"}


def test_score_run_without_windows_csv_names_the_command_to_run(tmp_path):
    from zanjerobot.config import PipelineConfig
    run = tmp_path / "results" / "r"; run.mkdir(parents=True)
    with pytest.raises(FileNotFoundError, match="--all-windows"):
        detect.score_run(run, tmp_path / "m.joblib", config=PipelineConfig())


def test_cluster_windows_returns_clusters_sorted_by_p_max_descending():
    """D3: report_panel.py's 'Top N detections' table relies on this order -- it
    is a guaranteed contract of cluster_windows, documented in its docstring, not
    an incidental side effect of construction order."""
    df = _windows([(0, 10, 0, 20, "port"), (100, 110, 0, 20, "port"),
                   (200, 210, 0, 20, "port")])
    out = detect.cluster_windows(df, np.array([0.3, 0.9, 0.6]), 0.1, min_windows=1)
    assert list(out["p_max"]) == sorted(out["p_max"], reverse=True)
    assert out["p_max"].iloc[0] == pytest.approx(0.9)


# ---------------------------------------------------------------------------
# I2 — windowing provenance: score_run compares the model's recorded windowing
# geometry against the scored table's own windows_meta.json sidecar.
# ---------------------------------------------------------------------------

from tests.test_ml_cli import _synthetic_features, _train, _windows_table  # noqa: E402

_WINDOWING = {"window_m": 2.0, "range_m": 2.0, "stride_frac": 0.5,
             "nadir_blank_m": 0.3, "k_shadow": 0.5, "glcm_levels": 64,
             "glcm_distance": 5}


def _model_with_windowing(tmp_path, windowing):
    model, feats = _train(tmp_path)
    sidecar = model.with_suffix(".json")
    meta = json.loads(sidecar.read_text())
    meta["windowing"] = windowing
    sidecar.write_text(json.dumps(meta))
    return model, feats


def test_score_run_raises_a_clean_error_on_windowing_geometry_mismatch(tmp_path):
    from zanjerobot.config import PipelineConfig
    model, feats = _model_with_windowing(tmp_path, _WINDOWING)
    run = _windows_table(tmp_path, feats)
    # the scoring table was extracted at a DIFFERENT window_m than training
    (run / "05_objects" / "windows_meta.json").write_text(
        json.dumps({**_WINDOWING, "window_m": 3.0}))
    with pytest.raises(ValueError, match="[Ww]indowing"):
        detect.score_run(run, model, config=PipelineConfig(), half_width_m=8.5)


def test_score_run_succeeds_when_windowing_geometry_matches(tmp_path):
    from zanjerobot.config import PipelineConfig
    model, feats = _model_with_windowing(tmp_path, _WINDOWING)
    run = _windows_table(tmp_path, feats)
    (run / "05_objects" / "windows_meta.json").write_text(json.dumps(_WINDOWING))
    windows, dets, info = detect.score_run(run, model, config=PipelineConfig(),
                                           half_width_m=8.5)
    assert info["n_scored"] > 0


def test_score_run_warns_but_continues_when_scored_table_lacks_windowing_meta(tmp_path, caplog):
    """A windows.csv produced before this change has no windows_meta.json. The model
    DOES carry a recorded windowing geometry, so there is something to check against
    -- but nothing to check it WITH. This must warn loudly on the log, not raise."""
    from zanjerobot.config import PipelineConfig
    model, feats = _model_with_windowing(tmp_path, _WINDOWING)
    run = _windows_table(tmp_path, feats)     # no windows_meta.json written
    with caplog.at_level(logging.WARNING, logger="zanjerobot.ml.detect"):
        windows, dets, info = detect.score_run(run, model, config=PipelineConfig(),
                                               half_width_m=8.5)
    assert info["n_scored"] > 0
    assert any("windows_meta.json" in r.message for r in caplog.records)


def test_score_run_is_silent_when_neither_side_has_windowing_provenance(tmp_path, caplog):
    """A model trained before this change has no 'windowing' key at all -- there is
    nothing to compare, so scoring must proceed exactly as it did before, with no
    new warning noise."""
    from zanjerobot.config import PipelineConfig
    model, feats = _train(tmp_path)                     # no windowing recorded
    run = _windows_table(tmp_path, feats)                # no windows_meta.json either
    with caplog.at_level(logging.WARNING, logger="zanjerobot.ml.detect"):
        windows, dets, info = detect.score_run(run, model, config=PipelineConfig(),
                                               half_width_m=8.5)
    assert info["n_scored"] > 0
    assert not any("windowing" in r.message.lower() for r in caplog.records)


# ---------------------------------------------------------------------------
# Fold-aware scoring: a run in the corpus must be scored by the fold that held it out
# ---------------------------------------------------------------------------

def _cfg():
    from zanjerobot.config import PipelineConfig
    return PipelineConfig()


def _run_and_model(tmp_path, groups=("a", "b"), n=120, run_name=None):
    """A run dir with a scoring table, plus a model trained on two groups.

    Returns ``(run_dir, model_path)``. The run directory NAME is what
    ``detect-objects`` turns into a fold group, so it defaults to ``groups[0]``.
    """
    from zanjerobot.ml import dataset as ds, model as ml
    from zanjerobot.ml.cv import Split

    run_name = run_name or groups[0]
    run_dir = tmp_path / run_name
    (run_dir / "03_sidescan").mkdir(parents=True)
    (run_dir / "05_objects").mkdir(parents=True)
    (run_dir / "03_sidescan" / "canal_trim.json").write_text(
        json.dumps({"centerline_lat": [], "centerline_lon": [], "half_width_m": 8.5}))

    rng = np.random.default_rng(0)
    y = (np.arange(n) % 5 == 0).astype(int)
    cols = {c: rng.normal(size=n) + y * 2.0 for c in ds.ACOUSTIC}
    cols.update({"depth": np.full(n, 1.5), "ground_range": np.full(n, 3.3),
                 "n_signed": rng.normal(0.0, 1.0, n)})
    frame_cols = {"run": [run_name] * n, "side": ["port"] * n,
                  "ping_start": np.arange(n) * 4, "ping_end": np.arange(n) * 4 + 8,
                  "samp_start": [100] * n, "samp_end": [288] * n,
                  "centroid_lat": 33.0 + 1e-5 * np.arange(n),
                  "centroid_lon": np.full(n, -112.0),
                  "s_along": np.arange(n, dtype=float),
                  "class": [""] * n, "group": [""] * n}
    pd.DataFrame({**frame_cols, **cols}).to_csv(
        run_dir / "05_objects" / "windows.csv", index=False)

    X = np.column_stack([cols[c] for c in ds.FEATURE_SETS["full"]])
    g = np.array([groups[0]] * (n // 2) + [groups[1]] * (n - n // 2), dtype=object)
    folds = [(np.where(g != k)[0], np.where(g == k)[0]) for k in groups]
    split = Split(folds, "leave-one-group-out", "across-run")
    det = ml.fit_calibrated(X, y, split, kind="logreg",
                            feature_names=ds.FEATURE_SETS["full"], groups=g)
    model_path = tmp_path / "m.joblib"
    ml.save(det, model_path, sidecar_extra={
        "threshold": 0.5, "min_windows": 2,
        "filters": {"min_ground_range_m": 1.0, "wall_margin_m": 1.25}})
    return run_dir, model_path


def test_score_run_uses_the_named_folds_pipeline(tmp_path):
    """Scoring a run the model TRAINED on with the base pipeline is in-sample. When a
    fold held that run out, score_run must use that fold instead, and say which."""
    run_dir, model_path = _run_and_model(tmp_path)
    _, _, info = detect.score_run(run_dir, model_path, config=_cfg(), fold_group="a")
    assert info["scored_by"] == "fold:a"


def test_score_run_falls_back_to_the_base_model_for_an_unknown_group(tmp_path, caplog):
    run_dir, model_path = _run_and_model(tmp_path)
    with caplog.at_level(logging.WARNING, logger="zanjerobot.ml.detect"):
        _, _, info = detect.score_run(run_dir, model_path, config=_cfg(),
                                      fold_group="never_trained_on")
    assert info["scored_by"] == "base-model"
    assert any("no fold held out" in r.message for r in caplog.records)


def test_score_run_defaults_to_the_base_model_when_no_fold_group_is_given(tmp_path):
    run_dir, model_path = _run_and_model(tmp_path)
    _, _, info = detect.score_run(run_dir, model_path, config=_cfg())
    assert info["scored_by"] == "base-model"


def test_score_run_prefers_the_folds_threshold_over_the_deployment_one(tmp_path):
    run_dir, model_path = _run_and_model(tmp_path)
    meta = json.loads(model_path.with_suffix(".json").read_text())
    fold_thr = [f["threshold"] for f in meta["folds"] if f["held_out_group"] == "a"][0]
    _, _, info = detect.score_run(run_dir, model_path, config=_cfg(), fold_group="a")
    assert info["threshold"] == pytest.approx(fold_thr)
    assert info["threshold"] != pytest.approx(meta["threshold"])


def test_explicit_threshold_still_overrides_the_folds_own(tmp_path):
    run_dir, model_path = _run_and_model(tmp_path)
    _, _, info = detect.score_run(run_dir, model_path, config=_cfg(),
                                  fold_group="a", threshold=0.77)
    assert info["threshold"] == pytest.approx(0.77)


# --- chain models: score each window with the fold that held its STRETCH out ----------
#
# A chain model has no fold that held out a whole run, so the by-run lookup above finds
# nothing and a corpus run would be scored by the base model — in-sample. Instead each
# window is scored by the fold whose held-out stretch contains it (the chain layout the
# sidecar carries), windows inside the CV buffer of a cut are withheld, and every window
# is judged against ITS fold's own threshold.

def test_cluster_windows_accepts_a_per_window_threshold():
    df = _windows([(0, 10, 0, 20, "port"), (900, 910, 0, 20, "port")])

    out = detect.cluster_windows(df, np.array([0.5, 0.5]), np.array([0.4, 0.6]),
                                 min_windows=1)

    assert len(out) == 1 and out["s_along"].iloc[0] == 0.0


def _chain_run_and_model(tmp_path, buffer_m=0.0):
    """Runs 'a' then 'b' along one line, 60 rows (1 m) each: chain 0-118 m, 3 folds
    cut at ~39.3 and ~78.7 m. Run 'a' (s 0-59) spans folds 0 and 1."""
    from zanjerobot.ml import dataset as ds, model as ml
    from zanjerobot.ml.cv import make_splitter

    n = 60
    rng = np.random.default_rng(0)
    rows = []
    for j, g in enumerate("ab"):
        i = np.arange(n, dtype=float)
        rows.append(pd.DataFrame({"group": g, "s_along": i, "label_id": -1,
                                  "centroid_lat": 33.0 + (n * j + i) / 111_320.0,
                                  "centroid_lon": -112.0}))
    train = pd.concat(rows, ignore_index=True)
    y = (np.arange(len(train)) % 5 == 0).astype(int)
    cols = {c: rng.normal(size=len(train)) + y * 2.0 for c in ds.ACOUSTIC}
    X = np.column_stack([cols[c] for c in ds.ACOUSTIC])
    split = make_splitter(train, buffer_m=0.0, n_blocks=3, mode="chain")
    det = ml.fit_calibrated(X, y, split, kind="logreg", feature_names=ds.ACOUSTIC,
                            groups=train["group"].to_numpy(dtype=object))
    model_path = tmp_path / "m.joblib"
    ml.save(det, model_path, sidecar_extra={
        "threshold": 0.5, "min_windows": 2,
        "filters": {"min_ground_range_m": 1.0, "wall_margin_m": 1.25},
        "cv": {"mode": split.mode, "scope": split.scope, "buffer_m": buffer_m,
               "chain": split.meta}})

    run_dir = tmp_path / "a"
    (run_dir / "03_sidescan").mkdir(parents=True)
    (run_dir / "05_objects").mkdir(parents=True)
    (run_dir / "03_sidescan" / "canal_trim.json").write_text(
        json.dumps({"centerline_lat": [], "centerline_lon": [], "half_width_m": 8.5}))
    a = train["group"].to_numpy() == "a"
    win = pd.DataFrame({"run": "a", "side": "port",
                        "ping_start": np.arange(n) * 4, "ping_end": np.arange(n) * 4 + 8,
                        "samp_start": 100, "samp_end": 288,
                        "centroid_lat": train.loc[a, "centroid_lat"].to_numpy(),
                        "centroid_lon": -112.0, "s_along": np.arange(n, dtype=float),
                        "class": "", "group": "", "depth": 1.5, "ground_range": 3.3,
                        "n_signed": 0.0, **{c: v[a] for c, v in cols.items()}})
    win.to_csv(run_dir / "05_objects" / "windows.csv", index=False)
    return run_dir, model_path, det, win


def test_score_run_scores_chain_windows_with_the_fold_that_held_their_stretch_out(tmp_path):
    from zanjerobot.ml import dataset as ds
    run_dir, model_path, det, win = _chain_run_and_model(tmp_path)

    scored, _, info = detect.score_run(run_dir, model_path, config=_cfg(), fold_group="a")

    assert info["scored_by"] == "chain-folds"
    X = win[ds.ACOUSTIC].to_numpy(float)
    s = win["s_along"].to_numpy()
    expect = np.where(s < 39.3, det.folds[0].predict_proba(X), det.folds[1].predict_proba(X))
    assert np.allclose(scored["p_object"].to_numpy(), expect)


def test_score_run_withholds_chain_windows_inside_the_buffer_of_a_cut(tmp_path):
    run_dir, model_path, _, _ = _chain_run_and_model(tmp_path, buffer_m=5.0)

    scored, _, info = detect.score_run(run_dir, model_path, config=_cfg(), fold_group="a")

    s = scored["s_along"].to_numpy()
    p = scored["p_object"].to_numpy()
    near = np.abs(s - 118.0 / 3) < 5.0
    assert near.any() and np.isnan(p[near]).all() and np.isfinite(p[~near]).all()
    assert info["n_withheld_near_cut"] == int(near.sum())


def test_score_run_records_each_chain_folds_threshold(tmp_path):
    run_dir, model_path, det, _ = _chain_run_and_model(tmp_path)

    _, _, info = detect.score_run(run_dir, model_path, config=_cfg(), fold_group="a")

    assert info["fold_thresholds"] == {0: pytest.approx(det.folds[0].threshold),
                                       1: pytest.approx(det.folds[1].threshold)}
    assert info["threshold_source"] == "chain-folds (per window)"


def test_a_run_outside_the_chain_still_falls_back_to_the_base_model(tmp_path, caplog):
    run_dir, model_path, _, _ = _chain_run_and_model(tmp_path)

    with caplog.at_level(logging.WARNING, logger="zanjerobot.ml.detect"):
        _, _, info = detect.score_run(run_dir, model_path, config=_cfg(),
                                      fold_group="a_new_survey")

    assert info["scored_by"] == "base-model"


# ---------------------------------------------------------------------------
# vgg19 models: score_run joins the run's embedding file by window key onto the
# POST-artifact-filter subset (embeddings.py, joined AFTER artifact_filter re-indexes
# df) — a relocation that must survive a shuffled embedding row order and a missing
# key, and must never leak the 512 v### columns into the returned windows table.
# ---------------------------------------------------------------------------

def _vgg19_run_and_model(tmp_path, n=120):
    """A run whose scoring table has a third of its rows dropped by the nadir filter
    (ground_range < 1.0), an embedding file shuffled relative to windows.csv AND
    missing one otherwise-eligible key (row 5), and a linear_probe model trained on
    that embedding."""
    from zanjerobot.ml import model as ml, embeddings as E
    from zanjerobot.ml.cv import Split

    run = "a"
    rd = tmp_path / run
    (rd / "03_sidescan").mkdir(parents=True)
    (rd / "05_objects").mkdir(parents=True)
    (rd / "03_sidescan" / "canal_trim.json").write_text(json.dumps(
        {"centerline_lat": [], "centerline_lon": [], "half_width_m": 8.5}))

    rng = np.random.default_rng(0)
    y = (np.arange(n) % 5 == 0).astype(int)
    gr = np.where(np.arange(n) % 3 == 0, 0.5, 3.3)      # 1/3 of rows dropped by the nadir filter
    win = pd.DataFrame({"run": run, "side": "port", "ping_start": np.arange(n) * 4,
                        "ping_end": np.arange(n) * 4 + 8, "samp_start": 100, "samp_end": 288,
                        "centroid_lat": 33.0 + 1e-5 * np.arange(n), "centroid_lon": -112.0,
                        "s_along": np.arange(n, dtype=float), "class": "", "group": "",
                        "depth": 1.5, "ground_range": gr, "n_signed": 0.0})
    win.to_csv(rd / "05_objects" / "windows.csv", index=False)

    emb = (rng.normal(size=(n, E.DIM)) + y[:, None] * 1.5).astype(np.float32)
    # Shuffle the embedding file's row order relative to windows.csv, and drop row 5's
    # key (it otherwise passes the artifact filter) so one filtered-in row has none.
    order = rng.permutation(n)
    order = order[order != 5]
    E.write_run_embeddings(rd / "05_objects", win.iloc[order][E.KEY].reset_index(drop=True),
                           emb[order],
                           {"windows_csv_sha256": E.sha256_file(rd / "05_objects" / "windows.csv"),
                            "weights_sha256": E.EXPECTED_WEIGHTS_SHA256})

    g = np.array(["a"] * (n // 2) + ["b"] * (n - n // 2), dtype=object)
    folds = [(np.where(g != k)[0], np.where(g == k)[0]) for k in "ab"]
    det = ml.fit_calibrated(emb, y, Split(folds, "leave-one-group-out", "across-run"),
                            kind="linear_probe", feature_names=E.FEATURE_COLS, groups=g)
    model_path = tmp_path / "m.joblib"
    # "embeddings" records this run's embeddings_vgg19.json hash AT TRAINING TIME,
    # exactly as train-detector does -- the record score_run's re-embed warning
    # (H2) compares against.
    ml.save(det, model_path, sidecar_extra={"threshold": 0.5, "min_windows": 2,
                                            "filters": {"min_ground_range_m": 1.0,
                                                        "wall_margin_m": 1.25},
                                            "embeddings": {run: E.sha256_file(
                                                rd / "05_objects" / E.META)}})
    return rd, model_path, det, win, emb


def test_score_run_relocated_join_aligns_rows(tmp_path):
    from zanjerobot.ml import embeddings as E
    rd, model_path, det, win, emb = _vgg19_run_and_model(tmp_path)

    out, _, info = detect.score_run(rd, model_path, config=_cfg())

    assert not (set(E.FEATURE_COLS) & set(out.columns))     # no v### columns leaked
    kept = np.where(win["ground_range"].to_numpy() >= 1.0)[0]
    assert len(out) == len(kept)
    assert (out["ping_start"].to_numpy() == win["ping_start"].to_numpy()[kept]).all()
    expect = det.predict_proba(emb[kept])
    expect[kept == 5] = np.nan
    np.testing.assert_allclose(out["p_object"].to_numpy(), expect, equal_nan=True)
    assert info["n_undecidable"] == 1
    assert info["n_scored"] == len(kept) - 1
    # H2: the embedding file is untouched since training -> no warning.
    assert info["embedding_warning"] is None


def test_score_run_warns_when_the_run_was_reembedded_after_training(tmp_path):
    from zanjerobot.ml import embeddings as E
    rd, model_path, det, win, emb = _vgg19_run_and_model(tmp_path)
    d = rd / "05_objects"
    # Re-embed: write the same file set again with one meta field changed, so the
    # json's hash differs from what the sidecar recorded at training time, without
    # touching windows.csv (still the same windows) or weights_sha256/settings.
    idx = pd.read_csv(d / E.INDEX)
    emb_arr = np.load(d / E.NPY)
    meta = json.loads((d / E.META).read_text())
    meta["device"] = "a different device, to change embeddings_vgg19.json's hash"
    E.write_run_embeddings(d, idx, emb_arr, meta)

    _, _, info = detect.score_run(rd, model_path, config=_cfg())

    assert info["embedding_warning"] is not None
    assert "a" in info["embedding_warning"] and "retrain" in info["embedding_warning"]


def test_score_run_embedding_warning_is_none_for_a_hand_feature_model(tmp_path):
    run_dir, model_path = _run_and_model(tmp_path)

    _, _, info = detect.score_run(run_dir, model_path, config=_cfg())

    assert info["embedding_warning"] is None
