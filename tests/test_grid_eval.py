"""Out-of-fold scoring against the blinded adjudication grid (zanjerobot.ml.grid_eval).

Every model trained on polygons from the same runs the grid covers, so scoring a run
with the deployment fit is in-sample (RF inflates +0.232 PR-AUC that way). A window is
therefore scored by a fold that never trained on its ground:

* leave-one-run-out — the fold that held the whole run out;
* chain — the fold whose held-out STRETCH contains the window, via the chain layout the
  model sidecar carries, minus windows within the CV buffer of a cut.

A model with neither (pooled blocks, single-run blocks) is refused rather than scored
in-sample.
"""
import json
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from click.testing import CliRunner

from zanjerobot.ml import grid_eval as ge
from zanjerobot.ml.cv import CHAIN_MODE, GROUP_MODE, POOLED_BLOCK_MODE, make_splitter

FEATS = ["f0"]


class _ConstFold:
    """A fold whose every prediction is its own id / 10 — so a score names its fold."""
    def __init__(self, k, held_out_group=None):
        self.k, self.held_out_group = k, held_out_group

    def predict_proba(self, X):
        return np.full(len(X), self.k / 10.0)


class _ConstFoldLogodds(_ConstFold):
    """Like ``_ConstFold``, but also exposes ``predict_logodds`` at a value that is
    deliberately NOT ``logit(k / 10)`` — so a test can tell which path
    ``oof_window_scores(..., scale="logodds")`` actually took."""
    def predict_logodds(self, X):
        return np.full(len(X), self.k * 100.0)


class _ConstProbFold:
    """A fold whose every ``predict_proba`` is a fixed value, with no
    ``predict_logodds`` — for driving the ``scale="logodds"`` fallback's clip
    directly, including AT its boundary, rather than only away from it."""
    def __init__(self, k, p, held_out_group=None):
        self.k, self.p, self.held_out_group = k, p, held_out_group

    def predict_proba(self, X):
        return np.full(len(X), self.p)


def _line_runs():
    """Runs 'a' then 'b' along one northward line, s 0-99 each: chain 0-198, 2 blocks
    cut at 99."""
    rows = []
    for j, g in enumerate("ab"):
        i = np.arange(100, dtype=float)
        rows.append(pd.DataFrame({"group": g, "s_along": i,
                                  "centroid_lat": 33.0 + (100 * j + i) / 111_320.0,
                                  "centroid_lon": -112.0, "label_id": -1}))
    return pd.concat(rows, ignore_index=True)


def _windows(run, s):
    s = np.asarray(s, float)
    return pd.DataFrame({"run": run, "s_along": s, "f0": 0.0, "ground_range": 3.0})


def _chain_model(buffer_m=0.0, folds=None):
    sp = make_splitter(_line_runs(), buffer_m=0.0, n_blocks=2, mode="chain")
    det = SimpleNamespace(folds=folds if folds is not None else [_ConstFold(1), _ConstFold(2)])
    meta = {"features": FEATS, "filters": {"min_ground_range_m": 1.0, "wall_margin_m": 1.0},
            "cv": {"mode": CHAIN_MODE, "buffer_m": buffer_m, "chain": sp.meta}}
    return det, meta


def test_a_chain_model_scores_each_window_with_the_fold_that_held_its_stretch_out():
    det, meta = _chain_model()
    w = _windows("b", [10.0, 50.0])            # chain 109 and 149: both past the cut

    p = ge.oof_window_scores(det, meta, "a", _windows("a", [10.0]), n=np.zeros(1), W=8.0)
    q = ge.oof_window_scores(det, meta, "b", w, n=np.zeros(2), W=8.0)

    assert p.tolist() == [0.1]
    assert q.tolist() == [0.2, 0.2]


def test_a_chain_window_inside_the_buffer_of_a_cut_is_not_scored():
    det, meta = _chain_model(buffer_m=5.0)

    p = ge.oof_window_scores(det, meta, "a", _windows("a", [96.0, 80.0]),
                             n=np.zeros(2), W=8.0)

    assert np.isnan(p[0]) and p[1] == pytest.approx(0.1)


def test_a_leave_one_run_out_model_scores_a_run_with_the_fold_that_held_it_out():
    det = SimpleNamespace(folds=[_ConstFold(3, "a"), _ConstFold(4, "b")])
    meta = {"features": FEATS, "filters": {"min_ground_range_m": 1.0, "wall_margin_m": 1.0},
            "cv": {"mode": GROUP_MODE, "buffer_m": 7.5}}

    p = ge.oof_window_scores(det, meta, "b", _windows("b", [1.0, 2.0]),
                             n=np.zeros(2), W=8.0)

    assert p.tolist() == [0.4, 0.4]


def test_a_model_with_no_out_of_fold_path_for_the_run_is_refused():
    det = SimpleNamespace(folds=[_ConstFold(0), _ConstFold(1)])
    meta = {"features": FEATS, "filters": {"min_ground_range_m": 1.0, "wall_margin_m": 1.0},
            "cv": {"mode": POOLED_BLOCK_MODE, "buffer_m": 7.5}}

    with pytest.raises(ValueError, match="out-of-fold"):
        ge.oof_window_scores(det, meta, "a", _windows("a", [1.0]), n=np.zeros(1), W=8.0)


def test_windows_the_artifact_filter_removes_are_not_scored():
    det, meta = _chain_model()
    w = _windows("a", [10.0, 10.0, 10.0])
    w.loc[1, "ground_range"] = 0.5                     # nadir
    w.loc[2, "f0"] = np.nan                            # undecidable feature

    p = ge.oof_window_scores(det, meta, "a", w, n=np.array([0.0, 0.0, 7.5]), W=8.0)

    assert p[0] == pytest.approx(0.1) and np.isnan(p[1]) and np.isnan(p[2])
    far = ge.oof_window_scores(det, meta, "a", _windows("a", [10.0]),
                               n=np.array([7.5]), W=8.0)      # past W - wall margin
    assert np.isnan(far[0])


def test_oof_window_scores_default_scale_is_unchanged():
    """The default (no ``scale`` passed) must reproduce every pre-existing caller's
    behaviour bit for bit -- this is the same assertion as
    ``test_a_chain_model_scores_each_window_with_the_fold_that_held_its_stretch_out``,
    kept separate so a regression here is named for what it broke."""
    det, meta = _chain_model()
    p = ge.oof_window_scores(det, meta, "a", _windows("a", [10.0]), n=np.zeros(1), W=8.0)
    assert p.tolist() == [0.1]


def test_oof_window_scores_scale_logodds_uses_predict_logodds_when_available():
    det, meta = _chain_model(folds=[_ConstFoldLogodds(1), _ConstFoldLogodds(2)])

    p = ge.oof_window_scores(det, meta, "a", _windows("a", [10.0]), n=np.zeros(1),
                             W=8.0, scale="logodds")

    assert p.tolist() == [100.0]                      # predict_logodds's own value


def test_oof_window_scores_scale_logodds_falls_back_to_clipped_logit_without_it():
    """Exercises the fallback's clip AT its boundary, not merely away from it: a
    fold whose ``predict_proba`` is already extreme (1 - 1e-9, 1e-9) must have its
    fallback log-odds pinned to the SAME +-ceiling that ``_raw_scores`` would give a
    ``predict_proba``-only estimator (RandomForest) — a missing or broken clip would
    instead show the unclipped, far larger logit of the raw probability."""
    det, meta = _chain_model(folds=[_ConstProbFold(1, 1.0 - 1e-9),
                                    _ConstProbFold(2, 1e-9)])
    ceiling = np.log((1.0 - 1e-6) / 1e-6)               # ~= 13.8155

    p_high = ge.oof_window_scores(det, meta, "a", _windows("a", [10.0]), n=np.zeros(1),
                                  W=8.0, scale="logodds")
    p_low = ge.oof_window_scores(det, meta, "b", _windows("b", [10.0]), n=np.zeros(1),
                                 W=8.0, scale="logodds")

    assert p_high[0] == pytest.approx(ceiling)
    assert p_low[0] == pytest.approx(-ceiling)


def test_oof_window_scores_rejects_an_unknown_scale():
    det, meta = _chain_model()
    with pytest.raises(ValueError, match="scale"):
        ge.oof_window_scores(det, meta, "a", _windows("a", [10.0]), n=np.zeros(1),
                             W=8.0, scale="bogus")


def test_cell_scores_take_the_max_window_and_keep_only_judged_mid_canal_cells():
    cells = pd.DataFrame({
        "cell_id": ["A", "B", "C", "D"],
        "s_lo": [0.0, 5.0, 10.0, 15.0], "s_hi": [5.0, 10.0, 15.0, 20.0],
        "n_lo": [0.0] * 4, "n_hi": [2.0] * 4,
        "stratum": ["mid-canal", "mid-canal", "near-wall", "mid-canal"],
        "truth": ["O", "B", "O", "unassessable"]})
    s = np.array([1.0, 2.0, 6.0, 11.0, 16.0, 7.0])
    n = np.array([1.0, 1.0, 1.0, 1.0, 1.0, 3.0])               # last one outside n band
    p = np.array([0.2, 0.7, 0.3, 0.9, 0.9, 0.99])

    out = ge.cell_scores(cells, s, n, p)

    assert out["cell_id"].tolist() == ["A", "B"]
    assert out["y"].tolist() == [1, 0]
    assert out["p"].tolist() == [0.7, 0.3]


def _grid_run(tmp_path, name, lat0, rng):
    """A results/<name>/ holding what score-grid reads: windows.csv, canal frame meta,
    canal_trim.json and an adjudicated grid over the same ground."""
    run = tmp_path / "results" / name
    (run / "05_objects").mkdir(parents=True)
    (run / "03_sidescan").mkdir(parents=True)
    n = 300
    i = np.arange(n, dtype=float)
    lat = lat0 + i / 111_320.0
    y = ((i // 10) % 5 == 0).astype(int)
    feats = {c: rng.normal(size=n) + 2.0 * y for c in ge_features()}
    w = pd.DataFrame({"run": name, "side": "port", "ping_start": i * 4, "ping_end": i * 4 + 8,
                      "samp_start": 100, "samp_end": 288, "centroid_lat": lat,
                      "centroid_lon": -112.0, "s_along": i,
                      # varied: a constant context column makes LDA's SVD degenerate
                      # in train-detector's context-only ablation
                      "depth": rng.normal(1.5, 0.1, n), "ground_range": 3.3,
                      "n_signed": rng.normal(0.0, 1.0, n), **feats,
                      "class": np.where(y == 1, "object", "background"), "group": name})
    w.to_csv(run / "05_objects" / "windows.csv", index=False)
    (run / "canal_frame_meta.json").write_text(json.dumps({
        "centerline_lat": [lat0 - 0.001, lat0 + 0.004], "centerline_lon": [-112.0, -112.0],
        "origin_lat": lat0, "origin_lon": -112.0}))
    (run / "03_sidescan" / "canal_trim.json").write_text(
        json.dumps({"centerline_lat": [], "centerline_lon": [], "half_width_m": 8.5}))
    from zanjerobot.analysis import overlay_figure as ovf
    frame = ovf.frame_from_meta(ovf.load_frame_meta(run))
    s, _ = frame.project(lat, np.full(n, -112.0))
    cells = pd.DataFrame({"cell_id": [f"C{k}" for k in range(n // 10)],
                          "side": "port",
                          "s_lo": s[::10] - 0.5, "s_hi": s[9::10] + 0.5,
                          "n_lo": -1.0, "n_hi": 1.0, "stratum": "mid-canal",
                          "truth": np.where(y[::10] == 1, "O", "B"), "notes": ""})
    cells.to_csv(run / "05_objects" / "adjudication_cells.csv", index=False)
    return run, w


def ge_features():
    from zanjerobot.ml import dataset as ds
    return ds.ACOUSTIC


def test_score_grid_cli_writes_cells_and_a_summary_without_touching_the_runs(tmp_path):
    from zanjerobot.cli import main

    rng = np.random.default_rng(0)
    runs = [_grid_run(tmp_path, g, lat0, rng) for g, lat0 in (("a", 33.0), ("b", 33.003))]
    feats = tmp_path / "features.csv"
    pd.concat([w for _, w in runs], ignore_index=True).to_csv(feats, index=False)
    labels = tmp_path / "labels.geojson"
    labels.write_text(json.dumps({"type": "FeatureCollection", "features": []}))
    model = tmp_path / "m.joblib"
    r = CliRunner().invoke(main, ["train-detector", "--no-consensus", "--features", str(feats),
                                  "--labels", str(labels), "--out", str(model),
                                  "--kind", "lda", "--cv-blocks", "3",
                                  "--results-dir", str(tmp_path / "results")])
    assert r.exit_code == 0, r.output
    before = {p: p.stat().st_mtime_ns for d, _ in runs for p in d.rglob("*") if p.is_file()}
    out = tmp_path / "grid_eval"

    r = CliRunner().invoke(main, ["score-grid", "--model", str(model), "--out", str(out),
                                  "--run-dir", str(runs[0][0]), "--run-dir", str(runs[1][0])])

    assert r.exit_code == 0, r.output
    summary = json.loads((out / "grid_eval.json").read_text())
    assert summary["cv_mode"] == CHAIN_MODE
    assert summary["n_cells"] > 0 and 0.0 <= summary["pr_auc"] <= 1.0 + 1e-9
    assert set(summary["per_run"]) == {"a", "b"}
    cells = pd.read_csv(out / "grid_cells_scored.csv")
    assert len(cells) == summary["n_cells"]
    after = {p: p.stat().st_mtime_ns for d, _ in runs for p in d.rglob("*") if p.is_file()}
    assert after == before, "score-grid must never write into a run directory"

    # S1: cells carry the log-odds score alongside p, and the summary reports the
    # within-fold rank-normalized PR-AUC and the ceiling-tie count.
    assert list(cells.columns) == ["run", "cell_id", "truth", "y", "p", "logodds", "fold"]
    assert np.isfinite(cells["logodds"]).all()
    # every scored cell names the chain fold that scored it (3 blocks: folds 0-2)
    assert cells["fold"].dtype.kind == "i" and set(cells["fold"]) <= {0, 1, 2}
    from scipy.special import expit
    np.testing.assert_allclose(cells["p"].to_numpy(float),
                               expit(cells["logodds"].to_numpy(float)))
    assert 0.0 <= summary["pr_auc_rank_norm"] <= 1.0 + 1e-9
    assert summary["rank_norm_by"] == "fold"
    assert summary["pr_auc_rank_norm"] == pytest.approx(ge._pr_auc_rank_norm(cells, by="fold"))
    # The global max always ties with itself; this is a wiring check (the key
    # exists, is an int, and is at least 1), not a claim about this corpus.
    assert isinstance(summary["n_tied_at_max"], int) and summary["n_tied_at_max"] >= 1
    assert summary["score"] == "calibrated log-odds (max over windows)"
    # Per-run n_tied_at_max sums back to the global count: it names WHICH run(s)
    # the globally-tied-at-max cells fall in, not a count against a local max.
    per_run_tied = [m["n_tied_at_max"] for m in summary["per_run"].values()]
    assert all(isinstance(v, int) for v in per_run_tied)
    assert sum(per_run_tied) == summary["n_tied_at_max"]
    # H2: the key is always present, empty here -- this is a hand-feature (lda/
    # acoustic) model, which needs no embeddings and so has nothing to warn about.
    assert summary["embedding_warnings"] == {}


def test_pr_auc_rank_norm_matches_a_hand_computed_two_fold_toy():
    """Cell scores replaced by their WITHIN-FOLD average rank divided by that fold's
    cell count, then one pooled PR-AUC. (The toy was written for runs; the groups are
    now folds, the default grouping since 2026-11-23, and "run" below reads "fold".)

    Deliberately NOT the disjoint-ranges, equal-run-size toy this test used to have:
    with disjoint per-run ranges and equal counts, per-run normalization can never
    change any cell's rank relative to another run's, so raw log-odds, a pooled
    (non-grouped) rank, and the correctly within-run-normalized rank all give the
    SAME ordering and therefore the SAME PR-AUC -- the test would pass no matter how
    ``_pr_auc_rank_norm`` were implemented. This toy instead uses runs of UNEQUAL
    size (4 vs 2) whose raw log-odds ranges OVERLAP, plus a within-run tie, so that
    getting any one step wrong (dividing by the wrong count, breaking the tie the
    wrong way, ranking globally instead of per run, or not ranking at all) changes
    which cell out-ranks which and therefore changes the PR-AUC.

    Run a (n=4): logodds [0, 1, 1, 3], y [0, 0, 1, 1] -- a tie at 1.0 between a
    background and an object cell.
    Run b (n=2): logodds [1.5, 2.5], y [1, 0] -- both values fall INSIDE run a's
    range (raw ascending order: a0=0 < a1=a2=1 < b0=1.5 < b1=2.5 < a3=3), so
    within-run normalization changes their standing relative to run a's cells.

    Within-run average rank / count:
      run a: ranks of [0,1,1,3] = [1, 2.5, 2.5, 4] (tie averaged) -> /4 = [.25, .625, .625, 1.0]
      run b: ranks of [1.5,2.5] = [1, 2] -> /2 = [.5, 1.0]
    Pooled score/label pairs, sorted by score descending (ties grouped):
      1.0   : a3 (y=1), b1 (y=0)        -- 2 rows, 1 positive
      0.625 : a1 (y=0), a2 (y=1)        -- 2 rows, 1 positive
      0.5   : b0 (y=1)                  -- 1 row,  1 positive
      0.25  : a0 (y=0)                  -- 1 row,  0 positive
    3 positives total (a2, a3, b0). Precision/recall at each threshold step
    (cumulative TP/FP as score decreases):
      score>=1.0  : TP=1, FP=1 -> P=1/2=.5,  R=1/3
      score>=.625 : TP=2, FP=2 -> P=2/4=.5,  R=2/3
      score>=.5   : TP=3, FP=2 -> P=3/5=.6,  R=3/3=1.0
    AP = (1/3-0)*.5 + (2/3-1/3)*.5 + (1-2/3)*.6 = 1/6 + 1/6 + 1/5 = 8/15.
    """
    df = pd.DataFrame({
        "fold":    [0,    0,    0,    0,    1,    1],
        "y":       [0,    0,    1,    1,    1,    0],
        "logodds": [0.0,  1.0,  1.0,  3.0,  1.5,  2.5]})

    rank_norm = ge._pr_auc_rank_norm(df)

    assert rank_norm == pytest.approx(8.0 / 15.0)
    # And explicitly NOT what ranking by raw log-odds alone would give (the bug this
    # metric exists to avoid) -- if this ever matched, the implementation is not
    # doing within-run rank normalization at all.
    from sklearn.metrics import average_precision_score
    raw_ap = float(average_precision_score(df["y"].to_numpy(int),
                                           df["logodds"].to_numpy(float)))
    assert rank_norm != pytest.approx(raw_ap)


def _vgg19_grid_run(tmp_path, name, lat0, rng, y):
    """Like ``_grid_run``, but for a vgg19/linear_probe model: windows carry only the
    key + geometry columns (no hand features -- a vgg19 model reads its 512 from the
    run's own embedding file, joined by key), and ``y`` drives both the embedding's
    planted signal and the grid's truth labels, exactly like ``_grid_run``'s own
    ``y`` does."""
    from zanjerobot.ml import embeddings as E
    run = tmp_path / "results" / name
    (run / "05_objects").mkdir(parents=True)
    (run / "03_sidescan").mkdir(parents=True)
    n = len(y)
    i = np.arange(n, dtype=float)
    lat = lat0 + i / 111_320.0
    w = pd.DataFrame({"run": name, "side": "port", "ping_start": i * 4, "ping_end": i * 4 + 8,
                      "samp_start": 100, "samp_end": 288, "centroid_lat": lat,
                      "centroid_lon": -112.0, "s_along": i, "ground_range": 3.3,
                      "class": "", "group": name})
    w.to_csv(run / "05_objects" / "windows.csv", index=False)
    (run / "canal_frame_meta.json").write_text(json.dumps({
        "centerline_lat": [lat0 - 0.001, lat0 + 0.004], "centerline_lon": [-112.0, -112.0],
        "origin_lat": lat0, "origin_lon": -112.0}))
    (run / "03_sidescan" / "canal_trim.json").write_text(
        json.dumps({"centerline_lat": [], "centerline_lon": [], "half_width_m": 8.5}))
    emb = (rng.normal(size=(n, E.DIM)) + y[:, None] * 3.0).astype(np.float32)
    E.write_run_embeddings(run / "05_objects", w[E.KEY], emb,
                           {"windows_csv_sha256": E.sha256_file(run / "05_objects" / "windows.csv"),
                            "weights_sha256": E.EXPECTED_WEIGHTS_SHA256})
    from zanjerobot.analysis import overlay_figure as ovf
    frame = ovf.frame_from_meta(ovf.load_frame_meta(run))
    s, _ = frame.project(lat, np.full(n, -112.0))
    cells = pd.DataFrame({"cell_id": [f"{name}C{k}" for k in range(n // 10)],
                          "side": "port",
                          "s_lo": s[::10] - 0.5, "s_hi": s[9::10] + 0.5,
                          "n_lo": -1.0, "n_hi": 1.0, "stratum": "mid-canal",
                          "truth": np.where(y[::10] == 1, "O", "B"), "notes": ""})
    cells.to_csv(run / "05_objects" / "adjudication_cells.csv", index=False)
    return run, w, emb


def _vgg19_grid_model(tmp_path, seed=0):
    """Two vgg19 grid runs ("a", "b") plus a linear_probe model trained on them
    leave-one-run-out, with the sidecar's "embeddings" record train-detector writes.
    Returns ``(run_a, run_b, model_path)``."""
    from zanjerobot.ml import model as ml, embeddings as E
    from zanjerobot.ml.cv import Split

    rng = np.random.default_rng(seed)
    n = 200
    y = ((np.arange(n) // 10) % 5 == 0).astype(int)
    run_a, _, emb_a = _vgg19_grid_run(tmp_path, "a", 33.0, rng, y)
    run_b, _, emb_b = _vgg19_grid_run(tmp_path, "b", 33.01, rng, y)

    emb_all = np.concatenate([emb_a, emb_b])
    y_all = np.concatenate([y, y])
    g = np.array(["a"] * n + ["b"] * n, dtype=object)
    folds = [(np.where(g != k)[0], np.where(g == k)[0]) for k in ("a", "b")]
    split = Split(folds, "leave-one-group-out", "across-run")
    det = ml.fit_calibrated(emb_all, y_all, split, kind="linear_probe",
                            feature_names=E.FEATURE_COLS, groups=g)
    model_path = tmp_path / "m.joblib"
    ml.save(det, model_path, sidecar_extra={
        "threshold": 0.5, "min_windows": 2,
        "filters": {"min_ground_range_m": 1.0, "wall_margin_m": 1.0},
        "cv": {"mode": GROUP_MODE, "buffer_m": 0.0},
        "embeddings": {"a": E.sha256_file(run_a / "05_objects" / E.META),
                       "b": E.sha256_file(run_b / "05_objects" / E.META)}})
    return run_a, run_b, model_path


def _reembed(run_dir):
    """Rewrite a run's embedding file set with the SAME windows.csv (so the
    staleness check still passes) but a different meta field, so
    embeddings_vgg19.json's hash moves -- simulating a re-embed after training."""
    from zanjerobot.ml import embeddings as E
    d = run_dir / "05_objects"
    idx = pd.read_csv(d / E.INDEX)
    emb = np.load(d / E.NPY)
    meta = json.loads((d / E.META).read_text())
    meta["device"] = "a different device, to change embeddings_vgg19.json's hash"
    E.write_run_embeddings(d, idx, emb, meta)


def test_score_grid_reports_a_reembedding_warning_for_vgg19_models(tmp_path):
    """H2, at the score_grid level (not just score_run): the summary's
    'embedding_warnings' dict is empty while every scored run's embeddings match
    what the sidecar recorded at training time, and names exactly the run(s) that
    were re-embedded afterward, once one of them is."""
    run_a, run_b, model_path = _vgg19_grid_model(tmp_path)

    _, summary = ge.score_grid(model_path, [run_a, run_b])
    assert summary["embedding_warnings"] == {}

    _reembed(run_a)

    _, summary2 = ge.score_grid(model_path, [run_a, run_b])
    assert set(summary2["embedding_warnings"]) == {"a"}
    assert "retrain" in summary2["embedding_warnings"]["a"]


def test_score_grid_cli_echoes_the_reembedding_warning(tmp_path):
    from zanjerobot.cli import main
    run_a, run_b, model_path = _vgg19_grid_model(tmp_path, seed=1)
    _reembed(run_a)

    r = CliRunner().invoke(main, ["score-grid", "--model", str(model_path),
                                  "--out", str(tmp_path / "grid_out"),
                                  "--run-dir", str(run_a), "--run-dir", str(run_b)])

    assert r.exit_code == 0, r.output
    assert "a" in r.output and "retrain" in r.output


def test_pr_auc_rank_norm_is_none_with_fewer_than_two_classes():
    df = pd.DataFrame({"fold": [0, 0], "y": [0, 0], "logodds": [0.0, 1.0]})
    assert ge._pr_auc_rank_norm(df) is None


# --- ranking within fold (the paper's headline grouping) ---------------------------

def test_rank_within_is_average_rank_over_the_group_size():
    """Ties share their average rank; each group's top cell gets exactly 1.0."""
    s = np.array([0.0, 1.0, 1.0, 3.0, 1.5, 2.5])
    g = np.array([0, 0, 0, 0, 1, 1])

    r = ge.rank_within(s, g)

    assert r.tolist() == [0.25, 0.625, 0.625, 1.0, 0.5, 1.0]
    assert r.dtype == np.float64


def test_rank_within_does_not_depend_on_row_order():
    s = np.array([0.0, 1.0, 1.0, 3.0, 1.5, 2.5])
    g = np.array([0, 0, 0, 0, 1, 1])
    perm = np.array([5, 2, 0, 4, 3, 1])

    assert ge.rank_within(s[perm], g[perm]).tolist() == ge.rank_within(s, g)[perm].tolist()


def test_pr_auc_rank_norm_groups_on_the_column_it_is_told_to():
    """The 8/15 toy, with the grouping carried by ``fold`` and ``run`` set to ONE
    value: by="fold" must reproduce 8/15, by="run" must not (one group = a pooled
    rank, which gives the raw-log-odds ordering)."""
    df = pd.DataFrame({
        "run":     ["r"] * 6,
        "fold":    [0,    0,    0,    0,    1,    1],
        "y":       [0,    0,    1,    1,    1,    0],
        "logodds": [0.0,  1.0,  1.0,  3.0,  1.5,  2.5]})

    by_fold = ge._pr_auc_rank_norm(df, by="fold")
    by_run = ge._pr_auc_rank_norm(df, by="run")

    assert by_fold == pytest.approx(8.0 / 15.0)
    assert by_run != pytest.approx(8.0 / 15.0)


def test_pr_auc_rank_norm_groups_by_fold_by_default():
    df = pd.DataFrame({
        "run":     ["r"] * 6,
        "fold":    [0,    0,    0,    0,    1,    1],
        "y":       [0,    0,    1,    1,    1,    0],
        "logodds": [0.0,  1.0,  1.0,  3.0,  1.5,  2.5]})

    assert ge._pr_auc_rank_norm(df) == pytest.approx(8.0 / 15.0)


def test_pr_auc_rank_norm_rejects_an_unknown_grouping():
    df = pd.DataFrame({"run": ["a", "a"], "y": [0, 1], "logodds": [0.0, 1.0]})
    with pytest.raises(ValueError, match="by"):
        ge._pr_auc_rank_norm(df, by="survey")


def test_oof_window_scores_can_return_the_chain_fold_that_scored_each_window():
    det, meta = _chain_model(buffer_m=5.0)

    p, fold = ge.oof_window_scores(det, meta, "a", _windows("a", [96.0, 80.0]),
                                   n=np.zeros(2), W=8.0, return_fold=True)
    q, fold_b = ge.oof_window_scores(det, meta, "b", _windows("b", [10.0]),
                                     n=np.zeros(1), W=8.0, return_fold=True)

    assert np.isnan(p[0]) and p[1] == pytest.approx(0.1)
    assert fold.tolist() == [-1, 0]                    # inside the buffer: no fold
    assert fold_b.tolist() == [1]


def test_oof_window_scores_returns_minus_one_for_a_filtered_window():
    det, meta = _chain_model()
    w = _windows("a", [10.0, 10.0])
    w.loc[1, "ground_range"] = 0.5                     # nadir: not scored

    _, fold = ge.oof_window_scores(det, meta, "a", w, n=np.zeros(2), W=8.0,
                                   return_fold=True)

    assert fold.tolist() == [0, -1]


def test_oof_window_scores_returns_the_held_out_fold_for_a_leave_one_run_out_model():
    det = SimpleNamespace(folds=[_ConstFold(3, "a"), _ConstFold(4, "b")])
    meta = {"features": FEATS, "filters": {"min_ground_range_m": 1.0, "wall_margin_m": 1.0},
            "cv": {"mode": GROUP_MODE, "buffer_m": 7.5}}

    _, fold = ge.oof_window_scores(det, meta, "b", _windows("b", [1.0, 2.0]),
                                   n=np.zeros(2), W=8.0, return_fold=True)

    assert fold.tolist() == [1, 1]


def test_cell_scores_record_the_majority_fold_of_their_scored_windows():
    """Majority of the SCORED windows; a tie goes to the lower fold; unscored windows
    (NaN score, fold -1) do not vote."""
    cells = pd.DataFrame({
        "cell_id": ["A", "B", "C"],
        "s_lo": [0.0, 5.0, 10.0], "s_hi": [5.0, 10.0, 15.0],
        "n_lo": [0.0] * 3, "n_hi": [2.0] * 3,
        "stratum": ["mid-canal"] * 3, "truth": ["O", "B", "O"]})
    s = np.array([1.0, 2.0, 3.0, 6.0, 7.0, 11.0, 12.0, 13.0])
    n = np.ones(8)
    p = np.array([0.1, 0.2, 0.3, 0.4, 0.5, 0.6, np.nan, np.nan])
    fold = np.array([0, 1, 1, 3, 2, 4, -1, -1])

    out = ge.cell_scores(cells, s, n, p, fold=fold)

    assert out["fold"].tolist() == [1, 2, 4]
    assert out["p"].tolist() == [0.3, 0.5, 0.6]


def test_cell_scores_without_folds_keep_their_original_columns():
    cells = pd.DataFrame({"cell_id": ["A"], "s_lo": [0.0], "s_hi": [5.0], "n_lo": [0.0],
                          "n_hi": [2.0], "stratum": ["mid-canal"], "truth": ["O"]})

    out = ge.cell_scores(cells, np.array([1.0]), np.array([1.0]), np.array([0.4]))

    assert list(out.columns) == ["cell_id", "truth", "y", "p"]
