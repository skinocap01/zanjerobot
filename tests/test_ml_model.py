import numpy as np
import pandas as pd
import pytest

from zanjerobot.ml import model as M
from zanjerobot.ml.cv import Split


def _blobs(n=300, seed=0):
    """Two separable blobs in 4-D at ~10% prevalence, with a 3-block spatial split."""
    rng = np.random.default_rng(seed)
    y = (rng.random(n) < 0.1).astype(int)
    X = rng.normal(size=(n, 4)) + y[:, None] * 2.0
    idx = np.arange(n)
    folds = []
    for b in range(3):
        test = idx[(idx % 3) == b]
        folds.append((idx[(idx % 3) != b], test))
    return X, y, Split(folds, "s_along-blocks", "within-survey-spatial")


@pytest.mark.parametrize("kind", ["lda", "logreg", "rf"])
def test_make_model_returns_a_pipeline_exposing_predict_proba(kind):
    from sklearn.pipeline import Pipeline
    X, y, _ = _blobs()
    pipe = M.make_model(kind)
    assert isinstance(pipe, Pipeline)
    pipe.fit(X, y)
    p = pipe.predict_proba(X)
    assert p.shape == (len(y), 2)


def test_make_model_rejects_unknown_kind():
    with pytest.raises(ValueError, match="kind"):
        M.make_model("svm")


@pytest.mark.parametrize("kind", ["lda", "logreg", "rf"])
def test_fit_calibrated_produces_probabilities_in_unit_interval(kind):
    X, y, split = _blobs()
    det = M.fit_calibrated(X, y, split, kind=kind, feature_names=list("abcd"))
    p = det.oof_p[det.oof_mask]
    assert det.oof_mask.all()                       # these folds cover every row
    assert p.min() >= 0.0 and p.max() <= 1.0
    assert np.isfinite(p).all()
    fresh = det.predict_proba(X)
    assert fresh.shape == (len(y),) and fresh.min() >= 0.0 and fresh.max() <= 1.0


def test_fit_calibrated_names_nonfinite_feature_rows_and_columns():
    """A NaN/inf feature previously crashed deep inside sklearn mid-fold with a bare
    'Input contains NaN' — no hint which rows or columns were at fault, and no
    parity with score_run, which marks the same rows 'undecidable' instead of
    scoring them. The refusal must be ours, and must name the offending column(s)
    and the row count so the operator can find them."""
    X, y, split = _blobs()
    X = X.copy()
    X[5, 1] = np.nan
    X[17, 1] = np.inf
    with pytest.raises(ValueError, match="non-finite") as ei:
        M.fit_calibrated(X, y, split, kind="lda", feature_names=list("abcd"))
    msg = str(ei.value)
    assert "'b'" in msg and "2 row" in msg


def test_fit_calibrated_raises_a_clear_error_when_y_is_globally_single_class():
    """Cheap insurance against a future refactor reordering the pre-loop guard past
    the fold loop: a fully single-class y must fail with our domain message, not a
    raw AxisError/IndexError from _raw_scores indexing a one-column predict_proba."""
    X, y, split = _blobs()
    y = np.zeros_like(y)                             # no objects anywhere
    with pytest.raises(ValueError, match="only one class"):
        M.fit_calibrated(X, y, split, kind="lda", feature_names=list("abcd"))


def _imbalanced_fold_blobs(n=60, seed=1):
    """Balanced overall y, but block 0's TRAINING slice (blocks 1+2) is single-class:
    every class-1 row lives in block 0, so holding block 0 out for testing leaves
    training rows drawn only from blocks 1 and 2, which are entirely background. This
    is reachable in production with a thin survey, a small block, or objects that
    happen to cluster spatially into one block — global y stays balanced throughout."""
    rng = np.random.default_rng(seed)
    idx = np.arange(n)
    block = idx % 3
    y = np.zeros(n, dtype=int)
    y[block == 0] = (rng.random(int((block == 0).sum())) < 0.4).astype(int)
    if y[block == 0].sum() == 0:                     # guarantee >=1 object in block 0
        y[np.where(block == 0)[0][0]] = 1
    X = rng.normal(size=(n, 4)) + y[:, None] * 2.0
    folds = [(idx[block != b], idx[block == b]) for b in range(3)]
    return X, y, Split(folds, "s_along-blocks", "within-survey-spatial")


@pytest.mark.parametrize("kind", ["lda", "logreg", "rf"])
def test_fit_calibrated_raises_a_clear_error_when_a_folds_training_slice_is_single_class(kind):
    """Unfixed, this crashed differently per estimator (AxisError for lda, IndexError for
    rf, and — coincidentally — a ValueError for logreg whose OWN wording happens to
    already contain "only one class", which is why the match below names our specific
    "fold N: training slice" phrasing rather than the more generic text: a looser match
    would let logreg's accidental phrasing pass even without our guard in place).
    Parametrized so all three paths are proven to raise the SAME domain error post-fix."""
    X, y, split = _imbalanced_fold_blobs()
    assert len(np.unique(y)) == 2                    # global y is not the degenerate case
    with pytest.raises(ValueError, match=r"fold \d+: training slice carries only one class"):
        M.fit_calibrated(X, y, split, kind=kind, feature_names=list("abcd"))


def test_fit_calibrated_leaves_rows_in_no_test_fold_unscored():
    X, y, split = _blobs()
    trimmed = Split([(tr, te[:-5]) for tr, te in split.folds], split.mode, split.scope)
    det = M.fit_calibrated(X, y, trimmed, kind="lda", feature_names=list("abcd"))
    assert not det.oof_mask.all()
    assert np.isnan(det.oof_p[~det.oof_mask]).all()


def test_joblib_roundtrip_preserves_predictions(tmp_path):
    X, y, split = _blobs()
    det = M.fit_calibrated(X, y, split, kind="rf", feature_names=list("abcd"))
    path = tmp_path / "models" / "d.joblib"
    sidecar = M.save(det, path, sidecar_extra={"threshold": 0.5})
    assert sidecar.exists() and path.exists()
    back, meta = M.load(path)
    assert meta["kind"] == "rf" and meta["features"] == list("abcd")
    assert meta["threshold"] == 0.5 and "sklearn_version" in meta
    np.testing.assert_allclose(back.predict_proba(X), det.predict_proba(X))


def test_save_rejects_sidecar_extra_that_overlaps_reserved_keys(tmp_path):
    """D2: meta.update(sidecar_extra or {}) previously let a caller silently
    overwrite kind/features/sklearn_version/written_at -- overwriting 'features'
    in particular defeats load()'s feature-mismatch guard, since load() trusts
    whatever is sitting under that key. A caller must never be able to clobber
    these; save() must refuse instead."""
    X, y, split = _blobs()
    det = M.fit_calibrated(X, y, split, kind="lda", feature_names=list("abcd"))
    path = tmp_path / "d.joblib"
    with pytest.raises(ValueError, match="features"):
        M.save(det, path, sidecar_extra={"features": ["x", "y"], "threshold": 0.5})


def test_load_raises_on_feature_list_mismatch(tmp_path):
    X, y, split = _blobs()
    det = M.fit_calibrated(X, y, split, kind="lda", feature_names=list("abcd"))
    path = tmp_path / "d.joblib"
    M.save(det, path)
    with pytest.raises(ValueError, match="feature-list mismatch"):
        M.load(path, feature_names=["a", "b", "c", "z"])


def test_explain_reports_coefficients_for_lda_and_importances_for_rf():
    X, y, split = _blobs()
    lda = M.explain(M.fit_calibrated(X, y, split, kind="lda", feature_names=list("abcd")))
    rf = M.explain(M.fit_calibrated(X, y, split, kind="rf", feature_names=list("abcd")))
    assert list(lda.columns) == ["feature", "value", "kind"]
    assert set(lda["feature"]) == set("abcd")
    assert lda["kind"].iloc[0] == "coefficient"
    assert rf["kind"].iloc[0] == "importance"
    assert rf["value"].min() >= 0.0


# ---------------------------------------------------------------------------
# Fold persistence: scoring a run out-of-sample needs the fold that held it out
# ---------------------------------------------------------------------------

def _two_groups(n=120):
    """Two groups, leave-one-group-out, with a real planted signal."""
    rng = np.random.default_rng(0)
    groups = np.array(["a"] * (n // 2) + ["b"] * (n - n // 2), dtype=object)
    y = (np.arange(n) % 5 == 0).astype(int)
    X = rng.normal(size=(n, 3)) + y[:, None] * 2.0
    folds = [(np.where(groups != g)[0], np.where(groups == g)[0]) for g in ("a", "b")]
    return X, y, groups, Split(folds, "leave-one-group-out", "across-run")


def test_fit_calibrated_retains_one_fold_fit_per_split_fold():
    X, y, groups, split = _two_groups()
    det = M.fit_calibrated(X, y, split, kind="logreg", feature_names=list("abc"),
                           groups=groups)
    assert len(det.folds) == 2
    assert [f.held_out_group for f in det.folds] == ["a", "b"]
    for f in det.folds:
        assert f.predict_proba(X[:4]).shape == (4,)


def test_a_fold_that_trained_on_part_of_a_run_does_not_claim_to_hold_it_out():
    """detect-objects scores a run with the fold whose held_out_group names it and
    calls the map out-of-sample. A spatial fold whose test rows all come from run 'a'
    but whose training slice ALSO holds other rows of 'a' would pass that lookup
    while being partly in-sample — so it must carry no held_out_group."""
    X, y, groups, _ = _two_groups()
    a = np.where(groups == "a")[0]
    b = np.where(groups == "b")[0]
    half = len(a) // 2
    folds = [(np.concatenate([a[half:], b]), a[:half]),     # test = part of 'a' only
             (a, b)]                                          # test = all of 'b'
    split = Split(folds, "chained-s_along-blocks", "chained-spatial")

    det = M.fit_calibrated(X, y, split, kind="logreg", feature_names=list("abc"),
                           groups=groups)

    assert [f.held_out_group for f in det.folds] == [None, "b"]


def test_fold_calibrator_and_threshold_exclude_that_folds_own_test_rows():
    """The whole point of nesting: fold k's calibrator and threshold must be fit on
    rows disjoint from fold k's test set, or the reported operating point has seen
    the data it is scored on."""
    X, y, groups, split = _two_groups()
    det = M.fit_calibrated(X, y, split, kind="logreg", feature_names=list("abc"),
                           groups=groups)
    scored = int(np.isfinite(det.oof_p).sum())
    for f in det.folds:
        in_test = np.zeros(len(y), bool)
        in_test[f.test_idx] = True
        expected = scored - int((in_test & np.isfinite(det.oof_p)).sum())
        assert f.n_calib_rows == expected
        assert np.isfinite(f.threshold)


def test_nested_oof_probabilities_are_produced_for_every_tested_row():
    X, y, groups, split = _two_groups()
    det = M.fit_calibrated(X, y, split, kind="logreg", feature_names=list("abc"),
                           groups=groups)
    assert det.oof_p_nested.shape == det.oof_p.shape
    assert np.isfinite(det.oof_p_nested[det.oof_mask]).all()


def test_save_load_round_trips_fold_fits(tmp_path):
    X, y, groups, split = _two_groups()
    det = M.fit_calibrated(X, y, split, kind="logreg", feature_names=list("abc"),
                           groups=groups)
    out = tmp_path / "m.joblib"
    M.save(det, out, sidecar_extra={"threshold": 0.5})
    back, meta = M.load(out)
    assert [f.held_out_group for f in back.folds] == ["a", "b"]
    np.testing.assert_allclose(back.folds[0].predict_proba(X[:5]),
                               det.folds[0].predict_proba(X[:5]))
    assert [b["held_out_group"] for b in meta["folds"]] == ["a", "b"]
    assert all({"n_train", "n_test", "threshold", "n_calib_rows"} <= set(b)
               for b in meta["folds"])


def test_load_tolerates_a_blob_written_before_fold_persistence(tmp_path):
    """Models already on disk predate this change; they must still score, with no
    folds, rather than raising a KeyError deep inside load()."""
    import json

    import joblib
    X, y, groups, split = _two_groups()
    det = M.fit_calibrated(X, y, split, kind="logreg", feature_names=list("abc"),
                           groups=groups)
    out = tmp_path / "old.joblib"
    joblib.dump({"pipeline": det.pipeline, "calibrator": det.calibrator}, out)
    out.with_suffix(".json").write_text(json.dumps(
        {"kind": "logreg", "features": list("abc")}))
    back, _ = M.load(out)
    assert back.folds == []
    assert back.predict_proba(X[:3]).shape == (3,)


def test_fold_model_for_group_raises_on_an_unknown_group():
    X, y, groups, split = _two_groups()
    det = M.fit_calibrated(X, y, split, kind="logreg", feature_names=list("abc"),
                           groups=groups)
    assert M.fold_model_for_group(det, "a").held_out_group == "a"
    with pytest.raises(KeyError, match="no fold held out"):
        M.fold_model_for_group(det, "nope")


def test_save_refuses_sidecar_extra_that_would_clobber_the_folds_block(tmp_path):
    """`folds` joins kind/features/sklearn_version/written_at as a save()-owned key:
    a caller overwriting it would make the sidecar describe folds the joblib does
    not contain, and score_run trusts the sidecar."""
    X, y, groups, split = _two_groups()
    det = M.fit_calibrated(X, y, split, kind="logreg", feature_names=list("abc"),
                           groups=groups)
    with pytest.raises(ValueError, match="folds"):
        M.save(det, tmp_path / "d.joblib", sidecar_extra={"folds": []})


def test_fit_calibrated_without_groups_still_works_and_leaves_groups_none():
    """Backward compatibility: train-detector calls this without `groups` until the
    CLI is wired up, and every other caller may never pass it."""
    X, y, _, split = _two_groups()
    det = M.fit_calibrated(X, y, split, kind="logreg", feature_names=list("abc"))
    assert len(det.folds) == 2
    assert all(f.held_out_group is None for f in det.folds)


# ---------------------------------------------------------------------------
# S1: unbounded raw scores and calibrated log-odds, to remove ceiling ties
# ---------------------------------------------------------------------------

def test_raw_scores_uses_decision_function_when_the_estimator_has_one():
    """LDA and LogisticRegression expose decision_function -- the estimator's own
    unbounded log-odds, with no clip. On the separable ``_blobs`` toy, a point deep
    in the object region pushes the decision value past +-20; the old
    clipped-logit-of-predict_proba path capped everything at
    log((1 - 1e-6) / 1e-6) ~= 13.815, which is exactly the ceiling this removes."""
    X, y, _ = _blobs()
    pipe = M.make_model("logreg")
    pipe.fit(X, y)
    assert hasattr(pipe, "decision_function")
    raw = M._raw_scores(pipe, X)
    np.testing.assert_allclose(raw, pipe.decision_function(X))

    far = np.full((1, X.shape[1]), 50.0)              # deep in the object region
    raw_far = M._raw_scores(pipe, far)
    assert raw_far[0] > 20.0
    assert raw_far[0] == pytest.approx(pipe.decision_function(far)[0])


def test_raw_scores_falls_back_to_clipped_logit_for_rf():
    """RandomForest has no decision_function -- decision 5 forbids ever requiring
    one, so this fallback must stay exactly what it was before this task."""
    X, y, _ = _blobs()
    pipe = M.make_model("rf")
    pipe.fit(X, y)
    assert not hasattr(pipe, "decision_function")
    raw = M._raw_scores(pipe, X)
    p = np.clip(pipe.predict_proba(X)[:, 1], 1e-6, 1.0 - 1e-6)
    np.testing.assert_allclose(raw, np.log(p / (1.0 - p)))


def test_predict_logodds_agrees_with_predict_proba_and_survives_saturation():
    """predict_proba is expit(predict_logodds) wherever the calibrated probability
    has not rounded to 1.0 in float64. Past that point predict_proba ties every
    confident window at exactly 1.0 -- predict_logodds must stay finite and keep the
    windows in the order their raw decision values actually put them, which is the
    entire point of scoring grid cells by log-odds instead of by probability."""
    from scipy.special import expit
    X, y, split = _blobs()
    det = M.fit_calibrated(X, y, split, kind="logreg", feature_names=list("abcd"))
    p = det.predict_proba(X)
    lo = det.predict_logodds(X)
    assert lo.shape == p.shape
    unsaturated = (p > 1e-9) & (p < 1.0 - 1e-9)
    assert unsaturated.any()
    np.testing.assert_allclose(expit(lo[unsaturated]), p[unsaturated], atol=1e-9)

    # Two rows pushed far along the object direction: both calibrated probabilities
    # round to 1.0 in float64, while the underlying raw decision values stay far
    # apart from each other.
    far = np.array([[100.0] * 4, [10_000.0] * 4])
    p_far = det.predict_proba(far)
    lo_far = det.predict_logodds(far)
    assert (p_far == 1.0).all()                      # the tie predict_proba loses
    assert np.isfinite(lo_far).all()
    assert lo_far[1] > lo_far[0]                      # log-odds keeps them ordered

    # Every FoldFit carries the same guarantee, not just the pooled FittedDetector.
    for f in det.folds:
        lo_f = f.predict_logodds(X[:10])
        p_f = f.predict_proba(X[:10])
        m = (p_f > 1e-9) & (p_f < 1.0 - 1e-9)
        if m.any():
            np.testing.assert_allclose(expit(lo_f[m]), p_f[m], atol=1e-9)


def test_linear_probe_is_v3s_weighted_logreg():
    import pickle
    import numpy as np
    from sklearn.base import clone
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler
    from zanjerobot.ml import model as ml
    rng = np.random.default_rng(0)
    X = rng.normal(size=(200, 6))
    y = (X[:, 0] + 0.5 * rng.normal(size=200) > 1.2).astype(int)
    n_pos, n_neg = int(y.sum()), int(len(y) - y.sum())
    pipe = ml.make_model("linear_probe").fit(X, y)
    ref = Pipeline([("s", StandardScaler()),
                    ("c", LogisticRegression(C=1.0, max_iter=3000,
                                             class_weight={0: 1.0, 1: n_neg / (3 * n_pos)}))]).fit(X, y)
    np.testing.assert_allclose(pipe.decision_function(X), ref.decision_function(X), atol=1e-10)
    assert pipe.named_steps["clf"].lr_.class_weight == {0: 1.0, 1: n_neg / (3 * n_pos)}
    assert hasattr(pipe, "decision_function")
    clone(pipe).fit(X, y)
    np.testing.assert_allclose(pickle.loads(pickle.dumps(pipe)).predict_proba(X),
                               pipe.predict_proba(X))


def test_linear_probe_weight_is_computed_per_fit():
    import numpy as np
    from zanjerobot.ml import model as ml
    X = np.random.default_rng(1).normal(size=(40, 3))
    y1 = np.r_[np.ones(10, int), np.zeros(30, int)]
    y2 = np.r_[np.ones(5, int), np.zeros(35, int)]
    e = ml.ClassWeightedLR()
    assert e.fit(X, y1).lr_.class_weight[1] == 30 / (3 * 10)
    assert e.fit(X, y2).lr_.class_weight[1] == 35 / (3 * 5)


def test_linear_probe_refuses_balanced_weights_and_is_a_kind():
    import pytest
    from zanjerobot.ml import dataset as ds, embeddings as E, model as ml
    assert "linear_probe" in ml.KINDS
    with pytest.raises(ValueError, match="1:3"):
        ml.make_model("linear_probe", balanced_weights=True)
    assert ds.FEATURE_SETS["vgg19"] == E.FEATURE_COLS


def test_fit_calibrated_runs_with_linear_probe():
    import numpy as np
    from zanjerobot.ml import model as ml
    from zanjerobot.ml.cv import Split
    rng = np.random.default_rng(2)
    X = rng.normal(size=(120, 4))
    y = (X[:, 0] > 0.8).astype(int)
    idx = np.arange(120)
    split = Split(folds=[(idx[60:], idx[:60]), (idx[:60], idx[60:])], mode="custom",
                  scope="test")
    det = ml.fit_calibrated(X, y, split, kind="linear_probe")
    assert np.isfinite(det.oof_p).all() and det.predict_proba(X).shape == (120,)
