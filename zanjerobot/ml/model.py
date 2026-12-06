"""Estimator factory, out-of-fold calibration and persistence for the object detector.

A thin wrapper over scikit-learn. Everything downstream reads ``predict_proba`` only,
so swapping LDA for a Random Forest is a flag, not a refactor (decision 5).
"""
import json
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin

KINDS = ("lda", "logreg", "rf", "linear_probe")


class ClassWeightedLR(ClassifierMixin, BaseEstimator):
    """Logistic regression with positives weighted n_neg / (neg_ratio * n_pos), the
    weight computed from the rows given to ``fit``: the v3 linear probe's classifier
    (docs/ML/2026-09-27-linear-probe-pre-registration-v3.md, LR512), exactly.

    A deliberate exception to decision 6 (no class re-weighting, see ``make_model``):
    ``fit_calibrated``'s per-fold Platt calibrator is fit on the UNWEIGHTED labels, so
    the calibrated p(object) keeps its real-prevalence meaning, and the recipe has to
    match what v3 tests. Measured: 1:3 vs unweighted differs by +0.002 grid PR-AUC.
    """

    def __init__(self, C=1.0, max_iter=3000, neg_ratio=3):
        self.C = C
        self.max_iter = max_iter
        self.neg_ratio = neg_ratio

    def fit(self, X, y):
        from sklearn.linear_model import LogisticRegression
        y = np.asarray(y, int)
        n_pos, n_neg = int(y.sum()), int(len(y) - y.sum())
        if n_pos == 0 or n_neg == 0:
            raise ValueError("ClassWeightedLR needs both classes in the rows it is fit on")
        self.lr_ = LogisticRegression(
            C=self.C, max_iter=self.max_iter,
            class_weight={0: 1.0, 1: n_neg / (self.neg_ratio * n_pos)}).fit(X, y)
        self.classes_ = self.lr_.classes_
        return self

    def predict_proba(self, X):
        return self.lr_.predict_proba(X)

    def decision_function(self, X):
        return self.lr_.decision_function(X)

    def predict(self, X):
        return self.lr_.predict(X)


def make_model(kind="lda", *, balanced_weights=False, random_state=0,
               rf_min_samples_leaf=1):
    """``StandardScaler`` -> estimator, as one ``Pipeline``.

    ``balanced_weights`` defaults OFF (decision 6). We want p(object) to mean
    "probability this window holds an object" at the true ~10% prevalence; re-weighting
    to 50/50 AND calibrating double-corrects and breaks that meaning. The operating
    point is set by the threshold instead. LDA has no ``class_weight``, so its
    equivalent knob is a flat class prior.
    """
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler
    cw = "balanced" if balanced_weights else None
    if kind == "lda":
        from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
        est = LinearDiscriminantAnalysis(priors=[0.5, 0.5] if balanced_weights else None)
    elif kind == "logreg":
        from sklearn.linear_model import LogisticRegression
        # L2 is already sklearn's default; passing penalty="l2" explicitly triggers a
        # FutureWarning as of sklearn 1.8 (superseded by l1_ratio/C), so it is omitted.
        est = LogisticRegression(max_iter=1000, class_weight=cw)
    elif kind == "rf":
        from sklearn.ensemble import RandomForestClassifier
        # rf_min_samples_leaf is COUPLED to the training set, not a free knob. Measured
        # 2026-09-03 against the blinded adjudication grid, out-of-fold: on the mz/zw
        # CONSENSUS subset leaf=5 scores 0.362 against leaf=1's 0.336 (+0.026, Bonferroni
        # over 11 comparisons +0.002..+0.049), because that subset has 422 object rows to
        # the full store's 1,563 and fully-grown trees overfit. On the FULL store the same
        # setting trends the other way (0.301 vs 0.314). Move it WITH objects.consensus_with
        # or land on a worse cell than either default.
        est = RandomForestClassifier(n_estimators=300, random_state=random_state,
                                      class_weight=cw, n_jobs=-1,
                                      min_samples_leaf=int(rf_min_samples_leaf))
    elif kind == "linear_probe":
        if balanced_weights:
            raise ValueError("linear_probe carries its own fixed 1:3 positive weighting "
                             "(the v3 recipe); balanced_weights must be False")
        est = ClassWeightedLR()
    else:
        raise ValueError(f"kind must be one of {KINDS}, got {kind!r}")
    return Pipeline([("scale", StandardScaler()), ("clf", est)])


def _raw_scores(pipeline, X):
    """A monotone, unbounded score for Platt scaling to calibrate.

    Prefers the fitted estimator's own ``decision_function`` — LDA's and
    LogisticRegression's actual log-odds, with no clip — because the fallback below
    has a hard ceiling: a clipped probability of ``1 - 1e-6`` gives a logit of
    ~13.815 no matter how much more confident the estimator actually is, and every
    window past that point ties. Reading ``decision_function`` only when it exists,
    never REQUIRING it, keeps decision 5's coupling promise: a Random Forest has no
    such method and must keep scoring exactly as before, via the logit of its
    clipped ``predict_proba``. ``hasattr`` is the right test here — on a sklearn
    ``Pipeline`` it is ``False`` whenever the final estimator itself lacks the
    method, so this dispatches per-estimator with no per-kind branching.
    """
    if hasattr(pipeline, "decision_function"):
        return np.asarray(pipeline.decision_function(X), float).ravel()
    p = np.clip(np.asarray(pipeline.predict_proba(X))[:, 1], 1e-6, 1.0 - 1e-6)
    return np.log(p / (1.0 - p))


@dataclass
class FoldFit:
    """One CV fold's own pipeline, calibrator, operating point and held-out group.

    Kept so a run can later be scored by exactly the fold that held it out — the same
    fit whose out-of-fold scores produced that run's share of the reported metric.
    Without this, scoring a run out-of-sample needs a SECOND training invocation, and
    the figure then shows detections from a different model than the report quotes.

    ``calibrator`` and ``threshold`` are fit on rows OUTSIDE ``test_idx`` (see
    :func:`fit_calibrated`), which is what makes metrics assembled from them free of
    threshold- and calibration-selection bias. ``n_calib_rows`` records how many rows
    that was, so the exclusion is checkable rather than asserted.

    ``n_train`` is the size of the fold's ACTUAL training slice. It is stored rather
    than derived, because the obvious derivation — total rows minus test rows —
    silently ignores the straddling-polygon drop and the seam buffer, which remove
    rows from a fold without moving them to the test set. Measured on the real corpus:
    under leave-one-run-out the two protections remove nothing and the derivation is
    accidentally right, but under pooled spatial blocks they withhold 119-451 rows per
    fold (0.6-2.4%), which the derived figure reported as trained-on.
    """
    pipeline: object
    calibrator: object
    held_out_group: object = None
    test_idx: np.ndarray = field(default_factory=lambda: np.zeros(0, int))
    threshold: float = float("nan")
    n_calib_rows: int = 0
    n_train: int = 0

    def predict_proba(self, X):
        """Calibrated ``p(object)`` from THIS fold's pipeline, one value per row."""
        raw = _raw_scores(self.pipeline, np.asarray(X, float)).reshape(-1, 1)
        return np.asarray(self.calibrator.predict_proba(raw))[:, 1]

    def predict_logodds(self, X):
        """Calibrated log-odds from THIS fold's pipeline, one value per row.

        ``predict_proba`` is ``expit`` of this wherever the calibrated probability
        has not saturated to exactly 1.0 in float64 — Platt's calibrator is itself a
        ``LogisticRegression``, whose ``decision_function`` and ``predict_proba``
        are the same sigmoid by construction. Past that saturation point this stays
        finite and keeps windows in the order their raw scores actually put them,
        which a max-over-windows cell score needs and a tied probability cannot
        give it.
        """
        raw = _raw_scores(self.pipeline, np.asarray(X, float)).reshape(-1, 1)
        return np.asarray(self.calibrator.decision_function(raw), float).ravel()


@dataclass
class FittedDetector:
    pipeline: object                       # fitted on ALL rows, for scoring new runs
    calibrator: object                     # one sigmoid over pooled out-of-fold scores
    feature_names: list = field(default_factory=list)
    kind: str = "lda"
    oof_p: np.ndarray = field(default_factory=lambda: np.zeros(0))
    oof_mask: np.ndarray = field(default_factory=lambda: np.zeros(0, bool))
    # Per-fold calibrated scores (bias-free, for REPORTED metrics) and the fold fits.
    # `oof_p` above stays pooled-calibrated and drives the DEPLOYMENT threshold only.
    oof_p_nested: np.ndarray = field(default_factory=lambda: np.zeros(0))
    folds: list = field(default_factory=list)

    def predict_proba(self, X):
        """Calibrated ``p(object)``, one value per row (1-D)."""
        raw = _raw_scores(self.pipeline, np.asarray(X, float)).reshape(-1, 1)
        return np.asarray(self.calibrator.predict_proba(raw))[:, 1]

    def predict_logodds(self, X):
        """Calibrated log-odds, one value per row (1-D). See ``FoldFit.predict_logodds``."""
        raw = _raw_scores(self.pipeline, np.asarray(X, float)).reshape(-1, 1)
        return np.asarray(self.calibrator.decision_function(raw), float).ravel()


def fit_calibrated(X, y, split, *, kind="lda", balanced_weights=False,
                   feature_names=None, groups=None, threshold_policy="max_f1",
                   threshold_recall=0.8, rf_min_samples_leaf=1, threshold_fixed=None):
    """Out-of-fold scores -> one Platt sigmoid -> base fit on all data (decision 7).

    Nested grouped CV inside 4 spatial blocks leaves inner folds too thin to fit
    anything, and isotonic regression would overfit at 202 objects. Pooling the
    out-of-fold raw scores gives spatially honest calibration inputs at ONE level of CV.

    ``oof_p`` is NaN for any row that no fold held out (the straddle guard drops some),
    and ``oof_mask`` marks which rows are scored. Every reported metric uses the mask.
    """
    from sklearn.linear_model import LogisticRegression
    single_class_msg = (
        "the out-of-fold rows carry only one class — cannot fit a calibrator. "
        "Check that every CV fold's held-out block contains both objects and "
        "background.")
    X = np.asarray(X, float); y = np.asarray(y, int)
    bad = ~np.isfinite(X)
    if bad.any():
        # Named here rather than left to sklearn's bare 'Input contains NaN' deep
        # inside a fold fit: the operator needs to know WHICH columns and how many
        # rows. score_run handles the identical rows gracefully (p_object = NaN,
        # counted 'undecidable') — the train side must not score them either, but
        # silently dropping them here would hide a corpus problem, so refuse.
        n_bad_rows = int(bad.any(axis=1).sum())
        names = list(feature_names or [])
        col_desc = ", ".join(repr(names[c]) if c < len(names) else f"column {c}"
                             for c in np.where(bad.any(axis=0))[0])
        raise ValueError(
            f"X contains non-finite values in {n_bad_rows} row(s), column(s) "
            f"{col_desc} — drop or repair these rows before training (score_run "
            "marks the same rows 'undecidable' at score time rather than scoring "
            "them).")
    if len(np.unique(y)) < 2:
        # Caught here, not left to surface later: a single-class y makes every fold's
        # training set single-class too, so the estimator's predict_proba degrades to
        # one column and _raw_scores's [:, 1] throws a confusing IndexError instead of
        # naming the real problem.
        raise ValueError(single_class_msg)
    raw = np.full(len(y), np.nan)
    fold_pipes = []
    for i, (train_idx, test_idx) in enumerate(split.folds):
        # A fold's training slice can be single-class even when y overall is balanced,
        # if that fold's held-out block happens to hold most/all of one class (thin
        # surveys, small blocks, or objects that cluster spatially). Caught here, not
        # left to surface later: an estimator fit on single-class data still fits
        # without error but its predict_proba degrades to one column, and
        # _raw_scores's [:, 1] would throw a bare IndexError/AxisError with no hint
        # this is a data problem rather than a bug.
        train_counts = np.bincount(y[train_idx], minlength=2)
        if len(np.unique(y[train_idx])) < 2:
            raise ValueError(
                f"fold {i}: training slice carries only one class "
                f"(background={train_counts[0]}, object={train_counts[1]}) — "
                f"{single_class_msg}")
        pipe = make_model(kind, balanced_weights=balanced_weights,
                          rf_min_samples_leaf=rf_min_samples_leaf)
        pipe.fit(X[train_idx], y[train_idx])
        # split.folds' test sets are assumed disjoint (true of every Split cv.py
        # builds) — an overlapping test set would silently keep only the last
        # fold's score for the shared rows.
        raw[test_idx] = _raw_scores(pipe, X[test_idx])
        fold_pipes.append((pipe, np.asarray(test_idx, int), np.asarray(train_idx, int)))
    mask = np.isfinite(raw)
    if mask.sum() == 0 or len(np.unique(y[mask])) < 2:
        raise ValueError(single_class_msg)
    calib = LogisticRegression()
    calib.fit(raw[mask].reshape(-1, 1), y[mask])
    base = make_model(kind, balanced_weights=balanced_weights,
                      rf_min_samples_leaf=rf_min_samples_leaf)
    base.fit(X, y)
    oof_p = np.full(len(y), np.nan)
    oof_p[mask] = np.asarray(calib.predict_proba(raw[mask].reshape(-1, 1)))[:, 1]

    # Per-fold calibration and operating point. Fold k's sigmoid and threshold see ONLY
    # rows outside fold k's test set, so metrics assembled from them carry no
    # threshold- or calibration-selection bias. The pooled `calib`/`oof_p` above are
    # untouched: they set the DEPLOYMENT threshold for scoring new runs, a different
    # question that is never used for a reported number.
    from zanjerobot.ml.evaluate import choose_threshold
    groups_arr = (np.asarray(groups, dtype=object) if groups is not None
                  else np.full(len(y), None, dtype=object))
    oof_p_nested = np.full(len(y), np.nan)
    folds_out = []
    for pipe, test_idx, train_idx in fold_pipes:
        in_test = np.zeros(len(y), bool)
        in_test[test_idx] = True
        sel = mask & ~in_test
        if sel.sum() == 0 or np.unique(y[sel]).size < 2:
            raise ValueError(
                "a fold's calibration slice carries fewer than two classes once its "
                "own test rows are excluded — the corpus has too few folds or too few "
                "objects for nested thresholds.")
        calib_k = LogisticRegression()
        calib_k.fit(raw[sel].reshape(-1, 1), y[sel])
        p_sel = np.asarray(calib_k.predict_proba(raw[sel].reshape(-1, 1)))[:, 1]
        thr_k = choose_threshold(y[sel], p_sel, threshold_policy,
                                 recall_at_least=threshold_recall, fixed=threshold_fixed)
        scored_test = test_idx[mask[test_idx]]
        if scored_test.size:
            oof_p_nested[scored_test] = np.asarray(
                calib_k.predict_proba(raw[scored_test].reshape(-1, 1)))[:, 1]
        held = sorted({g for g in groups_arr[test_idx].tolist() if g is not None})
        # A fold names a group only if it held that group out ENTIRELY. A spatial fold
        # whose test rows are all one run but whose training slice holds more of that
        # run (chained or single-run blocks) must not name it: detect-objects scores a
        # run with the fold that names it and reports the map as out-of-sample.
        trained_on = set(groups_arr[train_idx].tolist())
        whole = len(held) == 1 and held[0] not in trained_on
        folds_out.append(FoldFit(
            pipeline=pipe, calibrator=calib_k,
            held_out_group=(held[0] if whole else None),
            test_idx=test_idx, threshold=float(thr_k),
            n_calib_rows=int(sel.sum()), n_train=int(len(train_idx))))

    return FittedDetector(pipeline=base, calibrator=calib,
                           feature_names=list(feature_names or []), kind=kind,
                           oof_p=oof_p, oof_mask=mask,
                           oof_p_nested=oof_p_nested, folds=folds_out)


def save(detector, path, *, sidecar_extra=None):
    """Write ``<path>`` (joblib) and ``<path>.json`` (sidecar). Returns the sidecar path.

    The sidecar records the domain the model is valid on — feature list, filter
    parameters, W and its source, CV mode and scope, metrics, threshold — so scoring
    can reproduce the training-time filter instead of re-deriving it from a config
    that may have moved on.
    """
    import joblib
    import sklearn
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"pipeline": detector.pipeline, "calibrator": detector.calibrator,
                 "folds": [{"pipeline": f.pipeline, "calibrator": f.calibrator,
                            "held_out_group": f.held_out_group,
                            "test_idx": np.asarray(f.test_idx, int),
                            "n_train": int(f.n_train),
                            "threshold": float(f.threshold),
                            "n_calib_rows": int(f.n_calib_rows)}
                           for f in detector.folds]}, path)
    meta = {"kind": detector.kind,
            "features": list(detector.feature_names),
            "sklearn_version": sklearn.__version__,
            "written_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            # Plain-JSON mirror of the fold structure, so a consumer (score_run, the
            # report panel) can reason about folds and their operating points without
            # unpickling. Reserved like the four keys above: sidecar_extra must not
            # overwrite it, or the sidecar would describe folds the joblib lacks.
            "folds": [{"held_out_group": f.held_out_group,
                       "n_train": int(f.n_train),
                       "n_test": int(len(f.test_idx)),
                       "threshold": float(f.threshold),
                       "n_calib_rows": int(f.n_calib_rows)}
                      for f in detector.folds]}
    extra = sidecar_extra or {}
    overlap = set(extra) & set(meta)
    if overlap:
        # These four keys are what load()'s feature-mismatch guard and every
        # consumer of the sidecar trust unconditionally. Letting a caller's
        # sidecar_extra silently overwrite e.g. "features" would defeat that
        # guard — a model could be loaded and scored against a feature list it
        # was never actually trained on, with no error anywhere.
        raise ValueError(
            f"sidecar_extra overlaps reserved sidecar key(s) {sorted(overlap)} — "
            "these are written by save() itself and must not be overridden by a "
            "caller.")
    meta.update(extra)
    sidecar = path.with_suffix(".json")
    sidecar.write_text(json.dumps(meta, indent=2))
    return sidecar


def load(path, *, feature_names=None):
    """``(FittedDetector, sidecar_dict)``. Raises on a feature-list mismatch.

    SECURITY: joblib unpickles, so a .joblib from an untrusted source can execute
    arbitrary code. That is acceptable here and only here — the only files this ever
    opens are ones `train-detector` wrote locally on this machine. A fitted sklearn
    Pipeline has no JSON form, which is why everything a CONSUMER needs to reason
    about the model (feature list, filter parameters, W, CV scope, metrics, threshold)
    lives in the plain-JSON sidecar instead. Never point this at a downloaded model.
    """
    import joblib
    path = Path(path)
    # joblib.load unpickles; safe here because this only ever opens a .joblib that
    # `train-detector` wrote locally on this machine (see SECURITY note above).
    blob = joblib.load(path)
    sidecar = path.with_suffix(".json")
    if not sidecar.exists():
        raise FileNotFoundError(
            f"{sidecar} not found — a model without its sidecar cannot be scored, "
            "because the feature list and filter parameters live there. Re-train.")
    meta = json.loads(sidecar.read_text())
    stored = list(meta.get("features", []))
    if feature_names is not None and list(feature_names) != stored:
        raise ValueError(
            f"feature-list mismatch: this model was trained on {stored} but was handed "
            f"{list(feature_names)}. Re-train, or score with the matching feature set.")
    # .get("folds", []) not ["folds"]: models written before fold persistence have no
    # such key and must still load and score, just without folds.
    det = FittedDetector(pipeline=blob["pipeline"], calibrator=blob["calibrator"],
                          feature_names=stored, kind=meta.get("kind", "?"),
                          oof_p=np.zeros(0), oof_mask=np.zeros(0, bool),
                          oof_p_nested=np.zeros(0),
                          folds=[FoldFit(pipeline=b["pipeline"],
                                         calibrator=b["calibrator"],
                                         held_out_group=b.get("held_out_group"),
                                         test_idx=np.asarray(b.get("test_idx", []), int),
                                         n_train=int(b.get("n_train", 0)),
                                         threshold=float(b.get("threshold",
                                                               float("nan"))),
                                         n_calib_rows=int(b.get("n_calib_rows", 0)))
                                 for b in blob.get("folds", [])])
    return det, meta


def fold_model_for_group(detector, group):
    """The :class:`FoldFit` that held ``group`` out. Raises ``KeyError`` if none did.

    Scoring a run with the fold that held it out is what makes a whole-run detection
    map out-of-sample. Scoring it with ``detector.pipeline`` — fit on ALL rows,
    including that run's — is in-sample and must never be presented as a
    generalization result.
    """
    for f in detector.folds:
        if f.held_out_group == group:
            return f
    have = sorted(str(f.held_out_group) for f in detector.folds)
    raise KeyError(f"no fold held out {group!r}; folds held out {have}")


def explain(detector, feature_names=None):
    """Coefficients (linear models) or impurity importances (forests), |value|-sorted.

    OFF the prediction path by construction — nothing in scoring calls this, so a model
    with no ``coef_`` still scores (decision 5).
    """
    import pandas as pd
    names = list(feature_names or detector.feature_names)
    clf = detector.pipeline.named_steps["clf"]
    if hasattr(clf, "coef_"):
        vals = np.asarray(clf.coef_, float).ravel(); label = "coefficient"
    elif hasattr(clf, "feature_importances_"):
        vals = np.asarray(clf.feature_importances_, float).ravel(); label = "importance"
    else:
        return pd.DataFrame(columns=["feature", "value", "kind"])
    if len(names) != len(vals):
        names = [f"f{i}" for i in range(len(vals))]
    order = np.argsort(-np.abs(vals))
    return pd.DataFrame({"feature": [names[i] for i in order],
                          "value": vals[order],
                          "kind": label}).reset_index(drop=True)
