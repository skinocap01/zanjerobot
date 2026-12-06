"""Score a trained detector against the blinded adjudication grid, OUT-OF-FOLD.

The grid (``zanjerobot adjudicate-grid``) is the only ground truth that owes nothing to
either annotator's polygons. But every model trained on polygons from the same runs the
grid covers, so scoring a run with the deployment fit is spatially in-sample — measured
2026-09-03, RF inflates +0.232 PR-AUC that way. Each window is therefore scored by a
fold that never trained on its ground:

* leave-one-run-out models — the fold whose ``held_out_group`` is the run;
* chain models — the fold whose held-out STRETCH contains the window, located with the
  chain layout the sidecar carries (:func:`zanjerobot.ml.cv.chain_fold_of`). Windows within
  the CV buffer of a cut are left unscored, since the neighbouring fold's training
  ground sits right there.

Anything else (pooled blocks, single-run blocks) has no fold that held the run's
ground out as a unit and is refused rather than silently scored in-sample.

Method otherwise follows the 2026-09-03 grid evaluation: mid-canal cells only (the
near-wall strip has no scored windows by construction), ``object``/``background``
verdicts only (``unassessable`` stays out), and a cell's score is the MAX over the
windows whose projected centroid falls inside it. Nothing is written into a run
directory.
"""
import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


def oof_window_scores(detector, meta, run, windows, *, n, W, scale="p", return_fold=False):
    """Out-of-fold score per window of ``run``; NaN where none can be given.

    ``return_fold=True`` returns ``(scores, fold)`` instead, where ``fold`` is the
    index of the fold that scored each window and -1 for every unscored window
    (filtered, non-finite features, or inside the CV buffer of a chain cut).

    ``n`` is each window's signed distance from the grid's centerline (the frame the
    wall filter is defined in), ``W`` the run's canal half-width. A window is scored
    only if it passes the model's own artifact filters and has finite features.

    ``scale``: ``"p"`` (default, unchanged behaviour) returns each fold's calibrated
    ``predict_proba``. ``"logodds"`` returns the calibrated log-odds instead — what
    :func:`score_grid` ranks cells on. Past a large enough raw score the calibrated
    probability itself rounds to exactly 1.0 in float64, tying every window beyond
    that point; log-odds stays finite and ordered there (see :func:`score_grid` for
    the fuller story, including the SEPARATE raw-score-clip ties that predate this
    and still apply to any estimator with only ``predict_proba``). A fold object
    with no ``predict_logodds`` — a test double, or any other custom fold
    implementation — falls back to the logit of its own clipped ``predict_proba``,
    so every existing caller and fold type still works.
    """
    if scale not in ("p", "logodds"):
        raise ValueError(f"scale must be 'p' or 'logodds', got {scale!r}")
    feats = list(meta["features"])
    filt = meta["filters"]
    X = windows[feats].to_numpy(float)
    ok = (np.isfinite(X).all(axis=1)
          & (windows["ground_range"].to_numpy(float) >= float(filt["min_ground_range_m"]))
          & (np.abs(np.asarray(n, float)) <= float(W) - float(filt["wall_margin_m"])))

    cvm = meta.get("cv") or {}
    from zanjerobot.ml.cv import CHAIN_MODE, chain_fold_of
    if cvm.get("mode") == CHAIN_MODE and cvm.get("chain"):
        fold = chain_fold_of(cvm["chain"], np.full(len(windows), str(run)),
                             windows["s_along"].to_numpy(float),
                             buffer_m=float(cvm.get("buffer_m", 0.0)))
    else:
        held = [k for k, f in enumerate(detector.folds) if f.held_out_group == run]
        if not held:
            raise ValueError(
                f"no out-of-fold scorer for run {run!r}: the model's CV mode is "
                f"{cvm.get('mode')!r} and no fold held that run out. Only "
                "leave-one-run-out and chain models can be scored against the grid "
                "without scoring in-sample.")
        fold = np.full(len(windows), held[0])

    p = np.full(len(windows), np.nan)
    for k, f in enumerate(detector.folds):
        m = ok & (fold == k)
        if not m.any():
            continue
        if scale == "p":
            p[m] = f.predict_proba(X[m])
        elif hasattr(f, "predict_logodds"):
            p[m] = f.predict_logodds(X[m])
        else:
            pr = np.clip(np.asarray(f.predict_proba(X[m]), float), 1e-6, 1.0 - 1e-6)
            p[m] = np.log(pr / (1.0 - pr))
    if return_fold:
        scored_by = np.where(np.isfinite(p), np.asarray(fold, int), -1)
        return p, scored_by
    return p


def cell_scores(cells, s, n, p, fold=None):
    """One row per judged mid-canal cell with at least one scored window:
    ``cell_id, truth, y, p`` where ``p`` is the max window score inside the cell.

    With ``fold`` (one entry per window, -1 = unscored, as
    ``oof_window_scores(..., return_fold=True)`` gives it), each row also carries
    ``fold``: the fold that scored the most of the cell's scored windows, the lower
    fold on a tie. A chain model's CV buffer keeps a cell from mixing folds in
    practice; the majority rule only decides which fold a mixed cell is ranked in."""
    from zanjerobot.ml.adjudication import normalise_truth
    s = np.asarray(s, float); n = np.asarray(n, float); p = np.asarray(p, float)
    if fold is not None:
        fold = np.asarray(fold, int)
    rows = []
    for _, c in cells.iterrows():
        truth = normalise_truth(c["truth"])
        if c["stratum"] != "mid-canal" or truth not in ("object", "background"):
            continue
        lo, hi = sorted((float(c["n_lo"]), float(c["n_hi"])))
        inside = (s >= c["s_lo"]) & (s < c["s_hi"]) & (n >= lo) & (n < hi)
        scored = inside & np.isfinite(p)
        if not scored.any():
            continue                          # no scored window: nothing to judge
        row = {"cell_id": c["cell_id"], "truth": truth,
               "y": int(truth == "object"), "p": float(p[scored].max())}
        if fold is not None:
            u, cnt = np.unique(fold[scored], return_counts=True)
            row["fold"] = int(u[np.argmax(cnt)])          # np.unique sorts: ties -> lower
        rows.append(row)
    cols = ["cell_id", "truth", "y", "p"] + (["fold"] if fold is not None else [])
    return pd.DataFrame(rows, columns=cols)


def _metrics(y, p):
    from sklearn.metrics import average_precision_score, roc_auc_score
    y = np.asarray(y, int)
    two = 0 < y.sum() < len(y)
    return {"n_cells": int(len(y)), "n_object": int(y.sum()),
            "pr_auc": float(average_precision_score(y, p)) if two else None,
            "roc_auc": float(roc_auc_score(y, p)) if two else None}


def rank_within(scores, groups):
    """Each score replaced by its AVERAGE rank within its group divided by the group's
    size: ascending, so a group's top score gets exactly 1.0 and tied scores share
    their mean rank. Row order never matters. float64 out, one value per input."""
    from scipy.stats import rankdata
    scores = np.asarray(scores, float); groups = np.asarray(groups)
    out = np.empty(len(scores), dtype=np.float64)
    for g in np.unique(groups):
        m = groups == g
        out[m] = rankdata(scores[m], method="average") / m.sum()
    return out


_RANK_GROUPS = ("run", "fold")


def _pr_auc_rank_norm(df, by="fold"):
    """PR-AUC after replacing each cell's log-odds with :func:`rank_within` its group,
    then ONE average precision over all cells.

    ``by`` names the grouping column:

    * ``"fold"`` (default, what ``grid_eval.json``'s ``pr_auc_rank_norm`` reports) —
      the chain (or held-out) fold that scored the cell, the column
      :func:`score_grid` writes. Each fold has its own model and calibrator, so its
      log-odds sit at their own level; ranking within fold compares cells only with
      cells the same model scored. This is the paper's "ranked within fold" figure.
    * ``"run"`` — the recording, kept only to reproduce numbers made before
      2026-11-23. A chain run can span two folds, so this still mixes models inside
      a run, and gives a different number from ``"fold"``.

    ``None`` with fewer than 2 classes overall, matching :func:`_metrics`.
    """
    from sklearn.metrics import average_precision_score
    if by not in _RANK_GROUPS:
        raise ValueError(f"by must be one of {_RANK_GROUPS}, got {by!r}")
    y = df["y"].to_numpy(int)
    if not (0 < y.sum() < len(y)):
        return None
    score = rank_within(df["logodds"].to_numpy(float), df[by].to_numpy())
    return float(average_precision_score(y, score))


def score_grid(model_path, run_dirs):
    """``(cells_df, summary)`` for ``model_path`` over the runs' adjudicated grids.

    Cells are ranked by calibrated LOG-ODDS, not probability. The ties this was built
    to remove (measured on tile2: 162 of 291 cells tied at F1's max) never came from a
    probability saturating to 1.0 — the v2 arrays show no cell there ever reached
    p == 1.0. The real cause was ``_raw_scores``'s clip: every window confident enough
    got the SAME clipped raw score (~13.815, or its negative), so every one of them
    got the same calibrated probability too, well short of 1.0. Reading
    ``decision_function`` when the fitted estimator has one removes that clip for LDA
    and LogisticRegression — raw log-odds reach roughly +-1750 on this corpus. That
    unclipping creates a SEPARATE, real reason to still rank by log-odds rather than
    probability: with a raw score that large, the calibrated sigmoid itself can round
    to exactly 1.0 in float64, and log-odds is what stays finite and ordered past that
    point. For an estimator with only ``predict_proba`` (RandomForest, and any fold
    object with no ``decision_function``) the raw clip is UNCHANGED and its ties
    remain — the deployed RF model still ties 1 cell at the global max (see
    ``n_tied_at_max``). ``p`` is still reported alongside, as ``expit(logodds)`` —
    monotone with it, and equal to it wherever unsaturated.

    Runs with no ``adjudication_cells.csv``, or whose grid holds no object/background
    verdict yet, are skipped and listed in ``summary["skipped"]``.
    """
    from scipy.special import expit
    from zanjerobot.analysis import overlay_figure as ovf
    from zanjerobot.ml import model as ml
    det, meta = ml.load(model_path)
    from zanjerobot.ml.embeddings import needs_embeddings, reembedded_since_training, with_model_features
    parts, skipped, n_scored, n_unscored = [], {}, 0, 0
    embedding_warnings = {}
    for run_dir in map(Path, run_dirs):
        run = run_dir.name
        cells_csv = run_dir / "05_objects" / "adjudication_cells.csv"
        if not cells_csv.exists():
            skipped[run] = "no adjudication_cells.csv"
            continue
        cells = pd.read_csv(cells_csv)
        w = pd.read_csv(run_dir / "05_objects" / "windows.csv")
        w = with_model_features(w, meta["features"], lambda _r, _d=run_dir: _d, strict=False)
        if needs_embeddings(meta["features"]):
            msg = reembedded_since_training(meta, run, run_dir)
            if msg:
                embedding_warnings[run] = msg
        frame = ovf.frame_from_meta(ovf.load_frame_meta(run_dir))
        s, n = frame.project(w["centroid_lat"].to_numpy(float),
                             w["centroid_lon"].to_numpy(float))
        W = ((meta.get("half_width_m") or {}).get(run) or {}).get("value")
        if W is None:
            W = float(json.loads((run_dir / "03_sidescan" / "canal_trim.json")
                                 .read_text())["half_width_m"])
        logodds, fold = oof_window_scores(det, meta, run, w, n=n, W=W, scale="logodds",
                                          return_fold=True)
        n_scored += int(np.isfinite(logodds).sum())
        n_unscored += int((~np.isfinite(logodds)).sum())
        cs = cell_scores(cells, s, n, logodds, fold=fold)
        if cs.empty:
            skipped[run] = "no judged mid-canal cell with a scored window"
            continue
        cs = cs.rename(columns={"p": "logodds"})
        cs["p"] = expit(cs["logodds"].to_numpy(float))
        cs.insert(0, "run", run)
        parts.append(cs[["run", "cell_id", "truth", "y", "p", "logodds", "fold"]])
    if not parts:
        raise ValueError(f"no run had an adjudicated cell to score (skipped: {skipped})")
    df = pd.concat(parts, ignore_index=True)
    # n_tied_at_max is GLOBAL: which run(s) those cells fall in matters (a run tied
    # entirely inside itself reads very differently from ties split across runs), so
    # each per_run entry gets its own share of the SAME global-max count, not a count
    # against that run's own local max.
    global_max = df["logodds"].to_numpy(float).max()
    summary = {"model": str(model_path),
               "cv_mode": (meta.get("cv") or {}).get("mode"),
               "cv_scope": (meta.get("cv") or {}).get("scope"),
               **_metrics(df["y"], df["logodds"]),
               "per_run": {r: {**_metrics(g["y"], g["logodds"]),
                               "n_tied_at_max": int((g["logodds"].to_numpy(float)
                                                    == global_max).sum())}
                          for r, g in df.groupby("run")},
               "windows_scored": n_scored, "windows_unscored": n_unscored,
               "skipped": skipped,
               "embedding_warnings": embedding_warnings,
               "pr_auc_rank_norm": _pr_auc_rank_norm(df, by="fold"),
               "rank_norm_by": "fold",
               "n_tied_at_max": int((df["logodds"].to_numpy(float) == global_max).sum()),
               "score": "calibrated log-odds (max over windows)",
               "method": "out-of-fold; mid-canal cells; object/background verdicts; "
                         "cell score = max window calibrated log-odds (p reported "
                         "alongside, as expit(logodds))"}
    return df, summary
