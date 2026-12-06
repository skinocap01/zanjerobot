"""Cell-level confusion matrix from a completed manual adjudication.

Counts CELLS, not objects: at object level "true negative" has no natural unit, and
specificity can be made arbitrarily good by shrinking whatever is counted. The cell
size is therefore part of the result and is printed on every output. The object-level
hit rate from ``evaluate.object_metrics`` belongs beside it, because a 2x2 over a
~90%-negative population makes accuracy look excellent for free.

Three things are reported that a bare 2x2 would hide:

* **Unassessable cells leave the matrix.** Scoring a wall-return or dropout cell as a
  true negative credits the detector for a cell where nothing could have been seen
  either way.
* **The exclusion is checked for informative censoring.** If unassessable cells sit
  against the object population, "unassessable" must not be read as "empty", so the
  fraction of them adjacent to a confirmed object is reported.
* **The headline is re-scored without boundary calls.** Cells whose verdict turned on
  an object straddling the grid are flagged during adjudication, and the matrix is
  computed with and without them, so the result can be shown not to depend on where
  the grid happened to fall.
"""
import math

import numpy as np
import pandas as pd

from zanjerobot.ml.adjudication import (PREDICTION_COLUMNS, TRUTH_VALUES,  # noqa: F401
                                    has_straddle_note, normalise_note,
                                    normalise_truth)

ADJACENCY_TOL_M = 0.25


def wilson(k, n, z=1.96):
    """Wilson score interval for k successes in n trials. ``(nan, nan)`` if n == 0.

    Adjacent adjudication cells are NOT independent (2 m windows at 1 m stride), so
    this reads slightly tighter than reality. Report it with that caveat rather than
    omitting it.
    """
    n = int(n)
    if n == 0:
        return (float("nan"), float("nan"))
    p = float(k) / n
    d = 1.0 + z * z / n
    centre = (p + z * z / (2 * n)) / d
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, centre - half), min(1.0, centre + half))


def cohens_kappa(a, b):
    """Agreement between two verdict sequences, corrected for chance."""
    a, b = list(a), list(b)
    if len(a) != len(b) or not a:
        raise ValueError("kappa needs two equal-length, non-empty verdict sequences")
    labels = sorted(set(a) | set(b))
    n = len(a)
    po = sum(1 for x, y in zip(a, b) if x == y) / n
    pe = sum((a.count(l) / n) * (b.count(l) / n) for l in labels)
    if abs(1.0 - pe) < 1e-12:
        return float("nan")
    return float((po - pe) / (1.0 - pe))


def _block(truth, predicted, n_unassessable, *, cell_m):
    tp = int(((truth == 1) & (predicted == 1)).sum())
    fp = int(((truth == 0) & (predicted == 1)).sum())
    fn = int(((truth == 1) & (predicted == 0)).sum())
    tn = int(((truth == 0) & (predicted == 0)).sum())
    n = tp + fp + fn + tn
    extent = float(n * cell_m)
    div = lambda x, y: (float(x) / y) if y else float("nan")
    total = n + int(n_unassessable)
    return {"tp": tp, "fp": fp, "tn": tn, "fn": fn, "n_cells": n,
            "n_unassessable": int(n_unassessable),
            "unassessable_rate": div(n_unassessable, total),
            "precision": div(tp, tp + fp), "recall": div(tp, tp + fn),
            "specificity": div(tn, tn + fp), "accuracy": div(tp + tn, n),
            "f1": div(2 * tp, 2 * tp + fp + fn),
            "extent_m": extent,
            "fp_per_100m": (100.0 * fp / extent) if extent > 0 else float("nan"),
            "ci": {"precision": wilson(tp, tp + fp), "recall": wilson(tp, tp + fn),
                   "specificity": wilson(tn, tn + fp), "accuracy": wilson(tp + tn, n)}}


def _rects_touch(a, b, tol=ADJACENCY_TOL_M):
    """Whether two cell rectangles touch or overlap, within ``tol`` metres."""
    return (a["s_lo"] - tol <= b["s_hi"] and b["s_lo"] - tol <= a["s_hi"]
            and min(a["n_lo"], a["n_hi"]) - tol <= max(b["n_lo"], b["n_hi"])
            and min(b["n_lo"], b["n_hi"]) - tol <= max(a["n_lo"], a["n_hi"]))


def _unassessable_adjacent_to_object(rows):
    """How many unassessable cells touch a cell the adjudicator confirmed as object.

    Uses ONLY the adjudicated verdicts — no labels, no model output — so it measures
    what the person actually saw. A high fraction means the excluded band abuts the
    object population, i.e. the exclusion is informative censoring and "unassessable"
    cannot be read as "empty".
    """
    objs = [r for r in rows if r["t"] == "object"]
    unk = [r for r in rows if r["t"] == "unassessable"]
    return sum(1 for u in unk if any(_rects_touch(u, o) for o in objs))


def _prepare(cells_df, predictions_df):
    cells = cells_df.copy()
    norm, bad = [], None
    for _, r in cells.iterrows():
        try:
            v = normalise_truth(r["truth"])
        except ValueError as exc:
            raise ValueError(f"cell {r['cell_id']}: {exc}") from None
        if v is None and bad is None:
            bad = str(r["cell_id"])
        norm.append(v)
    if bad is not None:
        n_blank = sum(1 for v in norm if v is None)
        raise ValueError(
            f"{n_blank} cell(s) have a blank 'truth' — first is {bad}. Complete the "
            "adjudication; a blank verdict is not a background verdict, and scoring it "
            "as one would inflate specificity with cells nobody looked at.")
    cells["t"] = norm
    merged = cells.merge(predictions_df, on="cell_id", how="left", validate="1:1")
    missing = merged[merged["n_det"].isna()]
    if len(missing):
        raise ValueError(
            f"{len(missing)} cell(s) have no prediction row — first is "
            f"{missing.iloc[0]['cell_id']}. The cells and predictions files must come "
            "from the same build-grid run.")
    merged["predicted"] = (merged["n_det"].to_numpy(float) > 0).astype(int)
    return merged


def _score_frame(merged, *, cell_m):
    """``{"pooled": ..., "by_stratum": ...}`` for one (possibly filtered) frame."""
    def block_for(part):
        assessed = part[part["t"] != "unassessable"]
        return _block((assessed["t"] == "object").to_numpy().astype(int),
                      assessed["predicted"].to_numpy(),
                      int((part["t"] == "unassessable").sum()), cell_m=cell_m)
    return {"pooled": block_for(merged),
            "by_stratum": {str(s): block_for(p)
                           for s, p in merged.groupby("stratum")}}


def score_cells(cells_df, predictions_df, *, cell_m):
    """Score a completed adjudication. See the module docstring for what is reported.

    Refuses an incomplete or mismatched adjudication outright rather than guessing.
    """
    merged = _prepare(cells_df, predictions_df)
    out = _score_frame(merged, cell_m=cell_m)
    out["cell_m"] = float(cell_m)

    straddle = merged["notes"].map(has_straddle_note).to_numpy(bool)
    out["n_straddle"] = int(straddle.sum())
    out["n_straddle_on_unassessable"] = int(
        (straddle & (merged["t"] == "unassessable").to_numpy()).sum())
    out["excluding_straddle"] = _score_frame(merged.loc[~straddle], cell_m=cell_m)

    rows = merged.to_dict("records")
    n_unk = int((merged["t"] == "unassessable").sum())
    adj_n = _unassessable_adjacent_to_object(rows)
    out["n_unassessable_adjacent_to_object"] = adj_n
    out["unassessable_adjacent_rate"] = (adj_n / n_unk) if n_unk else float("nan")
    out["n_unassessable"] = n_unk
    return out


def render_matrix_png(result, out_path, *, title):
    """A 2x2 per stratum plus pooled, with the cell size stated on the figure."""
    import matplotlib.pyplot as plt
    blocks = [("pooled", result["pooled"])] + sorted(result["by_stratum"].items())
    fig, axes = plt.subplots(1, len(blocks), figsize=(3.4 * len(blocks), 3.6),
                             squeeze=False)
    for ax, (name, b) in zip(axes[0], blocks):
        grid = np.array([[b["tp"], b["fn"]], [b["fp"], b["tn"]]], float)
        ax.imshow(grid, cmap="Blues")
        for (i, j), v in np.ndenumerate(grid):
            ax.text(j, i, f"{int(v)}", ha="center", va="center", fontsize=15)
        ax.set_xticks([0, 1], ["pred +", "pred −"], fontsize=8)
        ax.set_yticks([0, 1], ["true +", "true −"], fontsize=8)
        ax.set_title(f"{name}  (n={b['n_cells']})\nP {b['precision']:.2f}   "
                     f"R {b['recall']:.2f}   Sp {b['specificity']:.2f}\n"
                     f"{b['n_unassessable']} unassessable excluded", fontsize=8)
    fig.suptitle(f"{title} — cells of {result['cell_m']:g} m", fontsize=11)
    fig.tight_layout()
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return out_path
