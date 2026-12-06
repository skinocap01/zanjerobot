"""One tree out of the random forest, drawn so a reader can follow it.

The detector is 300 trees and its output is their average, so a single tree is NOT
the model and is much weaker than the forest. This figure exists to show the SHAPE
of a decision — which features get asked about first, how fast the population
splits, how small the leaves get — not to explain the detector's accuracy. The
caption says so on the figure itself.

Two things this handles that a bare ``sklearn.tree.plot_tree`` does not:

* **Units.** The pipeline is ``StandardScaler -> RandomForest``, so every stored
  threshold is a z-score. Drawn raw, a split reads "highlight_ratio <= -0.23" — a
  number that appears nowhere in the data and that nobody can check. Thresholds are
  inverted back to real units here.
* **Truncation honesty.** A depth-limited view hides most of a 189-node tree. A cut
  branch is drawn as an explicit "+N leaves below" marker rather than as a leaf, so
  the tree cannot look simpler than it is.
"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np

logger = logging.getLogger(__name__)

_OBJECT_COLOUR = "#d62728"
_BACKGROUND_COLOUR = "#3f7f4c"
_PATH_COLOUR = "#ff7f0e"


def unscale_threshold(scaler, feature_index, z):
    """A ``StandardScaler`` z-score threshold back in the feature's own units.

    ``with_mean``/``with_std`` can be off, in which case the corresponding term is
    absent from the fitted scaler; treat those as identity rather than assuming the
    attributes exist.
    """
    mean = scaler.mean_[feature_index] if getattr(scaler, "mean_", None) is not None else 0.0
    var = getattr(scaler, "var_", None)
    sd = float(np.sqrt(var[feature_index])) if var is not None else 1.0
    return float(mean + z * sd)


def median_depth_tree(rf):
    """``(index, estimator)`` for the tree whose depth is the forest's median.

    Deliberately not ``estimators_[0]``: the first tree is arbitrary, and the
    shallowest would flatter how simple the model is. The median is the defensible
    "typical" choice, and the index travels into the caption so the figure is
    reproducible.
    """
    depths = np.array([t.tree_.max_depth for t in rf.estimators_])
    target = np.sort(depths)[len(depths) // 2]
    idx = int(np.flatnonzero(depths == target)[0])
    return idx, rf.estimators_[idx]


def _n_leaves_below(t, node):
    if t.children_left[node] == -1:
        return 1
    return _n_leaves_below(t, t.children_left[node]) + _n_leaves_below(t, t.children_right[node])


def collect_nodes(estimator, scaler, feature_names, *, max_depth=3):
    """Nodes of the top ``max_depth`` levels, with thresholds in real units.

    Each node carries ``is_leaf`` (a true leaf of the full tree) and ``truncated``
    (an internal node whose children were cut by ``max_depth``); the two are
    mutually exclusive, and a truncated node reports ``hidden_leaves``.
    """
    t = estimator.tree_
    out = []

    def walk(node, depth, parent, side):
        leaf = t.children_left[node] == -1
        truncated = (not leaf) and depth >= max_depth
        # tree_.value holds class PROPORTIONS for a classifier in current sklearn,
        # not counts — summing it gives 1.0 for every node, which rendered "n = 1"
        # from root to leaf. The sample count lives in n_node_samples.
        counts = t.value[node][0]
        rec = {
            "id": int(node), "depth": depth, "parent": parent, "side": side,
            "is_leaf": bool(leaf), "truncated": bool(truncated),
            "n": float(t.n_node_samples[node]),
            "object_frac": float(counts[1] / counts.sum()) if counts.sum() else 0.0,
            "feature": None, "threshold": None,
            "hidden_leaves": _n_leaves_below(t, node) if truncated else 0,
        }
        if not leaf:
            j = int(t.feature[node])
            rec["feature"] = feature_names[j]
            rec["threshold"] = unscale_threshold(scaler, j, float(t.threshold[node]))
        out.append(rec)
        if not leaf and not truncated:
            walk(int(t.children_left[node]), depth + 1, int(node), "left")
            walk(int(t.children_right[node]), depth + 1, int(node), "right")

    walk(0, 0, None, None)
    return out


def decision_path_nodes(estimator, x_scaled):
    """Node ids from root to leaf for one already-SCALED sample.

    The sample must be in the same space the tree was fitted in. Passing raw
    features here would silently walk a different path — every threshold is a
    z-score — so the caller transforms first and this function never guesses.
    """
    x = np.asarray(x_scaled, float).reshape(1, -1)
    ind = estimator.decision_path(x)
    return [int(i) for i in ind.indices[ind.indptr[0]:ind.indptr[1]]]


def _layout(nodes, max_depth):
    """(x, y) per node id: leaves of the drawn subtree spread evenly, parents centred."""
    by_id = {n["id"]: n for n in nodes}
    kids = {n["id"]: [] for n in nodes}
    for n in nodes:
        if n["parent"] is not None:
            kids[n["parent"]].append(n["id"])
    for v in kids.values():
        v.sort(key=lambda i: 0 if by_id[i]["side"] == "left" else 1)
    pos, slot = {}, [0.0]

    def place(nid):
        ch = kids[nid]
        if not ch:
            pos[nid] = slot[0]
            slot[0] += 1.0
            return pos[nid]
        xs = [place(c) for c in ch]
        pos[nid] = float(np.mean(xs))
        return pos[nid]

    place(0)
    return {nid: (x, -by_id[nid]["depth"]) for nid, x in pos.items()}


def tree_figure(pipeline, feature_names, out_path, *, max_depth=3, sample=None,
                tree_index=None, dpi=200, title=None, subject=None):
    """Draw one tree's top levels. Returns a summary dict."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import FancyBboxPatch

    scaler = pipeline.named_steps["scale"]
    rf = pipeline.named_steps["clf"]
    if tree_index is None:
        tree_index, est = median_depth_tree(rf)
    else:
        est = rf.estimators_[int(tree_index)]
    nodes = collect_nodes(est, scaler, feature_names, max_depth=max_depth)
    by_id = {n["id"]: n for n in nodes}
    pos = _layout(nodes, max_depth)

    path = []
    if sample is not None:
        path = decision_path_nodes(est, scaler.transform(np.asarray(sample).reshape(1, -1)))
    on_path = set(path) & set(by_id)

    xs = [p[0] for p in pos.values()]
    fig_w = max(9.0, 1.55 * (max(xs) - min(xs) + 1))
    fig, ax = plt.subplots(figsize=(fig_w, 2.35 * (max_depth + 1) + 1.1))
    ax.axis("off")

    for n in nodes:                                  # edges first, so boxes sit on top
        if n["parent"] is None:
            continue
        x0, y0 = pos[n["parent"]]; x1, y1 = pos[n["id"]]
        both = n["id"] in on_path and n["parent"] in on_path
        ax.plot([x0, x1], [y0 - 0.28, y1 + 0.28],
                color=_PATH_COLOUR if both else "#b0b0b0",
                lw=2.6 if both else 1.1, zorder=1,
                solid_capstyle="round")
        ax.text((x0 + x1) / 2, (y0 + y1) / 2 - 0.02, "yes" if n["side"] == "left" else "no",
                ha="center", va="center", fontsize=7.5, color="#555",
                bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.9),
                zorder=2)

    for n in nodes:
        x, y = pos[n["id"]]
        hot = n["id"] in on_path
        if n["is_leaf"]:
            head = "leaf"
        elif n["truncated"]:
            head = f"+{n['hidden_leaves']} leaves below"
        else:
            head = f"{n['feature']}\n$\\leq$ {n['threshold']:.3g}"
        body = f"n = {n['n']:.0f}\nobject {100 * n['object_frac']:.0f}%"
        frac = n["object_frac"]
        ax.add_patch(FancyBboxPatch(
            (x - 0.46, y - 0.30), 0.92, 0.60, boxstyle="round,pad=0.02,rounding_size=0.06",
            linewidth=2.4 if hot else 1.0,
            edgecolor=_PATH_COLOUR if hot else "#666",
            facecolor=(_OBJECT_COLOUR if frac >= 0.5 else _BACKGROUND_COLOUR),
            alpha=0.16 + 0.5 * abs(frac - 0.5), zorder=3))
        ax.text(x, y + 0.10, head, ha="center", va="center", fontsize=8.2,
                family="monospace" if not n["is_leaf"] and not n["truncated"] else None,
                zorder=4)
        ax.text(x, y - 0.16, body, ha="center", va="center", fontsize=7.4,
                color="#333", zorder=4)

    ax.set_xlim(min(xs) - 0.7, max(xs) + 0.7)
    ax.set_ylim(-max_depth - 0.75, 0.95)
    head = title or (f"One decision tree of {len(rf.estimators_)} "
                     f"(tree #{tree_index}, median depth {est.tree_.max_depth})")
    ax.set_title(head, fontsize=11, pad=14)
    note = (f"Top {max_depth} levels of {est.tree_.node_count} nodes. Thresholds are in each "
            f"feature's own units. Shading = object fraction at that node.\n"
            f"The detector averages all {len(rf.estimators_)} trees — one tree alone is "
            f"much weaker and is not how the model decides.")
    if on_path:
        note += (f"\nOrange: the path taken by {subject or 'one real window'}.")
    fig.text(0.5, 0.015, note, ha="center", va="bottom", fontsize=8, color="#444")

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=dpi, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return {"out": out_path, "tree_index": int(tree_index),
            "tree_depth": int(est.tree_.max_depth), "n_nodes": int(est.tree_.node_count),
            "n_trees": len(rf.estimators_), "max_depth_drawn": max_depth,
            "n_drawn": len(nodes), "path": path}
