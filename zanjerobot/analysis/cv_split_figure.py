"""A methods figure: how pooled spatial BLOCK folds and CHAIN folds cut the same runs.

Both panels lay the runs end to end in canal order (the chain axis) so the two splits
are drawn on one ruler:

* block — each run cut into ``n`` pieces on its own; fold *k* tests piece *k* of every
  run (several short stretches) and trains on the rest of every run;
* chain — the whole chain cut into ``n`` equal lengths; fold *k* tests one long
  stretch, which can sit inside one run or cross a run boundary.

Drawn from the chain layout the model's sidecar carries (``cv.chain``), never from a
re-derived feature table, so the chain panel is the split the model was trained under.
The block panel is what ``--cv-mode block`` would cut from the same labelled extents.
The real gap between reaches (17.8 km on the newsite corpus) is not drawn: the chain
counts surveyed metres only.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

# Categorical slots 1-5 of the dataviz reference palette, light mode — validated
# 2026-09-23 (CVD worst adjacent dE 9.1). Three sit below 3:1 contrast on the surface,
# so every fold segment wide enough to hold one carries a text label (F1..F5).
FOLD_COLOURS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4"]
_SURF, _INK, _INK2, _MUTE, _TRAIN = "#fcfcfb", "#1a1a19", "#5f5e58", "#8a897f", "#d9d8d2"


def fold_regions(layout, n_blocks, mode):
    """``[{"fold", "run", "lo", "hi"}]`` in chain metres, ordered along the chain.

    ``mode`` is ``"chain"`` (the chain cut into ``n_blocks`` equal lengths, split at run
    boundaries) or ``"block"`` (each run's own length cut into ``n_blocks``).
    """
    n = int(n_blocks)
    runs = [(g, layout["runs"][g]) for g in layout["order"]]
    out = []
    if mode == "chain":
        edges = np.linspace(0.0, float(layout["total_m"]), n + 1)
        for g, r in runs:
            a0, a1 = float(r["offset"]), float(r["offset"] + r["length"])
            for k in range(n):
                lo, hi = max(a0, edges[k]), min(a1, edges[k + 1])
                if hi > lo:
                    out.append({"fold": k, "run": g, "lo": float(lo), "hi": float(hi)})
    elif mode == "block":
        for g, r in runs:
            e = float(r["offset"]) + np.linspace(0.0, float(r["length"]), n + 1)
            out.extend({"fold": k, "run": g, "lo": float(e[k]), "hi": float(e[k + 1])}
                       for k in range(n))
    else:
        raise ValueError(f"mode must be 'chain' or 'block', got {mode!r}")
    return out


def cv_split_figure(sidecar, out_path, *, dpi=160, short_names=None):
    """Draw block vs chain from a chain model's ``sidecar`` dict to ``out_path``."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle

    cvm = (sidecar or {}).get("cv") or {}
    chain = cvm.get("chain")
    if not chain:
        raise ValueError(
            f"the sidecar carries no chain layout (cv mode {cvm.get('mode')!r}) — train "
            "with --cv-mode chain to get one")
    layout, n = chain["chain_layout"], int(chain["n_blocks"])
    order, total = list(layout["order"]), float(layout["total_m"])
    name = (lambda g: (short_names or {}).get(g, g))
    per_fold = {f["fold"]: f for f in sidecar.get("fold_metrics") or []}

    panels = {
        "block": ("Spatial block  (--cv-mode block)",
                  f"Each run is cut into {n} pieces on its own. Fold k tests piece k of "
                  "EVERY run and trains on the rest of every run."),
        "chain": ("Chain  (--cv-mode chain)",
                  f"The runs are laid end to end and the line is cut into {n} equal "
                  "lengths. Fold k tests ONE long stretch and trains on everything else."),
    }
    fig, axes = plt.subplots(2, 1, figsize=(13, 6.4), facecolor=_SURF)
    for ax, mode in zip(axes, ("block", "chain")):
        ax.set_facecolor(_SURF)
        regions = fold_regions(layout, n, mode)
        for r in regions:
            ax.add_patch(Rectangle((r["lo"], 1.15), r["hi"] - r["lo"], 0.7,
                                   facecolor=FOLD_COLOURS[r["fold"] % len(FOLD_COLOURS)],
                                   edgecolor=_SURF, linewidth=2))
            if r["hi"] - r["lo"] > total / 70:
                ax.text((r["lo"] + r["hi"]) / 2, 1.5, f"F{r['fold'] + 1}", ha="center",
                        va="center", fontsize=9, color=_INK, fontweight="bold")
        ax.add_patch(Rectangle((0, 0), total, 0.7, facecolor=_TRAIN, edgecolor=_SURF,
                               linewidth=2))
        for r in regions:
            if r["fold"] == 0:
                ax.add_patch(Rectangle((r["lo"], 0), r["hi"] - r["lo"], 0.7,
                                       facecolor=FOLD_COLOURS[0], edgecolor=_SURF,
                                       linewidth=2))
        ax.text(-total / 150, 1.5, f"all {n} folds", ha="right", va="center",
                fontsize=9, color=_INK2)
        ax.text(-total / 150, 0.35, "fold 1:\ntest vs train", ha="right", va="center",
                fontsize=9, color=_INK2, linespacing=1.1)
        for i, g in enumerate(order):
            r = layout["runs"][g]
            a, b = float(r["offset"]), float(r["offset"] + r["length"])
            ax.text((a + b) / 2, 2.12, name(g), ha="center", va="bottom", fontsize=10,
                    color=_INK)
            if i:
                ax.plot([a, a], [-0.1, 2.05], color=_INK, linewidth=1)
        if mode == "chain" and per_fold:
            ax.text(total, -0.62, "per fold (objects, PR-AUC): " + ", ".join(
                f"F{k + 1} {f['n_object']}"
                + (f" / {f['pr_auc']:.2f}" if f.get("pr_auc") is not None else "")
                for k, f in sorted(per_fold.items())),
                ha="right", va="top", fontsize=8.5, color=_INK2)
        ax.set_title(panels[mode][0], loc="left", fontsize=12.5, color=_INK, pad=24,
                     fontweight="bold")
        ax.text(0, 2.95, panels[mode][1], fontsize=9.5, color=_INK2, va="bottom")
        ax.set_xlim(-total / 700, total * 1.0015)
        ax.set_ylim(-0.95, 3.4)
        ax.set_yticks([])
        for side in ("left", "right", "top"):
            ax.spines[side].set_visible(False)
        ax.spines["bottom"].set_color(_MUTE)
        ax.tick_params(axis="x", colors=_MUTE, labelsize=8)
        ax.set_xlabel("metres of surveyed canal, runs end to end in canal order "
                      "(gaps between reaches not drawn)", fontsize=8.5, color=_INK2)
    fig.tight_layout(rect=(0.06, 0.0, 1, 1), h_pad=2.5)
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=dpi, facecolor=_SURF)
    plt.close(fig)
    return {"runs": order, "n_blocks": n, "total_m": total, "path": str(out_path)}
