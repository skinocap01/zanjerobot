"""Inter-annotator agreement between two label stores, in canal coordinates.

The stores are compared in each run's OWN ``(s, n)`` frame rather than in lat/lon, so
"inside" means inside on the imagery the annotators actually drew on.

Agreement is centroid-in-other-polygon, evaluated in both directions, and the
asymmetry is the point rather than a defect: it answers "did the other person also
mark this thing", not "do the outlines match". Outline tightness is a convention
difference — one annotator drawing a loose polygon around a cluster where the other
drew several tight ones — and that is not a disagreement about whether an object is
present.

``*_only_in_*_background`` is the column that decides which store can safely train:
an object sitting inside the other annotator's BACKGROUND polygon becomes a
known-wrong negative if that other store is used as the corpus.
"""
from pathlib import Path

import numpy as np
import pandas as pd

from zanjerobot.analysis import overlay_figure as ovf

NESTING_COLUMNS = ["group", "n_a", "n_b", "agreed", "a_only", "b_only",
                   "a_only_in_b_background", "b_only_in_a_background"]


def _by_class(store, group, frame):
    polys = ovf.label_polygons(store, group, frame)
    return {c: [p["sn"] for p in polys if p["cls"] == c]
            for c in ("object", "background")}


def _contains(rings, pts):
    """For each point, whether ANY of ``rings`` contains it."""
    from matplotlib.path import Path as MplPath
    pts = list(pts)
    if not rings or not pts:
        return np.zeros(len(pts), bool)
    paths = [MplPath(r) for r in rings]
    return np.array([any(pa.contains_point(pt) for pa in paths) for pt in pts], bool)


def _centroids(rings):
    return [ovf._centroid_sn(r) for r in rings]


def _frame_for(results_dir, group):
    return ovf.frame_from_meta(ovf.load_frame_meta(Path(results_dir) / group))


def nesting_table(store_a, store_b, groups, results_dir):
    """One row per group: object counts, agreement both ways, cross-class conflicts."""
    rows = []
    for g in groups:
        frame = _frame_for(results_dir, g)
        A, B = _by_class(store_a, g, frame), _by_class(store_b, g, frame)
        ca, cb = _centroids(A["object"]), _centroids(B["object"])
        a_in_b = _contains(B["object"], ca)
        b_in_a = _contains(A["object"], cb)
        rows.append({
            "group": g, "n_a": len(ca), "n_b": len(cb),
            "agreed": int(a_in_b.sum()),
            "a_only": int((~a_in_b).sum()) if len(ca) else 0,
            "b_only": int((~b_in_a).sum()) if len(cb) else 0,
            "a_only_in_b_background": int(_contains(
                B["background"], [c for c, m in zip(ca, a_in_b) if not m]).sum()),
            "b_only_in_a_background": int(_contains(
                A["background"], [c for c, m in zip(cb, b_in_a) if not m]).sum()),
        })
    return pd.DataFrame(rows, columns=NESTING_COLUMNS)


def only_in_a(store_a, store_b, group, results_dir):
    """Store A's object polygons that no object polygon in store B contains.

    The audit list: candidate misses by B, or false positives by A. Either way these
    are the polygons worth a human look before a store is chosen for training.
    """
    frame = _frame_for(results_dir, group)
    A, B = _by_class(store_a, group, frame), _by_class(store_b, group, frame)
    ca = _centroids(A["object"])
    inside = _contains(B["object"], ca)
    return [{"group": group, "s": float(s), "n": float(n)}
            for (s, n), m in zip(ca, inside) if not m]
