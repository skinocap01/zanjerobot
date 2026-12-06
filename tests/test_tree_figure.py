"""The single-tree explainer figure.

The load-bearing correctness question is the threshold units. The detector is a
``StandardScaler -> RandomForest`` pipeline, so every split the tree stores is a
Z-SCORE. Printing those raw would put "highlight_ratio <= -0.23" on a thesis figure
— a number that exists nowhere in the data and cannot be checked against anything.
These tests pin the inversion back to real units.
"""
import numpy as np
import pytest


def _pipe(n=400, seed=0):
    """A StandardScaler -> RandomForest on data with deliberately non-unit scales,
    so an un-inverted threshold is numerically obvious rather than coincidentally
    close to the right answer."""
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler
    rng = np.random.default_rng(seed)
    X = np.column_stack([rng.normal(100.0, 20.0, n),      # big mean, big spread
                         rng.normal(0.5, 0.05, n),        # small mean, tiny spread
                         rng.normal(-3.0, 2.0, n)])
    y = (X[:, 0] + 40 * X[:, 1] > 120).astype(int)
    p = Pipeline([("scale", StandardScaler()),
                  ("clf", RandomForestClassifier(n_estimators=8, random_state=seed,
                                                 min_samples_leaf=5))])
    p.fit(X, y)
    return p, X, y


FEATURES = ["wide", "narrow", "negative"]


def test_unscale_inverts_the_standard_scaler():
    from zanjerobot.analysis.tree_figure import unscale_threshold
    p, X, _ = _pipe()
    sc = p.named_steps["scale"]
    for j in range(3):
        # a z of +1 must land exactly one standard deviation above the mean
        got = unscale_threshold(sc, j, 1.0)
        assert got == pytest.approx(sc.mean_[j] + np.sqrt(sc.var_[j]))
        # and z of 0 lands on the mean
        assert unscale_threshold(sc, j, 0.0) == pytest.approx(sc.mean_[j])


def test_unscaled_thresholds_land_inside_the_real_feature_range():
    """A threshold that survives inversion must sit within the observed data for
    that feature. A forgotten inversion puts it near zero for every column."""
    from zanjerobot.analysis.tree_figure import collect_nodes, median_depth_tree, unscale_threshold
    p, X, _ = _pipe()
    idx, est = median_depth_tree(p.named_steps["clf"])
    nodes = collect_nodes(est, p.named_steps["scale"], FEATURES, max_depth=3)
    splits = [n for n in nodes if not n["is_leaf"] and not n["truncated"]]
    assert splits, "expected at least one split in the top 3 levels"
    for n in splits:
        j = FEATURES.index(n["feature"])
        assert X[:, j].min() <= n["threshold"] <= X[:, j].max()


def test_median_depth_tree_is_representative_not_the_first():
    from zanjerobot.analysis.tree_figure import median_depth_tree
    p, _, _ = _pipe()
    rf = p.named_steps["clf"]
    idx, est = median_depth_tree(rf)
    depths = sorted(t.tree_.max_depth for t in rf.estimators_)
    assert est.tree_.max_depth == depths[len(depths) // 2]
    assert rf.estimators_[idx] is est


def test_collect_nodes_truncates_and_flags_what_it_hid():
    """Truncated branches must be marked, with the size of what was cut. An
    unmarked truncation reads as a leaf and makes the tree look far simpler."""
    from zanjerobot.analysis.tree_figure import collect_nodes, median_depth_tree
    p, _, _ = _pipe()
    idx, est = median_depth_tree(p.named_steps["clf"])
    nodes = collect_nodes(est, p.named_steps["scale"], FEATURES, max_depth=2)
    assert max(n["depth"] for n in nodes) == 2
    truncated = [n for n in nodes if n["truncated"]]
    assert truncated, "a depth-2 view of this tree must hide something"
    for n in truncated:
        assert n["hidden_leaves"] >= 1
        assert not n["is_leaf"]


def test_decision_path_follows_the_real_sample():
    from zanjerobot.analysis.tree_figure import decision_path_nodes, median_depth_tree
    p, X, _ = _pipe()
    sc, rf = p.named_steps["scale"], p.named_steps["clf"]
    idx, est = median_depth_tree(rf)
    path = decision_path_nodes(est, sc.transform(X[:1]))
    assert path[0] == 0                                  # always starts at the root
    assert len(path) == len(set(path))                   # no repeats
    t = est.tree_
    assert t.children_left[path[-1]] == -1               # ends at a leaf


def test_object_fraction_matches_the_node_value():
    from zanjerobot.analysis.tree_figure import collect_nodes, median_depth_tree
    p, _, _ = _pipe()
    idx, est = median_depth_tree(p.named_steps["clf"])
    nodes = collect_nodes(est, p.named_steps["scale"], FEATURES, max_depth=3)
    t = est.tree_
    for n in nodes:
        v = t.value[n["id"]][0]
        assert n["object_frac"] == pytest.approx(v[1] / v.sum())


def test_figure_writes_a_png(tmp_path):
    from zanjerobot.analysis.tree_figure import tree_figure
    p, X, _ = _pipe()
    out = tmp_path / "tree.png"
    info = tree_figure(p, FEATURES, out, max_depth=3, sample=X[:1], dpi=90)
    assert out.exists() and out.stat().st_size > 0
    assert info["max_depth_drawn"] == 3
    assert info["n_trees"] == 8
    assert len(info["path"]) >= 1


def test_node_sample_counts_are_counts_not_proportions():
    """sklearn stores tree_.value as class PROPORTIONS for a classifier, so summing
    it yields 1.0 at every node. Taking n from there printed "n = 1" from root to
    leaf — a plausible-looking figure that silently hid the whole population."""
    from zanjerobot.analysis.tree_figure import collect_nodes, median_depth_tree
    p, X, _ = _pipe()
    idx, est = median_depth_tree(p.named_steps["clf"])
    nodes = collect_nodes(est, p.named_steps["scale"], FEATURES, max_depth=3)
    root = next(n for n in nodes if n["depth"] == 0)
    assert root["n"] > 1
    assert root["n"] == est.tree_.n_node_samples[0]
    # and a child must never hold more samples than its parent
    by_id = {n["id"]: n for n in nodes}
    for n in nodes:
        if n["parent"] is not None:
            assert n["n"] <= by_id[n["parent"]]["n"]
