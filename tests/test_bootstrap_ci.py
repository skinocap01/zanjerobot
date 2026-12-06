"""Cluster bootstrap confidence intervals for the detector's metrics.

A point estimate with no interval invites claims it cannot support. The obvious
interval — resample rows — is wrong here: windows overlap 50% in both axes, so one
drawn object yields ~7 near-identical rows, and resampling rows pretends those are 7
independent observations.

Measured on the corpus, that makes the naive interval **5.2x too narrow**:

| resampling unit | 95% CI on LORO PR-AUC | width |
|---|---|---|
| row (naive) | 0.242 - 0.287 | 0.046 |
| drawn polygon | 0.150 - 0.391 | 0.241 |
| run | 0.129 - 0.697 | 0.568 |

The consequence that matters: the previously recorded PR-AUC of 0.187 lies INSIDE the
polygon interval, so the current model cannot be claimed to beat it. Under the naive
interval it would look like a clear win.

The cluster bootstrap resamples whole clusters and takes every row belonging to each,
so within-cluster correlation is preserved because the cluster moves as a unit.
"""
import numpy as np
import pytest
from sklearn.metrics import average_precision_score

from zanjerobot.ml.evaluate import bootstrap_metric, cluster_ids


def _correlated(n_clusters=60, per=7, seed=0):
    """Each cluster is one object: identical score, identical label, `per` copies."""
    rng = np.random.default_rng(seed)
    y_c = (rng.random(n_clusters) < 0.3).astype(int)
    p_c = np.clip(0.5 * y_c + rng.normal(0, 0.25, n_clusters), 0, 1)
    y = np.repeat(y_c, per)
    p = np.repeat(p_c, per)
    clusters = np.repeat(np.arange(n_clusters), per)
    return y, p, clusters


def test_interval_brackets_the_point_estimate():
    y, p, c = _correlated()

    out = bootstrap_metric(y, p, c, n_boot=300, seed=0)

    assert out["lo"] <= out["point"] <= out["hi"]
    assert out["point"] == pytest.approx(average_precision_score(y, p))


def test_clustered_interval_is_wider_than_the_naive_row_interval():
    """The whole reason the function exists. Resampling rows treats 7 copies of one
    object as 7 observations and reports an interval it has not earned."""
    y, p, c = _correlated()

    clustered = bootstrap_metric(y, p, c, n_boot=400, seed=0)
    rows = bootstrap_metric(y, p, np.arange(len(y)), n_boot=400, seed=0)

    assert (clustered["hi"] - clustered["lo"]) > 1.5 * (rows["hi"] - rows["lo"])


def test_unlabelled_rows_become_singletons_not_one_giant_cluster():
    """label_id == -1 means 'matched no polygon'. Pooling them into a single cluster
    would make the bootstrap resample them all-or-nothing and inflate the interval."""
    ids = cluster_ids(np.array([3, 3, -1, -1, 7, -1]))

    assert ids[0] == ids[1], "same polygon stays one cluster"
    assert len({ids[2], ids[3], ids[5]}) == 3, "each unlabelled row is its own cluster"
    assert len(set(ids)) == 5


def test_is_deterministic_under_a_seed():
    y, p, c = _correlated()

    a = bootstrap_metric(y, p, c, n_boot=200, seed=7)
    b = bootstrap_metric(y, p, c, n_boot=200, seed=7)

    assert (a["lo"], a["hi"]) == (b["lo"], b["hi"])


def test_single_class_resamples_are_skipped_not_crashed():
    """A resample can draw only background clusters; average_precision_score is
    undefined there and must not take down the run."""
    y = np.array([0] * 18 + [1] * 2)
    p = np.linspace(0, 1, 20)
    c = np.arange(20)

    out = bootstrap_metric(y, p, c, n_boot=200, seed=0)

    assert out["n_used"] < 200, "some resamples should have been skipped"
    assert np.isfinite(out["lo"]) and np.isfinite(out["hi"])


def test_degenerate_input_returns_nan_rather_than_raising():
    y = np.zeros(20, int)
    p = np.linspace(0, 1, 20)

    out = bootstrap_metric(y, p, np.arange(20), n_boot=50, seed=0)

    assert np.isnan(out["lo"]) and np.isnan(out["hi"])
    assert out["n_used"] == 0


def test_alpha_controls_the_interval_width():
    y, p, c = _correlated()

    wide = bootstrap_metric(y, p, c, n_boot=400, seed=0, alpha=0.05)
    narrow = bootstrap_metric(y, p, c, n_boot=400, seed=0, alpha=0.50)

    assert (wide["hi"] - wide["lo"]) > (narrow["hi"] - narrow["lo"])
