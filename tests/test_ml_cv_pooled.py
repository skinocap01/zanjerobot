"""Pooled spatial k-fold: "80/20, rotate which 20" done on GROUND, not at random.

The ask was a random 80/20 k-fold over the master table. A random split is not
available here and never will be: windows overlap in both axes, so one labeled object
lights up several correlated rows, and a random fold puts the same object on both
sides. `cv.py` has no random-split code path by design.

What a rotating 80/20 CAN be, honestly: cut each run into contiguous along-track
blocks and let fold k hold out block k of every run. That is still "20% held out,
rotate the 20" — the 20% is just contiguous ground instead of scattered rows.

Its scope is weaker than leave-one-group-out and must say so: the same runs appear on
both sides, so it claims "a new stretch of water we have already surveyed", not "a new
reach". Both numbers get reported.
"""
import numpy as np
import pandas as pd
import pytest

from zanjerobot.ml.cv import (BLOCK_MODE, GROUP_MODE, POOLED_BLOCK_MODE,
                          DegenerateSplitError, make_splitter)

_LAT0, _LON0 = 33.60, -112.18
_M_PER_DEG = 111_320.0


def _run(group, n=100, s0=0.0, lat=_LAT0, lon0=_LON0):
    """One run laid out west-to-east so s_along and geography agree."""
    s = s0 + np.arange(n, dtype=float)
    return pd.DataFrame({
        "group": [group] * n,
        "s_along": s,
        "centroid_lat": np.full(n, lat),
        "centroid_lon": lon0 + (s - s0) / (_M_PER_DEG * np.cos(np.radians(lat))),
        "label_id": -np.ones(n, int),
    })


def _two_distant_runs(n=100):
    """Two reaches far apart, so no cross-run geographic adjacency confuses the test."""
    return pd.concat([_run("a", n), _run("b", n, lat=33.49, lon0=-111.99)],
                     ignore_index=True)


def test_pooled_mode_folds_on_ground_not_on_runs():
    """With 2 runs, the default picks leave-one-group-out (2 folds). Pooled mode must
    instead give n_blocks folds, each spanning BOTH runs."""
    df = _two_distant_runs()

    sp = make_splitter(df, buffer_m=0.0, n_blocks=5, mode="block")

    assert sp.mode == POOLED_BLOCK_MODE
    assert len(sp.folds) == 5, "5 folds = 80/20 rotated five times"
    for train_idx, test_idx in sp.folds:
        held = set(df["group"].to_numpy()[test_idx])
        assert held == {"a", "b"}, "each fold holds out ground from every run"


def test_pooled_fold_holds_out_a_contiguous_stretch_of_each_run():
    """Contiguity is the whole point — a scattered 20% would leak through the
    overlapping windows the random split was rejected for."""
    df = _two_distant_runs()

    sp = make_splitter(df, buffer_m=0.0, n_blocks=5, mode="block")

    s = df["s_along"].to_numpy()
    g = df["group"].to_numpy()
    for _train_idx, test_idx in sp.folds:
        for run in ("a", "b"):
            held = np.sort(s[test_idx][g[test_idx] == run])
            assert np.all(np.diff(held) == 1.0), f"{run}'s held-out block has a hole"


def test_pooled_folds_partition_the_ground():
    """Every row is held out exactly once across the folds, so the rotation covers the
    whole corpus rather than sampling it."""
    df = _two_distant_runs()

    sp = make_splitter(df, buffer_m=0.0, n_blocks=5, mode="block")

    held = np.concatenate([t for _, t in sp.folds])
    assert len(held) == len(np.unique(held)) == len(df)


def test_pooled_buffer_is_geographic_so_it_catches_abutting_runs():
    """The three dirty tiles abut — their seams measure 1 m and 28 m. Block 5 of one
    tile is physically next to block 1 of the next, so an s_along buffer (which is
    per-run) would miss it. The buffer has to work on the ground."""
    a = _run("a", 100, s0=0.0)
    # 'b' starts where 'a' ends, geographically continuous, but its OWN s restarts at 0
    b = _run("b", 100, s0=0.0,
             lon0=_LON0 + 100.0 / (_M_PER_DEG * np.cos(np.radians(_LAT0))))
    df = pd.concat([a, b], ignore_index=True)

    sp = make_splitter(df, buffer_m=5.0, n_blocks=5, mode="block")

    lat = df["centroid_lat"].to_numpy()
    lon = df["centroid_lon"].to_numpy()
    for train_idx, test_idx in sp.folds:
        # nearest training row to any held-out row must clear the buffer
        dlon = (lon[train_idx][:, None] - lon[test_idx][None, :])
        dlat = (lat[train_idx][:, None] - lat[test_idx][None, :])
        d = np.hypot(dlat * _M_PER_DEG,
                     dlon * _M_PER_DEG * np.cos(np.radians(_LAT0)))
        assert d.min() > 4.9, "a training row sits inside the seam buffer"


def test_pooled_scope_says_it_is_weaker_than_across_run():
    """The scope string travels into every metric, sidecar and report panel, so it has
    to name what the number actually claims."""
    sp = make_splitter(_two_distant_runs(), buffer_m=0.0, n_blocks=5, mode="block")

    assert sp.scope == "pooled-spatial"
    assert sp.scope != "across-run"


def test_group_mode_still_available_and_unchanged():
    sp = make_splitter(_two_distant_runs(), buffer_m=0.0, mode="group")

    assert (sp.mode, sp.scope) == (GROUP_MODE, "across-run")
    assert len(sp.folds) == 2


def test_group_mode_refuses_a_single_run_rather_than_silently_blocking():
    """Asking for across-run generalization with one run is a question the data cannot
    answer; quietly returning a spatial split would answer a different one."""
    with pytest.raises(DegenerateSplitError, match="group"):
        make_splitter(_run("only"), buffer_m=0.0, mode="group")


def test_auto_mode_preserves_the_existing_behaviour():
    """Existing callers pass no mode and must keep getting leave-one-group-out."""
    two = make_splitter(_two_distant_runs(), buffer_m=0.0, n_blocks=5)
    one = make_splitter(_run("solo", 400), buffer_m=0.0, n_blocks=4)

    assert two.mode == GROUP_MODE and len(two.folds) == 2
    assert one.mode == BLOCK_MODE and len(one.folds) == 4


def test_unknown_mode_is_refused():
    with pytest.raises(ValueError, match="mode"):
        make_splitter(_two_distant_runs(), mode="random")
