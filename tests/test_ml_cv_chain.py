"""Chained spatial k-fold: every run laid end to end in canal order, then cut into k
equal lengths, each length held out once.

The ask: concatenate the runs BY LOCATION into one long stretch of canal and split
that into k evenly sized pseudo-runs. The difference from the pooled mode is where the
cuts fall — pooled cuts each run into k pieces (so every fold holds out a bit of every
run); chained cuts the whole chain into k pieces (so each fold holds out one continuous
stretch, which may cross a run boundary or sit inside one run).

`group` still means run. The chain position is computed here and never written back to
`group`, because train-detector resolves each group's canal half-width from
`<results>/<group>/canal_trim.json` — a pseudo-run name would silently fall back to the
config W.

Fixture geometry: three 100-row runs on one west-to-east line, 1 m per row, abutting.
Chained in geographic order they span 0-99, 99-198, 198-297 m (297 m total), so two
equal blocks cut at 148.5 m — through the middle of the middle run.
"""
import json

import numpy as np
import pandas as pd
import pytest

from zanjerobot.ml.cv import (CHAIN_MODE, DegenerateSplitError, apply_chain_layout,
                          chain_fold_of, chain_positions, make_splitter)
from zanjerobot.ml.report_panel import SCOPE_QUALIFIER

_LAT0, _LON0 = 33.60, -112.18
_M_PER_DEG = 111_320.0
_M_PER_DEG_LON = _M_PER_DEG * np.cos(np.radians(_LAT0))

# Names chosen so alphabetical order (w1, w2, w3) is NOT geographic order
# (w3 west, w1 middle, w2 east) — sorting by name would give a different chain.
WEST, MID, EAST = "w3", "w1", "w2"


def _run(group, east_m0, n=100, s_decreasing_eastward=False):
    """``n`` rows 1 m apart, starting ``east_m0`` metres east of the origin."""
    i = np.arange(n, dtype=float)
    s = (n - 1 - i) if s_decreasing_eastward else i
    return pd.DataFrame({
        "group": [group] * n,
        "s_along": s,
        "centroid_lat": np.full(n, _LAT0),
        "centroid_lon": _LON0 + (east_m0 + i) / _M_PER_DEG_LON,
        "label_id": -np.ones(n, int),
    })


def _three_runs(mid_reversed=False):
    # Table order deliberately east, west, mid: row order must not decide the chain.
    return pd.concat([_run(EAST, 200.0), _run(WEST, 0.0),
                      _run(MID, 100.0, s_decreasing_eastward=mid_reversed)],
                     ignore_index=True)


def _held_s(df, test_idx):
    """{group: sorted s_along values held out} for one fold."""
    t = df.iloc[test_idx]
    return {g: sorted(p["s_along"].astype(int).tolist()) for g, p in t.groupby("group")}


def test_chain_holds_out_equal_lengths_that_cross_run_boundaries():
    df = _three_runs()

    sp = make_splitter(df, buffer_m=0.0, n_blocks=2, mode="chain")

    assert sp.mode == CHAIN_MODE
    assert len(sp.folds) == 2
    assert _held_s(df, sp.folds[0][1]) == {WEST: list(range(100)),
                                           MID: list(range(50))}
    assert _held_s(df, sp.folds[1][1]) == {MID: list(range(50, 100)),
                                           EAST: list(range(100))}


def test_chain_follows_geography_when_a_runs_s_axis_points_the_other_way():
    """A centreline traced in the opposite direction must not make the chain jump
    back: the middle run's WESTERN half is its high-s half here, and that is the half
    that belongs with the western run."""
    df = _three_runs(mid_reversed=True)

    sp = make_splitter(df, buffer_m=0.0, n_blocks=2, mode="chain")

    assert _held_s(df, sp.folds[0][1]) == {WEST: list(range(100)),
                                           MID: list(range(50, 100))}


def test_explicit_chain_order_overrides_geography():
    df = _three_runs()

    sp = make_splitter(df, buffer_m=0.0, n_blocks=2, mode="chain",
                       chain_order=[MID, WEST, EAST])

    # chain = MID 0-99, WEST 99-198, EAST 198-297; cut at 148.5
    assert _held_s(df, sp.folds[0][1]) == {MID: list(range(100)),
                                           WEST: list(range(50))}


@pytest.mark.parametrize("order", [[WEST, MID], [WEST, MID, EAST, "nope"],
                                   [WEST, MID, MID, EAST]])
def test_chain_order_must_name_every_run_exactly_once(order):
    with pytest.raises(ValueError, match="chain_order"):
        make_splitter(_three_runs(), buffer_m=0.0, n_blocks=2, mode="chain",
                      chain_order=order)


def test_chain_folds_partition_the_rows():
    df = _three_runs()

    sp = make_splitter(df, buffer_m=0.0, n_blocks=5, mode="chain")

    held = np.concatenate([t for _, t in sp.folds])
    assert len(sp.folds) == 5
    assert len(held) == len(np.unique(held)) == len(df)


def test_chain_buffer_is_geographic():
    df = _three_runs()

    sp = make_splitter(df, buffer_m=5.0, n_blocks=3, mode="chain")

    lon = df["centroid_lon"].to_numpy()
    for train_idx, test_idx in sp.folds:
        d = np.abs(lon[train_idx][:, None] - lon[test_idx][None, :]) * _M_PER_DEG_LON
        assert d.min() > 4.9, "a training row sits inside the seam buffer"


def test_chain_rows_without_s_along_join_no_fold():
    df = _three_runs()
    df.loc[[0, 1, 2], "s_along"] = np.nan

    sp = make_splitter(df, buffer_m=0.0, n_blocks=2, mode="chain")

    for train_idx, test_idx in sp.folds:
        assert not {0, 1, 2} & set(train_idx.tolist())
        assert not {0, 1, 2} & set(test_idx.tolist())


def test_chain_refuses_fewer_than_two_folds():
    with pytest.raises(DegenerateSplitError):
        make_splitter(_three_runs(), buffer_m=0.0, n_blocks=1, mode="chain")


def test_chain_scope_is_spatial_and_has_a_qualifier():
    """The scope travels into every metric, sidecar and report panel. Both runs sit on
    the training side of every fold, so it must not claim across-run."""
    sp = make_splitter(_three_runs(), buffer_m=0.0, n_blocks=2, mode="chain")

    assert sp.scope == "chained-spatial"
    assert SCOPE_QUALIFIER.get(sp.scope)


# --- the chain layout travels with the model -------------------------------------------
#
# A trained chain model has to be able to say, for ANY window of a corpus run (not just
# the labelled rows it trained on), which fold held that stretch out — otherwise there is
# no out-of-fold scorer for its detection maps or for the adjudication grid. So the split
# carries a JSON-able layout, and chain_fold_of maps (run, s_along) to a fold with it.


def test_chain_layout_reproduces_the_training_rows_chain_positions():
    df = _three_runs(mid_reversed=True)
    sp = make_splitter(df, buffer_m=0.0, n_blocks=2, mode="chain")

    S, _ = chain_positions(df)
    got = apply_chain_layout(sp.meta["chain_layout"], df["group"].to_numpy(),
                             df["s_along"].to_numpy(float))

    assert np.allclose(got, S)


def test_chain_meta_survives_a_json_round_trip():
    sp = make_splitter(_three_runs(), buffer_m=0.0, n_blocks=2, mode="chain")

    back = json.loads(json.dumps(sp.meta))

    assert back == sp.meta


def test_chain_fold_of_places_unlabelled_windows_by_their_own_s():
    """Windows need not be training rows: s=10 and s=80 of the middle run fall either
    side of the 148.5 m cut (chain 109 and 179)."""
    sp = make_splitter(_three_runs(), buffer_m=0.0, n_blocks=2, mode="chain")

    got = chain_fold_of(sp.meta, np.array([MID, MID, EAST]), np.array([10.0, 80.0, 5.0]))

    assert got.tolist() == [0, 1, 1]


def test_chain_fold_of_refuses_unknown_runs_and_missing_s():
    sp = make_splitter(_three_runs(), buffer_m=0.0, n_blocks=2, mode="chain")

    got = chain_fold_of(sp.meta, np.array(["never_trained", MID]), np.array([10.0, np.nan]))

    assert got.tolist() == [-1, -1]


def test_chain_fold_of_withholds_windows_inside_the_buffer_of_a_cut():
    """The cut sits at chain 148.5 m = MID s 49.5. With a 5 m buffer, s 46 (3.5 m from
    the cut) is too close to the other fold's training ground to score out-of-fold;
    s 40 (9.5 m) is not."""
    sp = make_splitter(_three_runs(), buffer_m=0.0, n_blocks=2, mode="chain")

    got = chain_fold_of(sp.meta, np.array([MID, MID]), np.array([46.0, 40.0]),
                        buffer_m=5.0)

    assert got.tolist() == [-1, 0]


def test_windows_past_a_runs_labelled_end_stay_on_that_runs_own_stretch():
    """Scoring tables cover more ground than the labelled rows the layout was built
    from. WEST s=150 is 51 m past WEST's labelled end: extrapolated along the chain it
    would land at 150 in MID's stretch (fold 1); it belongs to WEST's end (fold 0).
    EAST s=-60 likewise stays at EAST's start (fold 1), not in MID's stretch (fold 0)."""
    sp = make_splitter(_three_runs(), buffer_m=0.0, n_blocks=2, mode="chain")

    got = chain_fold_of(sp.meta, np.array([WEST, EAST]), np.array([150.0, -60.0]))

    assert got.tolist() == [0, 1]
