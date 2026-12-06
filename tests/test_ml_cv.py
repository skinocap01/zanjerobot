import numpy as np
import pandas as pd
import pytest

from zanjerobot.ml.cv import (BLOCK_MODE, GROUP_MODE, DegenerateSplitError, Split,
                          make_splitter)


def _table(n, *, group="r", s0=0.0, step=1.0, label_id=None):
    s = s0 + step * np.arange(n)
    return pd.DataFrame({"group": [group] * n, "s_along": s,
                         "label_id": label_id if label_id is not None else -np.ones(n, int)})


def _seam_table():
    """Two runs driven back-to-back down the same canal: group 'a' spans s=[0,49],
    group 'b' butts directly against it at s=[50,94] — plus 5 rows in 'b' with
    unknown position (a GPS dropout), s_along=NaN. No gap between the groups, so any
    seam trimming has to come from the buffer, not from pre-existing separation."""
    a = pd.DataFrame({"group": ["a"] * 50, "s_along": np.arange(50, dtype=float),
                      "label_id": -np.ones(50, int)})
    b_s = np.concatenate([np.arange(50, 95, dtype=float), np.full(5, np.nan)])
    b = pd.DataFrame({"group": ["b"] * 50, "s_along": b_s, "label_id": -np.ones(50, int)})
    return pd.concat([a, b], ignore_index=True)


def test_one_group_gives_contiguous_spatial_blocks():
    sp = make_splitter(_table(400), buffer_m=0.0, n_blocks=4)
    assert (sp.mode, sp.scope) == (BLOCK_MODE, "within-survey-spatial")
    assert len(sp.folds) == 4


def test_two_groups_give_leave_one_group_out():
    df = pd.concat([_table(50, group="a", s0=0.0), _table(50, group="b", s0=200.0)],
                   ignore_index=True)
    sp = make_splitter(df, buffer_m=0.0, n_blocks=4)
    assert (sp.mode, sp.scope) == (GROUP_MODE, "across-run")
    assert len(sp.folds) == 2
    for train, test in sp.folds:
        assert len(set(df["group"].to_numpy()[test])) == 1


def test_seam_buffer_drops_exactly_the_rows_within_buffer_of_the_test_interval():
    """100 rows at 1 m spacing, 2 blocks -> test block 0 spans s=[0,49]. With
    buffer_m=7.5 a training row survives only if s > 49 + 7.5 = 56.5, so s=50..56 go
    and s=57..99 stay."""
    sp = make_splitter(_table(100), buffer_m=7.5, n_blocks=2)
    train, test = sp.folds[0]
    assert list(test) == list(range(50))
    assert list(train) == list(range(57, 100))


def test_straddling_polygon_is_dropped_from_that_fold_on_both_sides():
    """label_id 7 has windows on both sides of the block boundary; no polygon may
    contribute to train and test in the same fold."""
    lid = -np.ones(100, int)
    lid[47:53] = 7                                  # straddles the s=50 boundary
    sp = make_splitter(_table(100, label_id=lid), buffer_m=0.0, n_blocks=2)
    train, test = sp.folds[0]
    assert 7 not in set(lid[test]) and 7 not in set(lid[train])
    assert list(test) == list(range(47))            # 47-49 removed from test
    assert list(train) == list(range(53, 100))      # 50-52 removed from train


def test_no_groups_and_no_s_along_raises():
    df = pd.DataFrame({"group": ["", ""], "s_along": [np.nan, np.nan],
                       "label_id": [-1, -1]})
    with pytest.raises(DegenerateSplitError):
        make_splitter(df, buffer_m=7.5, n_blocks=4)


def test_no_input_ever_yields_a_random_k_fold():
    """The contract, tested rather than asserted in prose: whatever the row ORDER,
    every fold's held-out rows are one group (group mode) or one contiguous s_along
    interval (block mode) — never an interleaved random sample. Train and test are
    always disjoint, and the fold test intervals never overlap each other.

    The contiguity check is the load-bearing part: it is not enough for a fold's test
    span [min, max] to avoid overlapping another fold's span (an implementation that
    scrambled a few interior rows between correctly-bounded folds would still pass
    that check) — every row of the WHOLE table whose s_along falls inside a fold's
    span must actually be a member of that fold's test set, with no gaps."""
    df = _table(400).sample(frac=1.0, random_state=1).reset_index(drop=True)
    sp = make_splitter(df, buffer_m=0.0, n_blocks=4)
    assert sp.mode in (GROUP_MODE, BLOCK_MODE)
    s = df["s_along"].to_numpy(float)
    spans = []
    for train, test in sp.folds:
        assert set(train).isdisjoint(set(test))
        t_lo, t_hi = s[test].min(), s[test].max()
        spans.append((t_lo, t_hi))
        expected = set(np.where((s >= t_lo) & (s <= t_hi))[0].tolist())
        assert set(test.tolist()) == expected      # no interior row scrambled out
    for i in range(len(spans)):
        for j in range(i + 1, len(spans)):
            assert spans[i][1] < spans[j][0] or spans[j][1] < spans[i][0]


def test_group_mode_endpoint_seam_buffer_trims_rows_near_the_seam():
    """The runs' s_along intervals butt together with no gap, so the endpoint buffer
    in _group_folds — not any pre-existing separation — is what has to do the
    trimming on both sides of the seam. buffer_m=7.5: holding out 'a' (s=[0,49])
    should trim group b's training rows to s > 56.5; holding out 'b' (whose finite
    span is s=[50,94]) should trim group a's training rows to s < 42.5."""
    sp = make_splitter(_seam_table(), buffer_m=7.5, n_blocks=4)
    assert (sp.mode, sp.scope) == (GROUP_MODE, "across-run")
    train_a_out, test_a_out = sp.folds[0]              # sorted groups: 'a' held out first
    train_b_out, test_b_out = sp.folds[1]

    assert list(test_a_out) == list(range(50))
    assert list(train_a_out) == list(range(57, 95))    # b's s=57..94; NaN rows 95-99 gone too

    assert list(test_b_out) == list(range(50, 100))
    assert list(train_b_out) == list(range(0, 43))     # a's s=0..42


def test_group_with_entirely_nan_s_along_raises_a_named_error():
    """A second labeled group whose s_along is ALL NaN (no centerline configured when
    its features were extracted) previously collapsed leave-one-group-out below 2
    folds: holding out the real run leaves only the NaN-position rows as training
    candidates, which the buffer's unconditional finite-drop then empties — and the
    resulting 'intervals overlap' message misdiagnosed the cause, sending the
    operator hunting a nonexistent overlap. The refusal must name the offending
    group and the actual fix, and must NOT claim the intervals overlap."""
    df = pd.concat([_table(50, group="a"),
                    _table(6, group="b", s0=np.nan)], ignore_index=True)
    with pytest.raises(DegenerateSplitError) as ei:
        make_splitter(df, buffer_m=7.5, n_blocks=4)
    msg = str(ei.value)
    assert "'b'" in msg
    assert "s_along" in msg and "centerline" in msg
    assert "overlap" not in msg


def test_group_mode_unknown_position_training_rows_are_dropped_even_with_zero_buffer():
    """Regression test for the NaN policy bug: at buffer_m=0 the seam buffer applies
    no distance trim, but a training row with unknown position (NaN s_along) still
    can never be shown to be safely far from the held-out run, so it must be dropped
    regardless. Before the fix, _apply_buffer's buffer_m<=0 branch returned `train`
    unfiltered, so these 5 unknown-position rows survived into training."""
    sp = make_splitter(_seam_table(), buffer_m=0.0, n_blocks=4)
    train_a_out, test_a_out = sp.folds[0]
    train_b_out, test_b_out = sp.folds[1]

    assert list(test_a_out) == list(range(50))
    assert list(train_a_out) == list(range(50, 95))    # all of b's finite rows; no NaN rows

    assert list(test_b_out) == list(range(50, 100))
    assert list(train_b_out) == list(range(0, 50))     # all of a; nothing to drop


# ---------------------------------------------------------------------------
# Geographic seam buffer: s_along is per-run, so it cannot express adjacency
# ---------------------------------------------------------------------------

M_PER_DEG = 111_320.0


def _geo_table(n, *, group, lat0, lon0, s0=0.0, step_m=1.0):
    """A run whose s_along starts at 0 (its own centerline) at a given lat/lon."""
    s = s0 + step_m * np.arange(n)
    return pd.DataFrame({
        "group": [group] * n, "s_along": s, "label_id": -np.ones(n, int),
        "centroid_lat": np.full(n, lat0),
        "centroid_lon": lon0 + (s / (M_PER_DEG * np.cos(np.radians(lat0))))})


def test_geographic_buffer_keeps_a_distant_group_whose_s_range_overlaps():
    """The real defect: every run has its OWN centerline starting at s=0, so their
    s_along ranges overlap numerically while the runs sit 20 km apart. The s-interval
    buffer read that as adjacency and emptied the training set; a geographic buffer
    must keep every row."""
    df = pd.concat([_geo_table(60, group="a", lat0=33.60, lon0=-112.17),
                    _geo_table(60, group="b", lat0=33.49, lon0=-112.00)],
                   ignore_index=True)
    sp = make_splitter(df, buffer_m=7.5, n_blocks=4)
    assert (sp.mode, sp.scope) == (GROUP_MODE, "across-run")
    assert len(sp.folds) == 2
    for train, test in sp.folds:
        assert len(train) == 60 and len(test) == 60


def test_geographic_buffer_still_trims_a_genuine_physical_seam():
    """dirty1 and dirty2 abut within ~32 m in reality, so their seam must still be
    buffered — the fix must not become 'no buffering at all'."""
    a = _geo_table(60, group="a", lat0=33.60, lon0=-112.17)
    # b starts 3 m past a's last point: the first few rows are inside a 7.5 m buffer
    lon_b = float(a["centroid_lon"].iloc[-1]) + 3.0 / (M_PER_DEG * np.cos(np.radians(33.60)))
    b = _geo_table(60, group="b", lat0=33.60, lon0=lon_b)
    sp = make_splitter(pd.concat([a, b], ignore_index=True), buffer_m=7.5, n_blocks=4)
    train_a_out, test_a_out = sp.folds[0]
    assert len(test_a_out) == 60
    assert len(train_a_out) < 60, "rows near the physical seam must be trimmed"
    assert len(train_a_out) > 40, "only the seam should be trimmed, not the whole run"


def test_geographic_buffer_drops_training_rows_with_unknown_position():
    """Parity with the s_along NaN policy: a row whose position is unknown cannot be
    shown to be far enough from the held-out run, so it is never trained on."""
    a = _geo_table(60, group="a", lat0=33.60, lon0=-112.17)
    b = _geo_table(60, group="b", lat0=33.49, lon0=-112.00)
    b.loc[b.index[:5], "centroid_lat"] = np.nan
    sp = make_splitter(pd.concat([a, b], ignore_index=True), buffer_m=7.5, n_blocks=4)
    train_a_out, _ = sp.folds[0]
    assert len(train_a_out) == 55


def test_four_independent_runs_all_produce_folds():
    """Regression for the real corpus: four runs, each with its own centerline
    starting at s=0. Under the s-interval buffer the widest run's fold was silently
    dropped for having an empty training set, giving 3 folds for 4 groups."""
    df = pd.concat([
        _geo_table(200, group="clean", lat0=33.49, lon0=-112.00),   # widest s range
        _geo_table(60, group="d1", lat0=33.5955, lon0=-112.1790),
        _geo_table(40, group="d2", lat0=33.6013, lon0=-112.1850),
        _geo_table(90, group="d3", lat0=33.6060, lon0=-112.2000),
    ], ignore_index=True)
    sp = make_splitter(df, buffer_m=7.5, n_blocks=4)
    assert len(sp.folds) == 4, "every group must be held out in turn"
    for train, test in sp.folds:
        assert train.size > 0 and test.size > 0


def test_s_along_buffer_is_still_used_when_no_coordinates_are_present():
    """Block folds within ONE run share a real s_along axis, and older tables carry
    no centroid columns — that path must keep working unchanged."""
    sp = make_splitter(_seam_table(), buffer_m=7.5, n_blocks=4)
    train_a_out, _ = sp.folds[0]
    assert list(train_a_out) == list(range(57, 95))
