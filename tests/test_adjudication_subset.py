"""Sampling an adjudicated grid for a SECOND adjudicator, to measure Cohen's kappa.

Every conclusion drawn from the blinded grid on 2026-09-03 — that consensus training
helps, that `full_lda` is the worst model, that 126 of 285 object cells contain no zw
polygon — rests on ONE person's judgment. Kappa is how that assumption stops being an
assumption, and it needs the same cells judged twice, independently.

The property this module exists to guarantee is NEGATIVE: the second adjudicator must not
be able to see the first one's verdict. A subset that leaks `truth` measures agreement
with a number already on the page, which is worse than no measurement at all because it
looks like one.
"""
import numpy as np
import pandas as pd
import pytest

from zanjerobot.ml import adjudication as adj


def _adjudicated(n_mid=60, n_wall=40, seed=0):
    """A grid as it looks AFTER adjudication: every truth filled, some notes written."""
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n_mid + n_wall):
        mid = i < n_mid
        rows.append({
            "cell_id": f"{'P' if i % 2 else 'S'}{i:04d}{'M' if mid else 'W'}",
            "side": "port" if i % 2 else "starboard",
            "s_lo": 5.0 * i, "s_hi": 5.0 * i + 5.0,
            "n_lo": 1.0 if mid else 5.95, "n_hi": 5.95 if mid else 7.2,
            "stratum": "mid-canal" if mid else "near-wall",
            "truth": rng.choice(["object", "background", "unassessable"]),
            "notes": "straddle" if i % 7 == 0 else "",
        })
    return pd.DataFrame(rows, columns=adj.CELL_COLUMNS)


def test_truth_is_blank_so_the_second_adjudicator_cannot_see_the_first():
    """The whole point. A leaked verdict makes kappa measure obedience, not agreement."""
    out = adj.subset_for_second_adjudicator(_adjudicated(), n=20, seed=1)

    assert out["truth"].astype(str).str.strip().eq("").all()


def test_notes_are_blank_too(_=None):
    """`notes` carries free text and the `straddle` marker — both leak the first read."""
    out = adj.subset_for_second_adjudicator(_adjudicated(), n=20, seed=1)

    assert out["notes"].astype(str).str.strip().eq("").all()


def test_cell_ids_are_preserved_exactly_so_kappa_can_join():
    src = _adjudicated()

    out = adj.subset_for_second_adjudicator(src, n=25, seed=3)

    assert set(out["cell_id"]).issubset(set(src["cell_id"]))
    assert out["cell_id"].is_unique


def test_geometry_is_carried_through_unchanged():
    """Same cell must mean the same patch of canal, or the two reads are not comparable."""
    src = _adjudicated()

    out = adj.subset_for_second_adjudicator(src, n=15, seed=2)

    j = out.merge(src, on="cell_id", suffixes=("", "_src"))
    for c in ("side", "s_lo", "s_hi", "n_lo", "n_hi", "stratum"):
        assert (j[c] == j[f"{c}_src"]).all(), f"{c} drifted"


def test_defaults_to_mid_canal_only():
    """near-wall is ~90% unassessable, so including it inflates agreement for free."""
    out = adj.subset_for_second_adjudicator(_adjudicated(), n=30, seed=0)

    assert (out["stratum"] == "mid-canal").all()


def test_stratum_all_takes_both():
    out = adj.subset_for_second_adjudicator(_adjudicated(), n=80, seed=0, stratum="all")

    assert set(out["stratum"]) == {"mid-canal", "near-wall"}


def test_only_samples_cells_the_first_adjudicator_actually_judged():
    """A blank cell yields no kappa pair, so sampling one wastes a sheet."""
    src = _adjudicated()
    src.loc[src.index[:40], "truth"] = ""          # 40 mid-canal cells never judged

    out = adj.subset_for_second_adjudicator(src, n=100, seed=0)

    judged = set(src.loc[src["truth"].astype(str).str.strip() != "", "cell_id"])
    assert set(out["cell_id"]).issubset(judged)


def test_is_reproducible_under_a_seed_and_varies_without_one():
    src = _adjudicated()

    a = adj.subset_for_second_adjudicator(src, n=20, seed=5)
    b = adj.subset_for_second_adjudicator(src, n=20, seed=5)
    c = adj.subset_for_second_adjudicator(src, n=20, seed=6)

    assert list(a["cell_id"]) == list(b["cell_id"])
    assert list(a["cell_id"]) != list(c["cell_id"])


def test_asking_for_more_than_exists_returns_what_there_is():
    src = _adjudicated(n_mid=12, n_wall=5)

    out = adj.subset_for_second_adjudicator(src, n=500, seed=0)

    assert len(out) == 12


def test_columns_match_the_grid_schema_so_the_file_is_drop_in():
    out = adj.subset_for_second_adjudicator(_adjudicated(), n=10, seed=0)

    assert list(out.columns) == adj.CELL_COLUMNS


def test_the_source_frame_is_not_mutated():
    """Blanking must not reach back into the adjudicated grid — that would destroy it."""
    src = _adjudicated()
    before = src.copy(deep=True)

    adj.subset_for_second_adjudicator(src, n=30, seed=0)

    pd.testing.assert_frame_equal(src, before)


def test_order_is_shuffled_not_along_track():
    """Adjudicating in track order lets the eye carry context between neighbours."""
    out = adj.subset_for_second_adjudicator(_adjudicated(n_mid=60, n_wall=0),
                                            n=60, seed=0)

    assert list(out["s_lo"]) != sorted(out["s_lo"]), "cells came back in track order"


def test_blank_verdicts_that_round_tripped_through_csv_are_not_treated_as_judged(tmp_path):
    """The bug the CLI test caught and this file's other tests missed.

    An all-blank `truth` column comes back from `read_csv` as float NaN, and
    `Series([nan]).astype(str)` PRESERVES the NaN instead of yielding "nan" — so a
    string-equality test counts every unjudged cell as judged and hands the second
    adjudicator cells with no first read to pair against.
    """
    src = _adjudicated()
    src["truth"] = ""
    p = tmp_path / "cells.csv"
    src.to_csv(p, index=False)
    back = pd.read_csv(p)
    assert back["truth"].isna().all(), "fixture no longer reproduces the round-trip"

    with pytest.raises(ValueError, match="no adjudicated"):
        adj.subset_for_second_adjudicator(back, n=10, seed=0)
