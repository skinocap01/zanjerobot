import numpy as np
import pandas as pd
import pytest

from zanjerobot.ml import confusion as cf


def _pair(truths, n_dets, strata=None, notes=None, cell_m=5.0, sides=None):
    n = len(truths)
    strata = strata or ["mid-canal"] * n
    sides = sides or ["port"] * n
    cells = pd.DataFrame({
        "cell_id": [f"C{i:03d}" for i in range(n)],
        "side": sides,
        "s_lo": np.arange(n) * cell_m, "s_hi": (np.arange(n) + 1) * cell_m,
        "n_lo": [1.0] * n, "n_hi": [6.0] * n,
        "stratum": strata, "truth": truths,
        "notes": notes or [""] * n})
    preds = pd.DataFrame({"cell_id": cells["cell_id"],
                          "n_windows": [5] * n, "n_scored": [5] * n,
                          "n_det": n_dets, "p_max": [0.9] * n,
                          "data_coverage": [1.0] * n, "rel_intensity": [1.0] * n})
    return cells, preds


def test_counts_come_out_of_the_two_by_two_correctly():
    cells, preds = _pair(["O", "O", "B", "B"], [1, 0, 1, 0])
    r = cf.score_cells(cells, preds, cell_m=5.0)["pooled"]
    assert (r["tp"], r["fn"], r["fp"], r["tn"]) == (1, 1, 1, 1)
    assert r["precision"] == pytest.approx(0.5)
    assert r["recall"] == pytest.approx(0.5)
    assert r["specificity"] == pytest.approx(0.5)
    assert r["accuracy"] == pytest.approx(0.5)


def test_unassessable_cells_leave_the_matrix_and_are_counted_separately():
    """An X cell scored as a true negative would inflate specificity with cells where
    nothing could have been seen either way."""
    cells, preds = _pair(["O", "B", "X", "X"], [1, 0, 0, 1])
    r = cf.score_cells(cells, preds, cell_m=5.0)["pooled"]
    assert (r["tp"], r["tn"], r["fp"], r["fn"]) == (1, 1, 0, 0)
    assert r["n_cells"] == 2
    assert r["n_unassessable"] == 2
    assert r["unassessable_rate"] == pytest.approx(0.5)


def test_strata_are_reported_separately_and_pooled():
    cells, preds = _pair(["O", "O", "B", "B"], [1, 0, 0, 0],
                         strata=["mid-canal", "near-wall", "mid-canal", "near-wall"])
    r = cf.score_cells(cells, preds, cell_m=5.0)
    assert set(r["by_stratum"]) == {"mid-canal", "near-wall"}
    assert r["by_stratum"]["mid-canal"]["tp"] == 1
    assert r["by_stratum"]["near-wall"]["fn"] == 1
    assert r["pooled"]["tp"] == 1 and r["pooled"]["fn"] == 1


def test_blank_truth_is_refused_and_names_the_row():
    cells, preds = _pair(["O", "", "B"], [1, 0, 0])
    with pytest.raises(ValueError, match="C001"):
        cf.score_cells(cells, preds, cell_m=5.0)


def test_unrecognised_truth_is_refused_and_names_the_value():
    cells, preds = _pair(["O", "maybe", "B"], [1, 0, 0])
    with pytest.raises(ValueError, match="maybe"):
        cf.score_cells(cells, preds, cell_m=5.0)


def test_a_cell_missing_from_predictions_is_refused():
    cells, preds = _pair(["O", "B"], [1, 0])
    with pytest.raises(ValueError, match="C001"):
        cf.score_cells(cells, preds.iloc[:1], cell_m=5.0)


def test_wilson_interval_brackets_the_point_estimate_and_is_bounded():
    lo, hi = cf.wilson(5, 10)
    assert 0.0 <= lo < 0.5 < hi <= 1.0
    assert cf.wilson(0, 10)[0] == pytest.approx(0.0, abs=1e-9)
    assert cf.wilson(10, 10)[1] == pytest.approx(1.0, abs=1e-9)
    assert all(np.isnan(v) for v in cf.wilson(0, 0))


def test_fp_per_100m_uses_the_assessed_cell_extent():
    cells, preds = _pair(["B"] * 4, [1, 1, 0, 0], cell_m=5.0)
    r = cf.score_cells(cells, preds, cell_m=5.0)["pooled"]
    assert r["extent_m"] == pytest.approx(20.0)
    assert r["fp_per_100m"] == pytest.approx(10.0)


def test_straddle_sensitivity_rescores_without_the_boundary_calls():
    """The straddle flag exists so the headline can be shown not to depend on cells
    whose verdict turned on where the grid happened to fall."""
    cells, preds = _pair(["O", "O", "B", "B"], [1, 0, 1, 0],
                         notes=["", "S", "", "S"])
    r = cf.score_cells(cells, preds, cell_m=5.0)
    assert r["pooled"]["tp"] == 1 and r["pooled"]["fn"] == 1
    ex = r["excluding_straddle"]["pooled"]
    assert ex["n_cells"] == 2                      # the two unflagged cells
    assert (ex["tp"], ex["fp"], ex["tn"], ex["fn"]) == (1, 1, 0, 0)
    assert r["n_straddle"] == 2


def test_straddle_on_an_unassessable_cell_is_reported_as_inert():
    """S means 'my O/B verdict would flip'; on an X cell there is no such verdict, and
    the cell is already out of the matrix. Report it rather than absorb it silently."""
    cells, preds = _pair(["O", "X", "B"], [1, 1, 0], notes=["", "S", ""])
    r = cf.score_cells(cells, preds, cell_m=5.0)
    assert r["n_straddle_on_unassessable"] == 1


def test_unassessable_cells_adjacent_to_a_confirmed_object_are_counted():
    """If the excluded cells sit against the object population, the exclusion is
    informative censoring and 'unassessable' must not read as 'empty'."""
    # three cells in a row: object, unassessable (touching it), unassessable (far)
    cells, preds = _pair(["O", "X", "B", "X"], [0, 0, 0, 0], cell_m=5.0)
    r = cf.score_cells(cells, preds, cell_m=5.0)
    assert r["n_unassessable_adjacent_to_object"] == 1
    assert r["unassessable_adjacent_rate"] == pytest.approx(0.5)


def test_cohens_kappa_is_one_for_identical_verdicts_and_zero_for_chance():
    a = ["object", "background", "object", "background"]
    assert cf.cohens_kappa(a, a) == pytest.approx(1.0)
    b = ["object", "object", "background", "background"]
    assert cf.cohens_kappa(a, b) == pytest.approx(0.0, abs=1e-9)


def test_cohens_kappa_rejects_mismatched_or_empty_input():
    with pytest.raises(ValueError, match="equal-length"):
        cf.cohens_kappa(["object"], ["object", "background"])
    with pytest.raises(ValueError, match="equal-length"):
        cf.cohens_kappa([], [])
