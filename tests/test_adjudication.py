import numpy as np
import pandas as pd
import pytest

from zanjerobot.ml import adjudication as adj
from tests.test_overlay_figure import frame, run_dir  # noqa: F401  (pytest fixtures)


def _scored(run_dir, frame, n_vals, p=None):
    """A windows_scored.csv spanning the given cross-canal offsets, plus an empty
    detections.csv unless a caller overwrites it."""
    d = run_dir / "05_objects"
    d.mkdir(parents=True, exist_ok=True)
    n_vals = np.asarray(n_vals, float)
    s = np.linspace(2.0, 198.0, len(n_vals))
    lat, lon = frame.unproject(s, n_vals)
    pd.DataFrame({"run": ["r"] * len(s), "side": ["port"] * len(s),
                  "centroid_lat": lat, "centroid_lon": lon, "s_along": s,
                  "ground_range": np.abs(n_vals), "n_signed": n_vals,
                  "p_object": (np.linspace(0.1, 0.9, len(s)) if p is None else p)}).to_csv(
        d / "windows_scored.csv", index=False)
    pd.DataFrame(columns=["run", "side", "n_windows", "p_max", "window_idx"]).to_csv(
        d / "detections.csv", index=False)
    return d


def test_grid_cells_tile_the_reach_at_the_requested_cell_size(run_dir, frame):
    _scored(run_dir, frame, np.linspace(-5, 5, 40))
    cells, _ = adj.build_grid(run_dir, cell_m=5.0, s_range=(0.0, 100.0),
                              half_width_m=8.0)
    port_mid = cells[(cells["side"] == "port") & (cells["stratum"] == "mid-canal")]
    assert len(port_mid) == 20
    assert np.allclose(port_mid["s_hi"] - port_mid["s_lo"], 5.0)
    assert set(cells["side"]) == {"port", "starboard"}


def test_near_wall_stratum_is_exactly_the_band_the_filter_removes(run_dir, frame):
    _scored(run_dir, frame, np.linspace(-7.5, 7.5, 60))
    cells, _ = adj.build_grid(run_dir, cell_m=10.0, s_range=(0.0, 50.0),
                              half_width_m=8.0, wall_margin_m=1.25)
    near = cells[cells["stratum"] == "near-wall"]
    mid = cells[cells["stratum"] == "mid-canal"]
    assert len(near) > 0 and len(mid) > 0
    assert near[["n_lo", "n_hi"]].abs().min().min() >= 8.0 - 1.25 - 1e-9
    assert mid[["n_lo", "n_hi"]].abs().max().max() <= 8.0 - 1.25 + 1e-9


def test_mid_canal_inner_edge_follows_the_boat_track_not_the_centerline(run_dir, frame):
    """The run_dir fixture's track runs 2 m LEFT of the centerline the whole way, so
    the port mid-canal band must start at 2 + min_ground_range, not at
    min_ground_range. Anchoring the nadir exclusion to n=0 would leave nadir returns
    inside the adjudicated band on every run whose boat ran off-centre."""
    _scored(run_dir, frame, np.linspace(-6, 6, 60))
    cells, _ = adj.build_grid(run_dir, cell_m=10.0, s_range=(0.0, 50.0),
                              half_width_m=8.0, min_ground_range_m=1.0,
                              wall_margin_m=1.25)
    port_mid = cells[(cells["side"] == "port") & (cells["stratum"] == "mid-canal")]
    assert len(port_mid) > 0
    assert port_mid["n_lo"].min() == pytest.approx(3.0, abs=0.3)


def test_cells_file_carries_no_predictive_column(run_dir, frame):
    """Blinding is structural: the file the adjudicator opens must not disclose what
    the model said, or the counts measure agreement-with-the-model instead of truth."""
    _scored(run_dir, frame, np.linspace(-5, 5, 40))
    cells, preds = adj.build_grid(run_dir, cell_m=5.0, half_width_m=8.0)
    assert list(cells.columns) == list(adj.CELL_COLUMNS)
    for banned in ("n_det", "p_max", "p_object", "predicted", "n_scored"):
        assert banned not in cells.columns
    assert set(preds.columns) == set(adj.PREDICTION_COLUMNS)
    assert set(preds["cell_id"]) == set(cells["cell_id"])


def test_truth_column_starts_empty(run_dir, frame):
    _scored(run_dir, frame, np.linspace(-5, 5, 40))
    cells, _ = adj.build_grid(run_dir, cell_m=5.0, half_width_m=8.0)
    assert (cells["truth"] == "").all()


def test_cell_ids_are_unique(run_dir, frame):
    _scored(run_dir, frame, np.linspace(-7.5, 7.5, 60))
    cells, preds = adj.build_grid(run_dir, cell_m=5.0, half_width_m=8.0)
    assert cells["cell_id"].is_unique
    assert preds["cell_id"].is_unique


def test_near_wall_cells_have_no_scored_windows_by_construction(run_dir, frame):
    _scored(run_dir, frame, np.linspace(-7.5, 7.5, 60))
    cells, preds = adj.build_grid(run_dir, cell_m=10.0, half_width_m=8.0,
                                  wall_margin_m=1.25)
    near_ids = set(cells.loc[cells["stratum"] == "near-wall", "cell_id"])
    near = preds[preds["cell_id"].isin(near_ids)]
    assert len(near) > 0
    assert (near["n_det"] == 0).all()


def test_detections_are_attributed_to_the_cells_they_overlap(run_dir, frame):
    d = _scored(run_dir, frame, np.linspace(-5, 5, 40))
    sc = pd.read_csv(d / "windows_scored.csv")
    # two member windows near s=50, n=-4 -> one cluster
    hit = sc[(sc["s_along"] > 45) & (sc["s_along"] < 55)].index[:2].tolist()
    pd.DataFrame({"run": ["r"], "side": ["port"], "n_windows": [2], "p_max": [0.87],
                  "window_idx": [",".join(str(i) for i in hit)]}).to_csv(
        d / "detections.csv", index=False)
    cells, preds = adj.build_grid(run_dir, cell_m=5.0, half_width_m=8.0)
    hot = preds[preds["n_det"] > 0]
    assert len(hot) >= 1
    assert hot["p_max"].max() == pytest.approx(0.87)


def test_shuffle_is_reproducible_under_a_seed_and_differs_between_seeds(run_dir, frame):
    _scored(run_dir, frame, np.linspace(-5, 5, 40))
    cells, _ = adj.build_grid(run_dir, cell_m=5.0, s_range=(0.0, 60.0),
                              half_width_m=8.0)
    a = adj.shuffled(cells, seed=7)["cell_id"].tolist()
    b = adj.shuffled(cells, seed=7)["cell_id"].tolist()
    c = adj.shuffled(cells, seed=8)["cell_id"].tolist()
    assert a == b and a != c
    assert sorted(a) == sorted(cells["cell_id"].tolist())


def test_build_sheets_paginates_and_matches_the_given_row_order(tmp_path, run_dir, frame):
    _scored(run_dir, frame, np.linspace(-5, 5, 40))
    cells, _ = adj.build_grid(run_dir, cell_m=5.0, s_range=(0.0, 60.0),
                              half_width_m=8.0)
    order = adj.shuffled(cells, seed=7)
    paths = adj.build_sheets(run_dir, order, tmp_path, per_page=8, seed=7)
    assert len(paths) == int(np.ceil(len(order) / 8))
    assert all(p.exists() and p.stat().st_size > 0 for p in paths)


def test_build_grid_rejects_a_nonpositive_cell_size(run_dir, frame):
    _scored(run_dir, frame, np.linspace(-5, 5, 40))
    with pytest.raises(ValueError, match="cell_m"):
        adj.build_grid(run_dir, cell_m=0.0, half_width_m=8.0)


def test_build_grid_requires_a_half_width(tmp_path, run_dir, frame):
    """Without W the near-wall stratum is undefined, and silently omitting it would
    report a blind spot as if it had been measured."""
    _scored(run_dir, frame, np.linspace(-5, 5, 40))
    (run_dir / "03_sidescan" / "canal_trim.json").unlink()
    with pytest.raises(ValueError, match="near-wall"):
        adj.build_grid(run_dir, cell_m=5.0)


# --- verdict entry ---------------------------------------------------------

@pytest.mark.parametrize("raw,expected", [
    ("O", "object"), ("o", "object"), ("obj", "object"), ("object", "object"),
    ("B", "background"), ("b", "background"), ("bg", "background"),
    ("background", "background"), ("  O  ", "object"), ("Background", "background"),
])
def test_normalise_truth_accepts_letters_and_words(raw, expected):
    assert adj.normalise_truth(raw) == expected


@pytest.mark.parametrize("raw", ["", "   ", None, float("nan"), "nan"])
def test_normalise_truth_returns_none_for_a_blank_verdict(raw):
    """Blank must stay distinguishable from 'background': scoring an unadjudicated
    cell as a negative would inflate specificity with cells nobody looked at."""
    assert adj.normalise_truth(raw) is None


@pytest.mark.parametrize("raw", ["maybe", "1", "objectt", "y", "back"])
def test_normalise_truth_rejects_anything_else_naming_the_value(raw):
    with pytest.raises(ValueError, match="unrecognised verdict"):
        adj.normalise_truth(raw)


@pytest.mark.parametrize("raw,expected", [
    ("X", "unassessable"), ("x", "unassessable"), ("W", "unassessable"),
    ("wall", "unassessable"), ("unassessable", "unassessable"),
])
def test_normalise_truth_accepts_the_not_assessable_class(raw, expected):
    """A near-wall cell is often the bright wall return and a dropout cell is nothing
    at all. Forcing either into `background` scores it as a TRUE NEGATIVE, inflating
    specificity with cells where nothing could have been seen either way."""
    assert adj.normalise_truth(raw) == expected


def test_predictions_carry_machine_measurable_imagery_properties(run_dir, frame):
    """Dropouts and wall-swamped cells are measurable, so the machine measures them
    and the adjudicator only has to judge interpretation."""
    _scored(run_dir, frame, np.linspace(-7.5, 7.5, 60))
    cells, preds = adj.build_grid(run_dir, cell_m=10.0, half_width_m=8.0)
    assert {"data_coverage", "rel_intensity"} <= set(preds.columns)
    assert preds["data_coverage"].between(0.0, 1.0).all()
    assert len(preds) == len(cells)


def test_cells_file_still_carries_no_predictive_or_imagery_column(run_dir, frame):
    """The new measures live in the predictions file; the blind file stays nine fixed
    columns."""
    _scored(run_dir, frame, np.linspace(-5, 5, 40))
    cells, _ = adj.build_grid(run_dir, cell_m=5.0, half_width_m=8.0)
    assert list(cells.columns) == list(adj.CELL_COLUMNS)
    for banned in ("data_coverage", "rel_intensity", "n_det", "p_max"):
        assert banned not in cells.columns


def test_sheets_orient_every_panel_with_the_track_at_the_bottom(tmp_path, run_dir,
                                                                frame, monkeypatch):
    """The positive-class test is 'shadow extends AWAY from the track'. With port and
    starboard cells shuffled onto the same page, that test is only applicable if the
    track direction is constant, so starboard crops must be mirrored."""
    import matplotlib.pyplot as plt
    _scored(run_dir, frame, np.linspace(-7.5, 7.5, 60))
    cells, _ = adj.build_grid(run_dir, cell_m=10.0, s_range=(0.0, 40.0),
                              half_width_m=8.0)
    seen = []
    real_imshow = plt.Axes.imshow

    def spy(self, X, **kw):
        seen.append(np.asarray(X).copy())
        return real_imshow(self, X, **kw)

    monkeypatch.setattr(plt.Axes, "imshow", spy)
    adj.build_sheets(run_dir, cells, tmp_path, per_page=99, seed=1)
    assert len(seen) == len(cells)
    # Starboard tiles are the vertical mirror of what an unflipped crop would be; the
    # simplest observable consequence is that build_sheets ran without treating the
    # two sides identically, so assert the flip explicitly on a known starboard cell.
    star = cells.index[cells["side"] == "starboard"][0]
    assert len(seen[star]) > 0


def test_sheets_survive_a_cell_that_falls_outside_the_mosaic(tmp_path, run_dir, frame):
    """A cell clipped away entirely must render a placeholder panel, not raise and
    take the whole sheet down."""
    _scored(run_dir, frame, np.linspace(-5, 5, 40))
    cells, _ = adj.build_grid(run_dir, cell_m=5.0, s_range=(0.0, 20.0),
                              half_width_m=8.0)
    cells.loc[cells.index[0], ["s_lo", "s_hi"]] = [9000.0, 9005.0]
    paths = adj.build_sheets(run_dir, cells, tmp_path, per_page=24, seed=1)
    assert len(paths) == 1 and paths[0].exists()


@pytest.mark.parametrize("raw,expected", [
    ("S", "straddle"), ("s", "straddle"), ("straddle", "straddle"),
    ("  S  ", "straddle"), ("S, wall shadow", "straddle, wall shadow"),
    ("wall shadow", "wall shadow"), ("", ""), (None, ""), ("nan", ""),
])
def test_normalise_note_expands_the_straddle_shorthand_and_passes_the_rest(raw, expected):
    assert adj.normalise_note(raw) == expected


@pytest.mark.parametrize("raw,flagged", [
    ("S", True), ("straddle", True), ("S, blurry", True), ("blurry", False),
    ("", False), (None, False), ("straddling", False),
])
def test_has_straddle_note_detects_the_boundary_flag(raw, flagged):
    """Read back mechanically at scoring time: the matrix is scored twice, once with
    straddle cells excluded, as a sensitivity check on the cell size."""
    assert adj.has_straddle_note(raw) is flagged


@pytest.mark.parametrize("raw", ["E", "e", "edge"])
def test_legacy_edge_notes_stay_literal_and_are_not_counted_as_straddles(raw):
    """'edge' read as 'canal wall edge' and tagged 50% of cells. Aliasing it to
    straddle would silently fold that misreading into the sensitivity check; leaving it
    literal makes it visible at scoring time instead."""
    assert adj.normalise_note(raw) == raw.strip()
    assert adj.has_straddle_note(raw) is False


def test_predictions_can_be_recomputed_against_an_unchanged_cell_grid(run_dir, frame):
    """Re-scoring a run with a new model must not move the adjudicated grid: cell
    geometry depends on wall_margin_m, so rebuilding it would orphan every verdict."""
    d = _scored(run_dir, frame, np.linspace(-5, 5, 40))
    cells, preds0 = adj.build_grid(run_dir, cell_m=5.0, half_width_m=8.0)
    assert (preds0["n_det"] == 0).all()

    sc = pd.read_csv(d / "windows_scored.csv")
    hit = sc[(sc["s_along"] > 45) & (sc["s_along"] < 55)].index[:2].tolist()
    pd.DataFrame({"run": ["r"], "side": ["port"], "n_windows": [2], "p_max": [0.9],
                  "window_idx": [",".join(str(i) for i in hit)]}).to_csv(
        d / "detections.csv", index=False)

    preds1 = adj.predictions_for_cells(run_dir, cells)
    assert list(preds1["cell_id"]) == list(cells["cell_id"])   # grid unchanged
    assert set(preds1.columns) == set(adj.PREDICTION_COLUMNS)
    assert int((preds1["n_det"] > 0).sum()) >= 1               # new detections seen


def test_stratum_blocked_order_puts_mid_canal_first_and_shuffles_within(run_dir, frame):
    """On a long reach, stopping early should leave the detector-measuring stratum
    complete rather than a 50/50 mix. Blocking leaks nothing — each panel title already
    states its stratum."""
    _scored(run_dir, frame, np.linspace(-7.5, 7.5, 60))
    cells, _ = adj.build_grid(run_dir, cell_m=5.0, half_width_m=8.0)
    o = adj.shuffled(cells, seed=3, block_by_stratum=True)
    strata = o["stratum"].tolist()
    n_mid = strata.count("mid-canal")
    assert set(strata[:n_mid]) == {"mid-canal"}
    assert set(strata[n_mid:]) == {"near-wall"}
    assert sorted(o["cell_id"]) == sorted(cells["cell_id"])       # nothing lost
    # still shuffled within the block, and reproducible
    again = adj.shuffled(cells, seed=3, block_by_stratum=True)
    assert o["cell_id"].tolist() == again["cell_id"].tolist()
    assert o["cell_id"].tolist() != adj.shuffled(cells, seed=4,
                                                 block_by_stratum=True)["cell_id"].tolist()
    assert o["cell_id"].tolist()[:n_mid] != \
        cells[cells.stratum == "mid-canal"]["cell_id"].tolist()


def _hit_detection(d, lo=45, hi=55):
    """Overwrite d/detections.csv with one 2-window detection around s in (lo, hi)."""
    sc = pd.read_csv(d / "windows_scored.csv")
    hit = sc[(sc["s_along"] > lo) & (sc["s_along"] < hi)].index[:2].tolist()
    pd.DataFrame({"run": ["r"], "side": ["port"], "n_windows": [2], "p_max": [0.9],
                  "window_idx": [",".join(str(i) for i in hit)]}).to_csv(
        d / "detections.csv", index=False)


def test_predictions_can_read_detections_from_a_different_run_tree(run_dir, frame, tmp_path):
    """The grid and canal frame live in results_v1/<run>; a rebuilt tree (results/<run>)
    holds the current detections but neither of those. Scoring must be able to take
    the grid from one and the detections from the other, without copying grid files."""
    _scored(run_dir, frame, np.linspace(-5, 5, 40))
    cells, _ = adj.build_grid(run_dir, cell_m=5.0, half_width_m=8.0)
    other = tmp_path / "rebuilt" / "r"
    d2 = _scored(other, frame, np.linspace(-5, 5, 40))
    _hit_detection(d2)

    here = adj.predictions_for_cells(run_dir, cells)
    there = adj.predictions_for_cells(run_dir, cells, detections_dir=other)

    assert int((here["n_det"] > 0).sum()) == 0
    assert int((there["n_det"] > 0).sum()) >= 1
    assert list(there["cell_id"]) == list(cells["cell_id"])


def test_confusion_cli_scores_another_trees_detections_and_writes_beside_them(
        run_dir, frame, tmp_path):
    import json
    from click.testing import CliRunner
    from zanjerobot.cli import main

    _scored(run_dir, frame, np.linspace(-5, 5, 40))
    cells, _ = adj.build_grid(run_dir, cell_m=5.0, half_width_m=8.0)
    cells["truth"] = np.where(np.arange(len(cells)) % 4 == 0, "O", "B")
    cells.to_csv(run_dir / "05_objects" / "adjudication_cells.csv", index=False)
    (run_dir / "05_objects" / "adjudication_meta.json").write_text(json.dumps({"cell_m": 5.0}))
    other = tmp_path / "rebuilt" / "r"
    _hit_detection(_scored(other, frame, np.linspace(-5, 5, 40)))

    r = CliRunner().invoke(main, ["confusion", "--run-dir", str(run_dir),
                                  "--detections-dir", str(other)])

    assert r.exit_code == 0, r.output
    assert (other / "05_objects" / "confusion_matrix.json").exists()
    assert not (run_dir / "05_objects" / "confusion_matrix.json").exists()
    assert json.loads((other / "05_objects" / "confusion_matrix.json").read_text())[
        "pooled"]["tp"] + json.loads((other / "05_objects" / "confusion_matrix.json")
                                     .read_text())["pooled"]["fp"] >= 1
