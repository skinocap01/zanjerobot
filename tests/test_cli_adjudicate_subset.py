"""`zanjerobot adjudicate-subset` — hand a second reader the same cells, blinded.

Kappa is the only thing standing between "the blinded grid says X" and "one person says
X". This command produces the second read's worksheet, and its job is mostly to NOT do
things: not reveal the first verdict, not overwrite the original grid, and not wipe a
second adjudication already in progress.
"""
import json

import numpy as np
import pandas as pd
import pytest
from click.testing import CliRunner

from zanjerobot.cli import main
from zanjerobot.ml import adjudication as adj
from tests.test_overlay_figure import frame, run_dir  # noqa: F401  (pytest fixtures)


def _adjudicated_run(run_dir, frame, seed=0):
    """Give the fixture run an adjudication_cells.csv with every verdict filled."""
    d = run_dir / "05_objects"
    d.mkdir(parents=True, exist_ok=True)
    n_vals = np.linspace(-5, 5, 40)
    s = np.linspace(2.0, 198.0, len(n_vals))
    lat, lon = frame.unproject(s, n_vals)
    pd.DataFrame({"run": ["r"] * len(s), "side": ["port"] * len(s),
                  "centroid_lat": lat, "centroid_lon": lon, "s_along": s,
                  "ground_range": np.abs(n_vals), "n_signed": n_vals,
                  "p_object": np.linspace(0.1, 0.9, len(s))}).to_csv(
        d / "windows_scored.csv", index=False)
    pd.DataFrame(columns=["run", "side", "n_windows", "p_max", "window_idx"]).to_csv(
        d / "detections.csv", index=False)
    cells, preds = adj.build_grid(run_dir, cell_m=5.0, s_range=(0.0, 100.0),
                                  half_width_m=8.0)
    rng = np.random.default_rng(seed)
    cells["truth"] = rng.choice(["object", "background", "unassessable"], len(cells))
    cells["notes"] = ["straddle" if i % 9 == 0 else "" for i in range(len(cells))]
    cells.to_csv(d / "adjudication_cells.csv", index=False)
    preds.to_csv(d / "adjudication_predictions.csv", index=False)
    return cells


def _run(run_dir, out, *extra):
    return CliRunner().invoke(main, ["adjudicate-subset", "--run-dir", str(run_dir),
                                     "--out-dir", str(out), *extra])


def test_writes_a_blanked_worksheet_and_sheets_in_its_own_folder(run_dir, frame, tmp_path):
    _adjudicated_run(run_dir, frame)
    out = tmp_path / "zw_kappa"

    r = _run(run_dir, out, "--n", "12", "--seed", "1")

    assert r.exit_code == 0, r.output
    cells = pd.read_csv(out / run_dir.name / "adjudication_cells.csv")
    assert len(cells) == 12
    assert cells["truth"].isna().all() or cells["truth"].astype(str).str.strip().eq("").all()
    assert cells["notes"].isna().all() or cells["notes"].astype(str).str.strip().eq("").all()
    assert list((out / run_dir.name).glob("adjudication_sheet_p*.png")), "no contact sheets"


def test_the_original_grid_is_left_exactly_as_it_was(run_dir, frame, tmp_path):
    _adjudicated_run(run_dir, frame)
    src = (run_dir / "05_objects" / "adjudication_cells.csv").read_text()

    _run(run_dir, tmp_path / "zw", "--n", "10")

    assert (run_dir / "05_objects" / "adjudication_cells.csv").read_text() == src


def test_cell_ids_join_back_to_the_source_so_kappa_can_pair_them(run_dir, frame, tmp_path):
    src = _adjudicated_run(run_dir, frame)
    out = tmp_path / "zw"

    _run(run_dir, out, "--n", "15", "--seed", "4")

    got = pd.read_csv(out / run_dir.name / "adjudication_cells.csv")
    assert set(got["cell_id"]).issubset(set(src["cell_id"]))


def test_provenance_is_recorded(run_dir, frame, tmp_path):
    _adjudicated_run(run_dir, frame)
    out = tmp_path / "zw"

    _run(run_dir, out, "--n", "11", "--seed", "7")

    meta = json.loads((out / "subset_meta.json").read_text())
    assert meta["seed"] == 7 and meta["stratum"] == "mid-canal"
    assert meta["runs"][0]["run_id"] == run_dir.name
    assert meta["runs"][0]["n_cells"] == 11


def test_refuses_to_clobber_a_second_adjudication_already_in_progress(run_dir, frame,
                                                                     tmp_path):
    """The failure that would destroy real work: zw has filled half the sheet and a
    re-run silently blanks it again."""
    _adjudicated_run(run_dir, frame)
    out = tmp_path / "zw"
    assert _run(run_dir, out, "--n", "10").exit_code == 0
    p = out / run_dir.name / "adjudication_cells.csv"
    partly = pd.read_csv(p, dtype={"truth": object})
    partly.loc[0, "truth"] = "object"
    partly.to_csv(p, index=False)

    r = _run(run_dir, out, "--n", "10")

    assert r.exit_code != 0
    assert "already exists" in r.output
    assert pd.read_csv(p).loc[0, "truth"] == "object", "in-progress work was destroyed"


def test_refuses_to_write_inside_the_source_run(run_dir, frame, tmp_path):
    _adjudicated_run(run_dir, frame)

    r = _run(run_dir, run_dir / "05_objects" / "second", "--n", "5")

    assert r.exit_code != 0
    assert "inside" in r.output.lower()


def test_refuses_when_the_grid_has_not_been_adjudicated(run_dir, frame, tmp_path):
    cells = _adjudicated_run(run_dir, frame)
    cells["truth"] = ""
    cells.to_csv(run_dir / "05_objects" / "adjudication_cells.csv", index=False)

    r = _run(run_dir, tmp_path / "zw", "--n", "10")

    assert r.exit_code != 0
    assert "adjudicated" in r.output.lower()


def test_missing_grid_is_a_clean_error_not_a_traceback(run_dir, tmp_path):
    r = _run(run_dir, tmp_path / "zw", "--n", "10")

    assert r.exit_code != 0
    assert "adjudication_cells.csv" in r.output
