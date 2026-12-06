"""The block-vs-chain CV methods figure (zanjerobot.analysis.cv_split_figure).

Drawn from the chain layout a chain model's sidecar carries — never re-derived from a
feature table — so the figure shows the folds the model was actually trained under.

Hand layout: run 'a' 100 m long then run 'b' 50 m, 150 m of chain, 2 folds.
  chain: fold 0 = a 0-75;             fold 1 = a 75-100 + b 100-150
  block: fold 0 = a 0-50 + b 100-125; fold 1 = a 50-100 + b 125-150
"""
import json

import pytest
from click.testing import CliRunner

from zanjerobot.analysis.cv_split_figure import cv_split_figure, fold_regions

LAYOUT = {"order": ["a", "b"], "total_m": 150.0,
          "runs": {"a": {"sign": 1.0, "base": 0.0, "offset": 0.0, "length": 100.0},
                   "b": {"sign": 1.0, "base": 0.0, "offset": 100.0, "length": 50.0}}}


def _tuples(regions):
    return [(r["fold"], r["run"], r["lo"], r["hi"]) for r in regions]


def test_chain_regions_cut_the_whole_chain_into_equal_lengths():
    assert _tuples(fold_regions(LAYOUT, 2, "chain")) == [
        (0, "a", 0.0, 75.0), (1, "a", 75.0, 100.0), (1, "b", 100.0, 150.0)]


def test_block_regions_cut_each_run_on_its_own():
    assert _tuples(fold_regions(LAYOUT, 2, "block")) == [
        (0, "a", 0.0, 50.0), (1, "a", 50.0, 100.0),
        (0, "b", 100.0, 125.0), (1, "b", 125.0, 150.0)]


def test_unknown_mode_is_refused():
    with pytest.raises(ValueError, match="mode"):
        fold_regions(LAYOUT, 2, "random")


def _sidecar(tmp_path):
    path = tmp_path / "m.json"
    path.write_text(json.dumps({"cv": {
        "mode": "chained-s_along-blocks", "n_blocks": 2,
        "chain": {"chain_layout": LAYOUT, "n_blocks": 2, "fold_blocks": [0, 1]}},
        "fold_metrics": [{"fold": 0, "n_test": 10, "n_object": 3, "pr_auc": 0.5},
                         {"fold": 1, "n_test": 12, "n_object": 4, "pr_auc": 0.6}]}))
    return path


def test_figure_is_written_from_a_chain_sidecar(tmp_path):
    out = tmp_path / "fig.png"

    info = cv_split_figure(json.loads(_sidecar(tmp_path).read_text()), out)

    assert out.exists() and out.stat().st_size > 0
    assert info["runs"] == ["a", "b"] and info["n_blocks"] == 2


def test_a_sidecar_without_a_chain_layout_is_refused(tmp_path):
    with pytest.raises(ValueError, match="chain"):
        cv_split_figure({"cv": {"mode": "leave-one-group-out"}}, tmp_path / "x.png")


def test_cli_draws_the_figure_from_the_sidecar_beside_a_model_path(tmp_path):
    from zanjerobot.cli import main
    _sidecar(tmp_path)                                   # m.json; no m.joblib needed
    out = tmp_path / "fig.png"

    r = CliRunner().invoke(main, ["cv-split-figure", "--model", str(tmp_path / "m.joblib"),
                                  "--out", str(out)])

    assert r.exit_code == 0, r.output
    assert out.exists()
