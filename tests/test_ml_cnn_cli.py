"""`zanjerobot embed-windows` CLI error paths: no torch installed, missing weights file,
and a present-but-garbage weights file. See zanjerobot/ml/cnn.py for the embedding itself
and tests/test_ml_cnn.py for the torch-dependent extractor tests.
"""
import sys

import pandas as pd
import pytest
from click.testing import CliRunner

from zanjerobot.cli import main


def _min_run(tmp_path, name="r"):
    """A run dir with just enough of 05_objects/windows.csv for embed-windows to get
    as far as loading the extractor -- no sidescan imagery needed, since every error
    path this file exercises (missing torch, missing weights, bad weights) fires
    before embed_run ever reads a crop."""
    rd = tmp_path / name
    (rd / "05_objects").mkdir(parents=True)
    pd.DataFrame({"run": [name], "side": ["port"], "ping_start": [1], "ping_end": [2],
                  "samp_start": [3], "ground_range": [3.0]}).to_csv(
        rd / "05_objects" / "windows.csv", index=False)
    return rd


def test_embed_windows_without_torch_names_the_extra(tmp_path, monkeypatch):
    rd = _min_run(tmp_path)
    monkeypatch.setitem(sys.modules, "torch", None)
    monkeypatch.setitem(sys.modules, "torchvision", None)
    res = CliRunner().invoke(main, ["embed-windows", "--run-dir", str(rd)])
    assert res.exit_code != 0 and "zanjerobot[cnn]" in res.output


def test_embed_windows_missing_weights_says_never_downloaded(tmp_path):
    rd = _min_run(tmp_path)
    res = CliRunner().invoke(main, ["embed-windows", "--run-dir", str(rd),
                                    "--weights", str(tmp_path / "x.pth"),
                                    "--device", "cpu"])
    assert res.exit_code != 0 and "never" in res.output.lower()


def test_hand_model_modules_import_without_torch(monkeypatch):
    """Only embed-windows (zanjerobot.ml.cnn) needs torch (module docstrings in
    zanjerobot/ml/embeddings.py, zanjerobot/ml/detect.py, zanjerobot/ml/grid_eval.py say so) --
    training/scoring/grid-eval on existing embeddings must stay importable with torch
    unavailable."""
    monkeypatch.setitem(sys.modules, "torch", None)
    import zanjerobot.ml.embeddings, zanjerobot.ml.detect, zanjerobot.ml.grid_eval  # noqa: F401


def test_embed_windows_bad_weights_file_names_the_path(tmp_path):
    """A .pth that torch.load can read but whose weights sha256 does not match the
    expected ImageNet VGG19 file (wrong architecture, wrong weights, or corrupted)
    is refused by load_extractor's sha256 check (ValueError) before load_state_dict
    ever runs. That must become a click.ClickException naming the weights file, not
    a raw traceback."""
    torch = pytest.importorskip("torch")
    rd = _min_run(tmp_path)
    wpath = tmp_path / "garbage.pth"
    torch.save({"x": torch.zeros(1)}, wpath)
    res = CliRunner().invoke(main, ["embed-windows", "--run-dir", str(rd),
                                    "--weights", str(wpath), "--device", "cpu"])
    assert res.exit_code != 0
    assert str(wpath) in res.output
