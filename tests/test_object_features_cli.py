import json

import numpy as np
import pandas as pd
from click.testing import CliRunner
from pathlib import Path

from zanjerobot.cli import main
from tests.test_object_features import _tiny_run


def test_extract_features_cli_writes_and_is_idempotent(tmp_path):
    run, labels = _tiny_run(tmp_path, with_object=True)
    out = tmp_path / "features" / "features.csv"
    r1 = CliRunner().invoke(main, ["extract-features", "--run-dir", str(run),
                                   "--labels", str(labels), "--out", str(out)])
    assert r1.exit_code == 0, r1.output
    n1 = len(pd.read_csv(out))
    assert n1 > 0 and "class" in pd.read_csv(out).columns
    # re-running the same run replaces, does not duplicate
    r2 = CliRunner().invoke(main, ["extract-features", "--run-dir", str(run),
                                   "--labels", str(labels), "--out", str(out)])
    assert r2.exit_code == 0
    assert len(pd.read_csv(out)) == n1


def test_extract_features_cli_missing_sidescan_pings_exits_cleanly(tmp_path):
    """Missing sidescan_pings.npz should exit non-zero with clean error, no traceback."""
    run, labels = _tiny_run(tmp_path, with_object=True)
    out = tmp_path / "features" / "features.csv"
    # Delete the sidescan_pings.npz file to simulate missing sidecar
    npz_path = run / "03_sidescan" / "sidescan_pings.npz"
    assert npz_path.exists(), f"Expected {npz_path} to exist after _tiny_run"
    npz_path.unlink()
    # Invoke CLI on run without the npz file
    r = CliRunner().invoke(main, ["extract-features", "--run-dir", str(run),
                                  "--labels", str(labels), "--out", str(out)])
    # Should exit non-zero with a clean error message
    assert r.exit_code != 0, f"Expected non-zero exit code, got {r.exit_code}. Output: {r.output}"
    # Should NOT contain a Python traceback
    assert "Traceback" not in r.output, f"Output should not contain traceback: {r.output}"
    # Error message should mention the missing file
    assert "sidescan_pings.npz" in r.output, f"Error should mention sidescan_pings.npz: {r.output}"


def test_extract_features_cli_all_windows_emits_unlabeled_rows(tmp_path):
    run, labels = _tiny_run(tmp_path, with_object=True)
    out = tmp_path / "05_objects" / "windows.csv"
    r = CliRunner().invoke(main, ["extract-features", "--run-dir", str(run),
                                  "--labels", str(labels), "--all-windows",
                                  "--out", str(out)])
    assert r.exit_code == 0, r.output
    df = pd.read_csv(out, keep_default_na=False)
    assert (df["class"] == "").any(), "expected unlabeled windows"
    assert (df["class"] == "object").any(), "labeled windows must survive too"


def test_extract_features_cli_all_windows_without_out_is_refused(tmp_path):
    """I1: --all-windows with no explicit --out must NOT fall back to the
    features/features.csv default -- that default is the labeled training corpus,
    and the (much larger) --all-windows scoring table would silently overwrite it.
    This must be a clean ClickException naming --out and --all-windows, not a
    completed run that clobbered the corpus."""
    run, labels = _tiny_run(tmp_path, with_object=True)
    r = CliRunner().invoke(main, ["extract-features", "--run-dir", str(run),
                                  "--labels", str(labels), "--all-windows"])
    assert r.exit_code != 0
    assert "Traceback" not in r.output
    assert "--out" in r.output and "--all-windows" in r.output


def test_extract_features_cli_without_centerline_refuses_the_default_corpus(tmp_path, monkeypatch):
    """No centerline -> n_signed/s_along are NaN, and such rows are unusable
    downstream: spatial-block CV splits on s_along and artifact_filter thresholds
    |n_signed|. Worse, they enter the corpus under their own `group`, which flips
    make_splitter from s_along-blocks to leave-one-group-out and kills training with
    a misleading error. (This is how 70 fixture rows reached the real corpus on
    2026-08-13.) Writing them into the labeled training corpus must be a clean
    refusal, not a completed write."""
    run, labels = _tiny_run(tmp_path, with_object=True)
    cwd = tmp_path / "workdir"
    cwd.mkdir()
    monkeypatch.chdir(cwd)
    r = CliRunner().invoke(main, ["extract-features", "--run-dir", str(run),
                                  "--labels", str(labels)])
    assert r.exit_code != 0, r.output
    assert "Traceback" not in r.output
    assert "centerline" in r.output and "--out" in r.output
    assert not (cwd / "features" / "features.csv").exists(), \
        "the corpus must not be written at all"


def test_extract_features_cli_without_centerline_refuses_explicit_corpus_path(tmp_path, monkeypatch):
    """The refusal is about the DESTINATION, not about whether --out was typed:
    naming the corpus explicitly must not be an escape hatch from it."""
    run, labels = _tiny_run(tmp_path, with_object=True)
    cwd = tmp_path / "workdir"
    cwd.mkdir()
    monkeypatch.chdir(cwd)
    r = CliRunner().invoke(main, ["extract-features", "--run-dir", str(run),
                                  "--labels", str(labels),
                                  "--out", "features/features.csv"])
    assert r.exit_code != 0, r.output
    assert "centerline" in r.output
    assert not (cwd / "features" / "features.csv").exists()


def test_extract_features_cli_without_centerline_refuses_framed_corpus_by_content(tmp_path, monkeypatch):
    """The corpus guard must key on CONTENT, not only on the default path. Both sides
    of the path comparison resolve against the CWD, so from any other working
    directory an --out pointing at the real corpus misses it — the exact
    re-contamination chain the guard exists to stop. A destination that already
    holds framed rows (finite n_signed) IS a training corpus wherever it lives,
    and a frameless write would REPLACE this run's good rows with unusable ones."""
    from zanjerobot.core.object_features import write_feature_rows
    run, labels = _tiny_run(tmp_path, with_object=True)
    corpus = tmp_path / "elsewhere" / "features" / "features.csv"
    corpus.parent.mkdir(parents=True)
    # one framed row for the SAME run id ('r1') — the row a frameless write would destroy
    write_feature_rows([{"run": "r1", "side": "port", "class": "object", "group": "r1",
                         "n_signed": "1.25", "s_along": "3.0"}], corpus, "r1")
    cwd = tmp_path / "workdir"
    cwd.mkdir()
    monkeypatch.chdir(cwd)          # NOT the corpus's directory: the path key misses
    r = CliRunner().invoke(main, ["extract-features", "--run-dir", str(run),
                                  "--labels", str(labels), "--out", str(corpus)])
    assert r.exit_code != 0, r.output
    assert "Traceback" not in r.output
    assert "centerline" in r.output
    df = pd.read_csv(corpus, keep_default_na=False)
    assert len(df) == 1 and df.loc[0, "class"] == "object", \
        "the framed corpus row must survive untouched"


def test_extract_features_cli_without_centerline_allows_a_non_corpus_out(tmp_path, monkeypatch):
    """The escape hatch is writing SOMEWHERE ELSE. A frameless scratch/scoring table
    is legitimate; only the labeled training corpus is protected."""
    run, labels = _tiny_run(tmp_path, with_object=True)
    cwd = tmp_path / "workdir"
    cwd.mkdir()
    monkeypatch.chdir(cwd)
    out = tmp_path / "scratch" / "features.csv"
    r = CliRunner().invoke(main, ["extract-features", "--run-dir", str(run),
                                  "--labels", str(labels), "--out", str(out)])
    assert r.exit_code == 0, r.output
    assert out.exists()


def test_extract_features_cli_writes_windowing_meta_sidecar(tmp_path):
    """I2: extract-features must persist the windowing parameters it used, next to
    --out, so a model trained against this table (or a run scored against it) can
    later detect a geometry mismatch."""
    run, labels = _tiny_run(tmp_path, with_object=True)
    out = tmp_path / "features" / "features.csv"
    r = CliRunner().invoke(main, ["extract-features", "--run-dir", str(run),
                                  "--labels", str(labels), "--out", str(out),
                                  "--window-m", "1.5"])
    assert r.exit_code == 0, r.output
    meta_path = out.parent / "windows_meta.json"
    assert meta_path.exists()
    meta = json.loads(meta_path.read_text())
    assert meta["window_m"] == 1.5
    assert meta["nadir_blank_m"] == 0.3           # the CLI's un-configured default
    assert set(meta) == {"window_m", "range_m", "stride_frac", "nadir_blank_m",
                         "k_shadow", "glcm_levels", "glcm_distance"}


def _config_pointing_at(tmp_path, poly_lat, poly_lon, half_width_m=8.5):
    """A config whose canal_centerline_geojson is a DIFFERENT reach's trace."""
    import yaml
    gj = tmp_path / "elsewhere.geojson"
    gj.write_text(json.dumps({"type": "FeatureCollection", "features": [{
        "type": "Feature", "properties": {}, "geometry": {
            "type": "LineString",
            "coordinates": [[float(o), float(a)] for a, o in zip(poly_lat, poly_lon)]}}]}))
    cfg = tmp_path / "cfg.yaml"
    cfg.write_text(yaml.safe_dump({"sidescan": {
        "canal_trim_enabled": True,
        "canal_centerline_geojson": str(gj),
        "canal_trim_half_width_m": half_width_m}}))
    return cfg


def test_extract_features_frames_from_the_run_not_the_global_config(tmp_path):
    """canal_centerline_geojson is ONE global path applied to every run. Framing a
    run against another reach's centerline silently yields garbage n_signed/s_along
    (and then artifact_filter cuts on that garbage). The run's own trim wins."""
    from zanjerobot.core.canal_trim import save_canal_trim_meta
    run, labels = _tiny_run(tmp_path, with_object=True)
    # the run's own traced line: straight down its track (lon -112.0, lat ~33.0)
    save_canal_trim_meta(run / "03_sidescan", [33.0, 33.0001], [-112.0, -112.0], 8.5)
    # the config points a whole degree of longitude away (~93 km)
    cfg = _config_pointing_at(tmp_path, [33.0, 33.0001], [-111.0, -111.0])

    out = tmp_path / "05_objects" / "windows.csv"
    r = CliRunner().invoke(main, ["extract-features", "--run-dir", str(run),
                                  "--labels", str(labels), "--config", str(cfg),
                                  "--out", str(out)])
    assert r.exit_code == 0, r.output
    n = pd.read_csv(out)["n_signed"].abs()
    assert n.notna().all(), "frame must resolve, not fall through to NaN"
    assert n.max() < 1000, (
        f"n_signed up to {n.max():.0f} m -- framed against the CONFIG's distant "
        f"centerline instead of the run's own trim")
