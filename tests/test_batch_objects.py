"""The OBJECTS step inside `zanjerobot batch`: build the scoring window table
(extract-features --all-windows) and embed it (embed-windows), for every survey with
sidescan AND a traced canal trim. Mesa has no traced centerline and is never used for
sidescan detection (skip, not fail). Entirely synthetic/monkeypatched -- no real data,
no network, no torch required.
"""
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from zanjerobot.stages import objects as obj


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

def _trim_spec(run_dir, half_width_m=8.5):
    """Write a run's own 03_sidescan/canal_trim.json -- a traced trim."""
    d = Path(run_dir) / "03_sidescan"
    d.mkdir(parents=True, exist_ok=True)
    spec = {"centerline_lat": [33.600, 33.610], "centerline_lon": [-112.180, -112.190],
            "half_width_m": half_width_m}
    (d / "canal_trim.json").write_text(json.dumps(spec))
    return spec


def _labels_file(tmp_path, name="labels.geojson"):
    path = tmp_path / name
    path.write_text(json.dumps({"type": "FeatureCollection", "features": []}))
    return path


def _cfg(nadir_blank_m=0.3):
    return SimpleNamespace(sidescan=SimpleNamespace(nadir_blank_m=nadir_blank_m))


# ---------------------------------------------------------------------------
# build_scoring_windows
# ---------------------------------------------------------------------------

def test_build_scoring_windows_frames_from_the_runs_own_trim_and_default_geometry(
        tmp_path, monkeypatch):
    from zanjerobot.core import object_features
    from zanjerobot.core.canal_frame import CenterlineFrame

    run_dir = tmp_path / "results" / "run_a"
    spec = _trim_spec(run_dir, half_width_m=7.3)
    labels = _labels_file(tmp_path)

    captured = {}

    def fake_extract(rd, lp, *, frame=None, all_windows=False, **kw):
        captured["run_dir"] = Path(rd)
        captured["labels_path"] = lp
        captured["frame"] = frame
        captured["all_windows"] = all_windows
        captured["kw"] = kw
        return [{"run": Path(rd).name, "side": "port", "ping_start": 0, "ping_end": 4,
                 "samp_start": 0, "samp_end": 10, "centroid_lat": 33.6,
                 "centroid_lon": -112.18, "s_along": 0.0, "depth": 1.0,
                 "ground_range": 2.0, "n_signed": 0.0, "class": "", "group": ""}]

    monkeypatch.setattr(object_features, "extract_features", fake_extract)

    out = obj.build_scoring_windows(run_dir, labels, _cfg(nadir_blank_m=0.3))

    assert out == run_dir / "05_objects" / "windows.csv"
    assert out.exists()
    assert captured["run_dir"] == run_dir
    assert captured["labels_path"] == labels
    assert captured["all_windows"] is True
    assert captured["kw"]["nadir_blank_m"] == pytest.approx(0.3)
    for k, v in obj.DEFAULT_WINDOWING.items():
        assert captured["kw"][k] == pytest.approx(v), k
    # frame built from the RUN's OWN trim centerline, not some other reach's
    frame = captured["frame"]
    assert isinstance(frame, CenterlineFrame)
    assert frame.lat0 == pytest.approx(float(np.mean(spec["centerline_lat"])))
    assert frame.lon0 == pytest.approx(float(np.mean(spec["centerline_lon"])))
    # windowing provenance written beside windows.csv
    meta = json.loads((run_dir / "05_objects" / "windows_meta.json").read_text())
    assert meta["nadir_blank_m"] == pytest.approx(0.3)
    for k, v in obj.DEFAULT_WINDOWING.items():
        assert meta[k] == pytest.approx(v), k


def test_build_scoring_windows_raises_a_clear_error_with_no_trim(tmp_path):
    run_dir = tmp_path / "results" / "mesa_run"
    run_dir.mkdir(parents=True)
    labels = _labels_file(tmp_path)

    with pytest.raises(ValueError, match="no traced canal trim"):
        obj.build_scoring_windows(run_dir, labels, _cfg())


# ---------------------------------------------------------------------------
# ensure_embeddings
# ---------------------------------------------------------------------------

def test_ensure_embeddings_up_to_date_does_not_call_embed_run(tmp_path, monkeypatch):
    from zanjerobot.ml import cnn, embeddings

    run_dir = tmp_path / "results" / "run_a"
    (run_dir / "05_objects").mkdir(parents=True)

    monkeypatch.setattr(embeddings, "load_run_embeddings",
                        lambda rd: ("idx", "emb", {"complete": True}))
    called = []
    monkeypatch.setattr(cnn, "embed_run", lambda *a, **k: called.append((a, k)))

    status = obj.ensure_embeddings(run_dir)

    assert status == "up-to-date"
    assert called == []


def test_ensure_embeddings_skipped_no_torch_warns_and_names_the_extra(
        tmp_path, monkeypatch, caplog):
    """The no-torch branch must emit a real WARNING-level record (not an INFO
    record whose text merely says "WARNING"), so anything filtering/alerting on
    log level actually sees it -- in addition to the message still reaching the
    injected `log` callable, which callers (and this test) read text back through."""
    import logging as _logging
    from zanjerobot.ml import cnn, embeddings

    run_dir = tmp_path / "results" / "run_a"
    (run_dir / "05_objects").mkdir(parents=True)

    def fail_load(rd):
        raise embeddings.EmbeddingError("no embeddings yet")

    def fail_torch():
        raise ImportError("embed-windows needs PyTorch: pip install 'zanjerobot[cnn]'")

    monkeypatch.setattr(embeddings, "load_run_embeddings", fail_load)
    monkeypatch.setattr(cnn, "_torch", fail_torch)
    called = []
    monkeypatch.setattr(cnn, "embed_run", lambda *a, **k: called.append(1))

    logs = []
    with caplog.at_level(_logging.WARNING, logger="zanjerobot.stages.objects"):
        status = obj.ensure_embeddings(run_dir, log=logs.append)

    assert status == "skipped-no-torch"
    assert called == []
    assert any("pip install" in m and "zanjerobot[cnn]" in m for m in logs)
    # a real WARNING-level record, not an INFO record whose text merely says "WARNING"
    warnings = [r for r in caplog.records if r.levelno == _logging.WARNING]
    assert any("pip install" in r.message and "zanjerobot[cnn]" in r.message
              for r in warnings), caplog.text


def test_ensure_embeddings_embeds_when_stale_and_torch_available(tmp_path, monkeypatch):
    from zanjerobot.ml import cnn, embeddings

    run_dir = tmp_path / "results" / "run_a"
    (run_dir / "05_objects").mkdir(parents=True)

    def fail_load(rd):
        raise embeddings.EmbeddingError("stale")

    monkeypatch.setattr(embeddings, "load_run_embeddings", fail_load)
    monkeypatch.setattr(cnn, "_torch", lambda: object())
    called = []

    def fake_embed_run(rd, **kw):
        called.append(Path(rd))
        return 42

    monkeypatch.setattr(cnn, "embed_run", fake_embed_run)

    status = obj.ensure_embeddings(run_dir)

    assert status == "embedded"
    assert called == [run_dir]


# ---------------------------------------------------------------------------
# run_objects_step
# ---------------------------------------------------------------------------

def test_run_objects_step_skips_a_survey_with_no_trim(tmp_path):
    """No trim -> skip, even when the labels file exists."""
    run_dir = tmp_path / "results" / "mesa_run"
    run_dir.mkdir(parents=True)
    labels = _labels_file(tmp_path)

    result = obj.run_objects_step(run_dir, object(), labels_path=labels)

    assert result == {"status": "skipped-no-trim"}
    assert not (run_dir / "05_objects" / "windows.csv").exists()


def test_run_objects_step_skips_a_no_trim_survey_even_when_labels_is_missing(tmp_path):
    """The trim check must run BEFORE the labels check: Mesa (no trim) must skip
    cleanly regardless of whether objects.windows_labels resolves to anything --
    it never reaches build_scoring_windows, so it never needs the label store."""
    run_dir = tmp_path / "results" / "mesa_run"
    run_dir.mkdir(parents=True)
    missing_labels = tmp_path / "does_not_exist.geojson"
    assert not missing_labels.exists()

    result = obj.run_objects_step(run_dir, object(), labels_path=missing_labels)

    assert result == {"status": "skipped-no-trim"}


def test_run_objects_step_raises_naming_the_config_key_when_trim_present_but_labels_missing(
        tmp_path):
    """A survey that DOES have a trim genuinely needs the label store -- unlike the
    no-trim case, this must raise, naming objects.windows_labels."""
    run_dir = tmp_path / "results" / "run_a"
    _trim_spec(run_dir)
    missing_labels = tmp_path / "does_not_exist.geojson"

    with pytest.raises(FileNotFoundError, match="objects.windows_labels"):
        obj.run_objects_step(run_dir, object(), labels_path=missing_labels)


def test_run_objects_step_with_a_trim_builds_then_embeds(tmp_path, monkeypatch):
    run_dir = tmp_path / "results" / "run_a"
    _trim_spec(run_dir)
    labels = _labels_file(tmp_path)
    cfg = object()
    calls = []

    def fake_build(rd, lp, config, *, log=print):
        calls.append(("build", Path(rd), lp, config))
        out = Path(rd) / "05_objects" / "windows.csv"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text("run\n")
        return out

    def fake_ensure(rd, *, log=print):
        calls.append(("ensure", Path(rd)))
        return "embedded"

    monkeypatch.setattr(obj, "build_scoring_windows", fake_build)
    monkeypatch.setattr(obj, "ensure_embeddings", fake_ensure)

    result = obj.run_objects_step(run_dir, cfg, labels_path=labels)

    assert [c[0] for c in calls] == ["build", "ensure"]
    assert calls[0][1:] == (run_dir, labels, cfg)
    assert calls[1][1] == run_dir
    assert result == {"status": "ok",
                      "windows": run_dir / "05_objects" / "windows.csv",
                      "embeddings": "embedded"}


# ---------------------------------------------------------------------------
# run_batch wiring (zanjerobot/stages/batch.py)
# ---------------------------------------------------------------------------

def _stub_stages(monkeypatch, calls, *, fail_on=()):
    """Replace the pipeline stages with recorders -- mirrors test_batch.py's helper,
    kept local so this file has no cross-file test import."""
    import zanjerobot.stages.downscan as downscan_mod
    import zanjerobot.stages.ingest as ingest_mod
    import zanjerobot.stages.integration as integration_mod
    import zanjerobot.stages.sidescan as sidescan_mod

    def fake_ingest(sl3, out, cfg, **kw):
        if Path(out).name in fail_on:
            raise RuntimeError("corrupt .sl3")
        calls.append(("ingest", Path(out).name))
        return {"downscan_csv": "ds.csv", "sonar": object(), "bin_df": None,
                "metadata": {"has_sidescan": True}}

    def fake_downscan(csv, out, cfg, **kw):
        calls.append(("downscan", Path(out).name))
        return {"obstruction_geojson": None, "obstruction_zones": [],
                "section_verdict": None, "excluded_time_ranges": []}

    def fake_sidescan(sonar, zones, out, cfg, **kw):
        calls.append(("sidescan", Path(out).name))
        return {}

    monkeypatch.setattr(ingest_mod, "run_ingest", fake_ingest)
    monkeypatch.setattr(downscan_mod, "run_downscan", fake_downscan)
    monkeypatch.setattr(sidescan_mod, "run_sidescan", fake_sidescan)
    monkeypatch.setattr(integration_mod, "run_integration", lambda *a, **k: {})


def _stub_objects_step(monkeypatch, calls):
    import zanjerobot.stages.objects as objects_mod

    def fake(run_dir, config, *, labels_path, log=print):
        calls.append(("objects", Path(run_dir).name, str(labels_path)))
        return {"status": "ok", "windows": Path(run_dir) / "05_objects" / "windows.csv",
                "embeddings": "embedded"}

    monkeypatch.setattr(objects_mod, "run_objects_step", fake)


def _survey(tmp_path, sid="reach_a"):
    from zanjerobot.stages.batch import Survey
    src = tmp_path / f"{sid}.sl3"
    src.write_bytes(b"")
    return Survey(id=sid, sources=[src])


def _cfg_with_labels(tmp_path):
    from zanjerobot.config import PipelineConfig
    cfg = PipelineConfig()
    cfg.objects.windows_labels = str(_labels_file(tmp_path, "zw.geojson"))
    return cfg


def test_run_batch_runs_the_objects_step_for_every_sidescan_survey_with_default_on(
        tmp_path, monkeypatch):
    from zanjerobot.stages.batch import run_batch

    calls = []
    _stub_stages(monkeypatch, calls)
    _stub_objects_step(monkeypatch, calls)
    surveys = [_survey(tmp_path, "reach_a"), _survey(tmp_path, "reach_b")]
    cfg = _cfg_with_labels(tmp_path)

    summary = run_batch(surveys, tmp_path / "results", cfg)

    assert summary["ok"] == ["reach_a", "reach_b"]
    assert [c[1] for c in calls if c[0] == "objects"] == ["reach_a", "reach_b"]


def test_run_batch_objects_false_never_calls_the_step(tmp_path, monkeypatch):
    from zanjerobot.stages.batch import run_batch

    calls = []
    _stub_stages(monkeypatch, calls)
    _stub_objects_step(monkeypatch, calls)
    surveys = [_survey(tmp_path)]
    cfg = _cfg_with_labels(tmp_path)

    summary = run_batch(surveys, tmp_path / "results", cfg, objects=False)

    assert summary["ok"] == ["reach_a"]
    assert [c for c in calls if c[0] == "objects"] == []


def test_run_batch_objects_true_but_no_sidescan_never_calls_the_step(tmp_path, monkeypatch):
    """no_sidescan=True leaves ss=None; the objects step needs sidescan output."""
    from zanjerobot.stages.batch import run_batch

    calls = []
    _stub_stages(monkeypatch, calls)
    _stub_objects_step(monkeypatch, calls)
    surveys = [_survey(tmp_path)]
    cfg = _cfg_with_labels(tmp_path)

    summary = run_batch(surveys, tmp_path / "results", cfg, objects=True, no_sidescan=True)

    assert summary["ok"] == ["reach_a"]
    assert [c for c in calls if c[0] == "objects"] == []
    assert [c for c in calls if c[0] == "sidescan"] == []


def test_run_batch_fails_the_survey_when_windows_labels_is_missing(tmp_path, monkeypatch):
    """A survey WITH a traced trim genuinely needs the label store -- a missing one
    must fail the survey, naming objects.windows_labels."""
    from zanjerobot.config import PipelineConfig
    from zanjerobot.stages.batch import run_batch

    calls = []
    _stub_stages(monkeypatch, calls)
    surveys = [_survey(tmp_path)]
    _trim_spec(tmp_path / "results" / "reach_a")
    cfg = PipelineConfig()
    cfg.objects.windows_labels = str(tmp_path / "does_not_exist.geojson")

    summary = run_batch(surveys, tmp_path / "results", cfg, objects=True)

    assert summary["ok"] == []
    assert "reach_a" in summary["failed"]
    assert "objects.windows_labels" in summary["failed"]["reach_a"]


def test_run_batch_skips_no_trim_survey_even_when_windows_labels_is_missing(
        tmp_path, monkeypatch):
    """Ruling (fix round 1): the label-store check must not fire before the
    no-trim skip. A survey with NO traced trim (every Mesa run) must succeed --
    "skipped-no-trim" -- even when objects.windows_labels resolves to nothing,
    because it never reaches the point where the label store would be used.
    Exercises the REAL run_objects_step (not stubbed) through run_batch end to end."""
    from zanjerobot.config import PipelineConfig
    from zanjerobot.stages.batch import run_batch

    calls = []
    _stub_stages(monkeypatch, calls)
    surveys = [_survey(tmp_path)]          # no _trim_spec written -> no trim
    cfg = PipelineConfig()
    cfg.objects.windows_labels = str(tmp_path / "does_not_exist.geojson")

    summary = run_batch(surveys, tmp_path / "results", cfg, objects=True)

    assert summary["failed"] == {}
    assert summary["ok"] == ["reach_a"]


def test_run_batch_objects_result_is_in_run_ones_return_dict(tmp_path, monkeypatch):
    """_run_one's return dict carries the step's result under "objects" -- checked
    directly rather than through run_batch, which only records ok/failed/run_dirs."""
    from zanjerobot.stages.batch import _run_one

    calls = []
    _stub_stages(monkeypatch, calls)
    _stub_objects_step(monkeypatch, calls)
    survey = _survey(tmp_path)
    cfg = _cfg_with_labels(tmp_path)
    run_dir = tmp_path / "results" / "reach_a"

    result = _run_one(survey, run_dir, cfg)

    assert result["objects"] == {"status": "ok",
                                 "windows": run_dir / "05_objects" / "windows.csv",
                                 "embeddings": "embedded"}


def test_run_one_objects_false_carries_none_in_the_return_dict(tmp_path, monkeypatch):
    from zanjerobot.stages.batch import _run_one

    calls = []
    _stub_stages(monkeypatch, calls)
    _stub_objects_step(monkeypatch, calls)
    survey = _survey(tmp_path)
    cfg = _cfg_with_labels(tmp_path)
    run_dir = tmp_path / "results" / "reach_a"

    result = _run_one(survey, run_dir, cfg, objects=False)

    assert result["objects"] is None


# ---------------------------------------------------------------------------
# CLI wiring
# ---------------------------------------------------------------------------

def test_cli_batch_help_lists_no_objects():
    from click.testing import CliRunner
    from zanjerobot import cli

    res = CliRunner().invoke(cli.main, ["batch", "--help"])

    assert res.exit_code == 0, res.output
    assert "--no-objects" in res.output


def test_cli_batch_no_objects_flag_is_forwarded_to_run_batch(tmp_path, monkeypatch):
    from click.testing import CliRunner
    from zanjerobot import cli

    calls = []
    _stub_stages(monkeypatch, calls)
    _stub_objects_step(monkeypatch, calls)
    _survey(tmp_path)
    (tmp_path / "surveys.yaml").write_text(
        "surveys:\n  - id: reach_a\n    sources: [reach_a.sl3]\n")

    res = CliRunner().invoke(cli.main, [
        "batch", "--surveys", str(tmp_path / "surveys.yaml"),
        "-o", str(tmp_path / "results"), "--no-objects"])

    assert res.exit_code == 0, res.output
    assert [c for c in calls if c[0] == "objects"] == []


def test_cli_extract_features_option_defaults_equal_the_shared_constant():
    from zanjerobot import cli

    cmd = cli.main.commands["extract-features"]
    by_name = {p.name: p for p in cmd.params}
    name_map = {"window_m": "window_m", "range_m": "range_m",
                "stride_frac": "stride_frac", "k_shadow": "k_shadow",
                "glcm_levels": "glcm_levels", "glcm_distance": "glcm_distance"}
    for opt_name, const_key in name_map.items():
        assert by_name[opt_name].default == obj.DEFAULT_WINDOWING[const_key], opt_name
