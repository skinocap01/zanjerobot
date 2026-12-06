"""The survey manifest and the batch driver behind `zanjerobot batch`.

surveys.yaml is deliberately NOT runs.yaml: that one requires a clean|dirty label on
every entry (validate_runs) and drives the superseded tuning framework. Surveys carry
neutral reach ids instead, plus the per-run settings that used to live only in the
notebook's CONTROL cell.
"""
import pytest
import yaml

from zanjerobot.stages.batch import load_surveys


def _write(tmp_path, doc, *, make_sources=True):
    path = tmp_path / "surveys.yaml"
    path.write_text(yaml.safe_dump(doc))
    if make_sources:
        for s in doc.get("surveys", []):
            for rel in _listify(s.get("sources", [])):
                f = tmp_path / rel
                f.parent.mkdir(parents=True, exist_ok=True)
                f.write_bytes(b"")
    return path


def _listify(v):
    return [v] if isinstance(v, str) else list(v)


def test_load_surveys_reads_sources_and_resolves_them_against_the_manifest(tmp_path):
    doc = {"surveys": [{"id": "reach_a", "sources": ["a.sl3", "b.sl3"]}]}
    path = _write(tmp_path, doc)

    surveys = load_surveys(path)

    assert len(surveys) == 1
    assert surveys[0].id == "reach_a"
    assert [p.name for p in surveys[0].sources] == ["a.sl3", "b.sl3"]
    assert surveys[0].sources[0].is_absolute(), "paths must be resolved for the driver"


def test_load_surveys_accepts_a_bare_string_source(tmp_path):
    path = _write(tmp_path, {"surveys": [{"id": "reach_a", "sources": "solo.sl3"}]})

    surveys = load_surveys(path)

    assert [p.name for p in surveys[0].sources] == ["solo.sl3"]


def test_load_surveys_rejects_duplicate_ids(tmp_path):
    """Two entries with one id would write into the same results directory, and the
    second would silently overwrite the first."""
    path = _write(tmp_path, {"surveys": [
        {"id": "reach_a", "sources": ["a.sl3"]},
        {"id": "reach_a", "sources": ["b.sl3"]},
    ]})

    with pytest.raises(ValueError, match="duplicate"):
        load_surveys(path)


def test_load_surveys_rejects_a_missing_source_file(tmp_path):
    """Caught at parse time, before a long batch starts, rather than hours in."""
    path = _write(tmp_path, {"surveys": [{"id": "reach_a", "sources": ["gone.sl3"]}]},
                  make_sources=False)

    with pytest.raises(FileNotFoundError, match="gone.sl3"):
        load_surveys(path)


def test_load_surveys_rejects_an_id_that_is_not_a_safe_directory_name(tmp_path):
    """The id becomes a results/ subdirectory; a path separator in it would write
    outside the output root."""
    path = _write(tmp_path, {"surveys": [{"id": "../escape", "sources": ["a.sl3"]}]})

    with pytest.raises(ValueError, match="id"):
        load_surveys(path)


def test_load_surveys_carries_the_per_run_settings_the_notebook_holds(tmp_path):
    """half_width_m, bins and exclude bands live per reach — a single global value
    silently mis-frames every other run."""
    path = _write(tmp_path, {"surveys": [{
        "id": "reach_a",
        "sources": ["a.sl3"],
        "bins": ["log.BIN"],
        "half_width_m": 7.3,
        "exclude": [[0, 10], [345, "end"]],
    }]})
    (tmp_path / "log.BIN").write_bytes(b"")

    s = load_surveys(path)[0]

    assert s.half_width_m == 7.3
    assert [p.name for p in s.bins] == ["log.BIN"]
    assert s.exclude == [(0, 10), (345, "end")]


def test_load_surveys_defaults_the_optional_settings(tmp_path):
    """A minimal entry is just an id and its sources."""
    path = _write(tmp_path, {"surveys": [{"id": "reach_a", "sources": ["a.sl3"]}]})

    s = load_surveys(path)[0]

    assert s.bins == []
    assert s.exclude == []
    assert s.half_width_m is None


# ---------------------------------------------------------------------------
# run_batch: the loop over surveys
# ---------------------------------------------------------------------------

def _stub_stages(monkeypatch, calls, *, fail_on=()):
    """Replace the pipeline stages with recorders. `fail_on` ids raise."""
    import numpy as np
    import zanjerobot.stages.ingest as ingest_mod
    import zanjerobot.stages.downscan as downscan_mod
    import zanjerobot.stages.sidescan as sidescan_mod
    import zanjerobot.stages.integration as integration_mod

    def fake_ingest(sl3, out, cfg, **kw):
        from pathlib import Path
        if Path(out).name in fail_on:
            raise RuntimeError("corrupt .sl3")
        calls.append(("ingest", Path(out).name, sl3, kw.get("bin_paths")))
        return {"downscan_csv": "ds.csv", "sonar": object(), "bin_df": None,
                "metadata": {"has_sidescan": True}}

    def fake_downscan(csv, out, cfg, **kw):
        from pathlib import Path
        calls.append(("downscan", Path(out).name, kw.get("exclude_distance"),
                      kw.get("crop_distance")))
        return {"obstruction_geojson": None, "obstruction_zones": [],
                "section_verdict": None, "distance": np.array([0.0, 1.0]),
                "excluded_time_ranges": []}

    def fake_sidescan(sonar, zones, out, cfg, **kw):
        from pathlib import Path
        calls.append(("sidescan", Path(out).name, kw.get("half_width_m")))
        return {}

    monkeypatch.setattr(ingest_mod, "run_ingest", fake_ingest)
    monkeypatch.setattr(downscan_mod, "run_downscan", fake_downscan)
    monkeypatch.setattr(sidescan_mod, "run_sidescan", fake_sidescan)
    monkeypatch.setattr(integration_mod, "run_integration", lambda *a, **k: {})


def _two_surveys(tmp_path):
    doc = {"surveys": [
        {"id": "reach_a", "sources": ["a.sl3"], "bins": ["a.BIN"],
         "half_width_m": 7.3, "exclude": [[0, 10]]},
        {"id": "reach_b", "sources": ["b1.sl3", "b2.sl3"], "half_width_m": 8.5},
    ]}
    path = _write(tmp_path, doc)
    (tmp_path / "a.BIN").write_bytes(b"")
    return load_surveys(path)


def test_run_batch_gives_each_survey_its_own_run_directory(tmp_path, monkeypatch):
    from zanjerobot.config import PipelineConfig
    from zanjerobot.stages.batch import run_batch

    calls = []
    _stub_stages(monkeypatch, calls)
    surveys = _two_surveys(tmp_path)

    run_batch(surveys, tmp_path / "results", PipelineConfig())

    ingested = [c for c in calls if c[0] == "ingest"]
    assert [c[1] for c in ingested] == ["reach_a", "reach_b"]


def test_run_batch_forwards_each_surveys_own_settings(tmp_path, monkeypatch):
    """W and the excluded bands belong to the reach — a global value silently
    mis-frames every other run."""
    from zanjerobot.config import PipelineConfig
    from zanjerobot.stages.batch import run_batch

    calls = []
    _stub_stages(monkeypatch, calls)
    surveys = _two_surveys(tmp_path)

    run_batch(surveys, tmp_path / "results", PipelineConfig())

    ingest_a = next(c for c in calls if c[0] == "ingest" and c[1] == "reach_a")
    assert ingest_a[2].name == "a.sl3", "one source must arrive unwrapped"
    assert [p.name for p in ingest_a[3]] == ["a.BIN"]

    ingest_b = next(c for c in calls if c[0] == "ingest" and c[1] == "reach_b")
    assert [p.name for p in ingest_b[2]] == ["b1.sl3", "b2.sl3"], "two sources = a list"
    assert ingest_b[3] is None, "no bins configured means no bin_paths"

    down_a = next(c for c in calls if c[0] == "downscan" and c[1] == "reach_a")
    assert down_a[2] == [(0, 10)]
    side_a = next(c for c in calls if c[0] == "sidescan" and c[1] == "reach_a")
    assert side_a[2] == 7.3


def test_run_batch_keeps_going_when_one_survey_fails(tmp_path, monkeypatch):
    """A corpus-wide reprocess must not lose the other nine runs because the third
    file is corrupt."""
    from zanjerobot.config import PipelineConfig
    from zanjerobot.stages.batch import run_batch

    calls = []
    _stub_stages(monkeypatch, calls, fail_on={"reach_a"})
    surveys = _two_surveys(tmp_path)

    summary = run_batch(surveys, tmp_path / "results", PipelineConfig())

    assert [c[1] for c in calls if c[0] == "ingest"] == ["reach_b"]
    assert summary["ok"] == ["reach_b"]
    assert "reach_a" in summary["failed"]
    assert "corrupt .sl3" in summary["failed"]["reach_a"]


# ---------------------------------------------------------------------------
# concat_features: the one master table the model pulls from
# ---------------------------------------------------------------------------

import json
import pandas as pd

FEATURE_COLS = ["run", "side", "ping_start", "s_along", "mean", "class", "group"]


def _feature_csv(path, run, n=3, cols=FEATURE_COLS, meta=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame({c: ([run] * n if c in ("run", "group")
                           else ["object"] * n if c == "class"
                           else list(range(n))) for c in cols})
    df.to_csv(path, index=False)
    if meta is not None:
        (path.parent / "windows_meta.json").write_text(json.dumps(meta))
    return path


BASE_META = {"window_m": 2.0, "range_m": 2.0, "stride_frac": 1.0,
             "nadir_blank_m": 0.3, "k_shadow": 0.5, "glcm_levels": 64,
             "glcm_distance": 5}


def test_concat_features_stacks_every_runs_rows_into_one_table(tmp_path):
    from zanjerobot.stages.batch import concat_features

    a = _feature_csv(tmp_path / "a" / "features.csv", "reach_a", n=3, meta=BASE_META)
    b = _feature_csv(tmp_path / "b" / "features.csv", "reach_b", n=5, meta=BASE_META)
    out = tmp_path / "master.csv"

    concat_features([a, b], out)

    df = pd.read_csv(out)
    assert len(df) == 8
    assert sorted(df["run"].unique()) == ["reach_a", "reach_b"]
    assert list(df.columns) == FEATURE_COLS


def test_concat_features_refuses_tables_extracted_at_different_windowing(tmp_path):
    """A table mixing 50%-stride rows with 1.0-stride rows is silently wrong: the two
    describe different windows, and nothing downstream could tell them apart."""
    from zanjerobot.stages.batch import concat_features

    a = _feature_csv(tmp_path / "a" / "features.csv", "reach_a", meta=BASE_META)
    b = _feature_csv(tmp_path / "b" / "features.csv", "reach_b",
                     meta={**BASE_META, "stride_frac": 0.5})

    with pytest.raises(ValueError, match="stride_frac"):
        concat_features([a, b], tmp_path / "master.csv")


def test_concat_features_refuses_a_run_that_appears_in_two_inputs(tmp_path):
    """Double-counting a run inflates N and puts identical rows on both sides of any
    split — the contamination that already cost this corpus a retrain."""
    from zanjerobot.stages.batch import concat_features

    a = _feature_csv(tmp_path / "a" / "features.csv", "reach_a", meta=BASE_META)
    b = _feature_csv(tmp_path / "b" / "features.csv", "reach_a", meta=BASE_META)

    with pytest.raises(ValueError, match="reach_a"):
        concat_features([a, b], tmp_path / "master.csv")


def test_concat_features_refuses_a_differing_column_schema(tmp_path):
    from zanjerobot.stages.batch import concat_features

    a = _feature_csv(tmp_path / "a" / "features.csv", "reach_a", meta=BASE_META)
    b = _feature_csv(tmp_path / "b" / "features.csv", "reach_b",
                     cols=FEATURE_COLS + ["extra"], meta=BASE_META)

    with pytest.raises(ValueError, match="column"):
        concat_features([a, b], tmp_path / "master.csv")


def test_concat_features_writes_the_shared_windowing_meta_beside_the_master(tmp_path):
    """train-detector reads windows_meta.json next to --features to record the
    geometry in the model sidecar; the master table needs its own."""
    from zanjerobot.stages.batch import concat_features

    a = _feature_csv(tmp_path / "a" / "features.csv", "reach_a", meta=BASE_META)
    b = _feature_csv(tmp_path / "b" / "features.csv", "reach_b", meta=BASE_META)
    out = tmp_path / "master.csv"

    concat_features([a, b], out)

    written = json.loads((out.parent / "windows_meta.json").read_text())
    assert written["stride_frac"] == 1.0
    assert written["window_m"] == 2.0


# ---------------------------------------------------------------------------
# CLI wiring
# ---------------------------------------------------------------------------

def test_cli_batch_processes_every_survey_in_the_manifest(tmp_path, monkeypatch):
    from click.testing import CliRunner
    from zanjerobot import cli

    calls = []
    _stub_stages(monkeypatch, calls)
    _two_surveys(tmp_path)          # writes surveys.yaml + the source files

    res = CliRunner().invoke(cli.main, [
        "batch", "--surveys", str(tmp_path / "surveys.yaml"),
        "-o", str(tmp_path / "results")])

    assert res.exit_code == 0, res.output
    assert [c[1] for c in calls if c[0] == "ingest"] == ["reach_a", "reach_b"]


def test_cli_batch_reports_a_failed_survey_and_exits_nonzero(tmp_path, monkeypatch):
    """A silent zero exit would let a broken corpus run pass CI or a shell loop."""
    from click.testing import CliRunner
    from zanjerobot import cli

    calls = []
    _stub_stages(monkeypatch, calls, fail_on={"reach_a"})
    _two_surveys(tmp_path)

    res = CliRunner().invoke(cli.main, [
        "batch", "--surveys", str(tmp_path / "surveys.yaml"),
        "-o", str(tmp_path / "results")])

    assert res.exit_code != 0
    assert "reach_a" in res.output


def test_cli_concat_features_writes_the_master_table(tmp_path):
    from click.testing import CliRunner
    from zanjerobot import cli

    a = _feature_csv(tmp_path / "a" / "features.csv", "reach_a", n=3, meta=BASE_META)
    b = _feature_csv(tmp_path / "b" / "features.csv", "reach_b", n=5, meta=BASE_META)
    out = tmp_path / "master.csv"

    res = CliRunner().invoke(cli.main, ["concat-features", str(a), str(b),
                                        "--out", str(out)])

    assert res.exit_code == 0, res.output
    assert len(pd.read_csv(out)) == 8


# ---------------------------------------------------------------------------
# concat_features: duplicate GROUND across sections
# ---------------------------------------------------------------------------

def _geo_feature_csv(path, run, lats, lons, meta=BASE_META):
    """A feature table whose window centroids sit at the given coordinates."""
    path.parent.mkdir(parents=True, exist_ok=True)
    n = len(lats)
    pd.DataFrame({
        "run": [run] * n, "side": ["port"] * n, "ping_start": range(n),
        "s_along": [float(i) for i in range(n)],
        "centroid_lat": lats, "centroid_lon": lons,
        "mean": [1.0] * n, "class": ["object"] * n, "group": [run] * n,
    }).to_csv(path, index=False)
    if meta is not None:
        (path.parent / "windows_meta.json").write_text(json.dumps(meta))
    return path


def test_concat_reports_no_overlap_for_sections_on_different_water(tmp_path):
    from zanjerobot.stages.batch import concat_features

    a = _geo_feature_csv(tmp_path / "a" / "features.csv", "reach_a",
                         [33.600, 33.601], [-112.180, -112.181])
    b = _geo_feature_csv(tmp_path / "b" / "features.csv", "reach_b",
                         [33.490, 33.491], [-111.990, -111.991])

    report = concat_features([a, b], tmp_path / "master.csv")

    assert report.overlaps == []


def test_concat_reports_the_run_pair_that_covers_the_same_ground(tmp_path):
    """Two sections that meet at a portage can re-scan the same metres. Those rows
    double-count in the master table and land on both sides of a spatial split."""
    from zanjerobot.stages.batch import concat_features

    shared_lat, shared_lon = [33.6000, 33.6001], [-112.1800, -112.1801]
    a = _geo_feature_csv(tmp_path / "a" / "features.csv", "reach_a",
                         shared_lat + [33.6100], shared_lon + [-112.1900])
    b = _geo_feature_csv(tmp_path / "b" / "features.csv", "reach_b",
                         shared_lat + [33.6200], shared_lon + [-112.2000])

    report = concat_features([a, b], tmp_path / "master.csv")

    assert len(report.overlaps) == 1
    ov = report.overlaps[0]
    assert {ov["run_a"], ov["run_b"]} == {"reach_a", "reach_b"}
    assert ov["n_rows_a"] == 2 and ov["n_rows_b"] == 2, "both shared rows flagged"


def test_concat_still_writes_the_master_table_when_ground_overlaps(tmp_path):
    """Overlap is REPORTED, not refused: sections legitimately abut, and how much
    overlap is acceptable is the operator's call, not a threshold's."""
    from zanjerobot.stages.batch import concat_features

    shared_lat, shared_lon = [33.6000], [-112.1800]
    a = _geo_feature_csv(tmp_path / "a" / "features.csv", "reach_a", shared_lat, shared_lon)
    b = _geo_feature_csv(tmp_path / "b" / "features.csv", "reach_b", shared_lat, shared_lon)
    out = tmp_path / "master.csv"

    report = concat_features([a, b], out)

    assert len(pd.read_csv(out)) == 2
    assert report.path == out
    assert report.overlaps, "but it must say so"


def test_concat_without_coordinates_skips_the_overlap_check(tmp_path):
    """Older tables carry no centroid columns; that must not crash the concat."""
    from zanjerobot.stages.batch import concat_features

    a = _feature_csv(tmp_path / "a" / "features.csv", "reach_a", meta=BASE_META)
    b = _feature_csv(tmp_path / "b" / "features.csv", "reach_b", meta=BASE_META)

    report = concat_features([a, b], tmp_path / "master.csv")

    assert report.overlaps == []
    assert report.n_rows == 6      # _feature_csv writes 3 rows per run by default


def test_cli_batch_honours_no_pdf(tmp_path, monkeypatch):
    """The PDF companion of a big sidescan waterfall (73k x 2.8k px) stalls with
    Errno 60 on cloud-synced folders — it killed two surveys of an 11-survey batch.
    `process` has had --no-pdf for exactly this; batch must too."""
    from click.testing import CliRunner
    from zanjerobot import cli
    from zanjerobot.core import plotting

    monkeypatch.setattr(plotting, "SAVE_PDF", True)
    calls = []
    _stub_stages(monkeypatch, calls)
    _two_surveys(tmp_path)

    res = CliRunner().invoke(cli.main, [
        "batch", "--surveys", str(tmp_path / "surveys.yaml"),
        "-o", str(tmp_path / "results"), "--no-pdf"])

    assert res.exit_code == 0, res.output
    assert plotting.SAVE_PDF is False
