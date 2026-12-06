import json
from pathlib import Path

import numpy as np
from click.testing import CliRunner
from zanjerobot import cli
from zanjerobot.core.canal_frame import CenterlineFrame
from zanjerobot.core.labels import ingest_labels, IngestReport


def _poly(coords):
    """A GeoJSON Polygon feature from a list of [lon, lat] rings' outer ring."""
    return {"type": "Feature", "geometry": {"type": "Polygon", "coordinates": [coords]},
            "properties": {}}


def _export(tmp_path, features, name="export.geojson"):
    p = tmp_path / name
    p.write_text(json.dumps({"type": "FeatureCollection", "features": features}))
    return str(p)


def _straight_frame(lon_c=-111.90, lat_a=33.40, lat_b=33.41, npts=50):
    lat = np.linspace(lat_a, lat_b, npts)
    lon = np.full(npts, lon_c)
    return CenterlineFrame(lat, lon, float(lat.mean()), lon_c)


def _box_around(lon_c, lat_c, half_deg=0.0002):
    return [[lon_c - half_deg, lat_c - half_deg], [lon_c - half_deg, lat_c + half_deg],
            [lon_c + half_deg, lat_c + half_deg], [lon_c + half_deg, lat_c - half_deg],
            [lon_c - half_deg, lat_c - half_deg]]


def test_stamps_class_group_source_and_timestamp(tmp_path):
    box = [[-111.90, 33.40], [-111.90, 33.41], [-111.89, 33.41], [-111.89, 33.40], [-111.90, 33.40]]
    export = _export(tmp_path, [_poly(box)])
    store = tmp_path / "labels" / "labels.geojson"
    rep = ingest_labels(export, "object", "run07", str(store), annotator="tester", source_file="object.geojson")
    assert isinstance(rep, IngestReport)
    assert rep.added == 1 and rep.skipped_non_polygon == 0
    fc = json.loads(store.read_text())
    props = fc["features"][0]["properties"]
    assert props["class"] == "object"
    assert props["group"] == "run07"
    assert props["source_file"] == "object.geojson"
    assert props["ingested_at"].endswith("Z") and "T" in props["ingested_at"]


def test_skips_non_polygon_features(tmp_path):
    box = [[-111.90, 33.40], [-111.90, 33.41], [-111.89, 33.41], [-111.90, 33.40]]
    line = {"type": "Feature", "geometry": {"type": "LineString",
            "coordinates": [[-111.9, 33.4], [-111.9, 33.41]]}, "properties": {}}
    point = {"type": "Feature", "geometry": {"type": "Point",
             "coordinates": [-111.9, 33.4]}, "properties": {}}
    export = _export(tmp_path, [_poly(box), line, point])
    store = tmp_path / "labels.geojson"
    rep = ingest_labels(export, "background", "run07", str(store), annotator="tester")
    assert rep.added == 1
    assert rep.skipped_non_polygon == 2
    fc = json.loads(store.read_text())
    assert len(fc["features"]) == 1


def test_appends_to_existing_store_and_creates_parent_dir(tmp_path):
    box1 = [[-111.90, 33.40], [-111.90, 33.41], [-111.89, 33.41], [-111.90, 33.40]]
    box2 = [[-111.80, 33.50], [-111.80, 33.51], [-111.79, 33.51], [-111.80, 33.50]]
    store = tmp_path / "nested" / "labels.geojson"
    ingest_labels(_export(tmp_path, [_poly(box1)], "a.geojson"), "object", "run07", str(store), annotator="tester")
    ingest_labels(_export(tmp_path, [_poly(box2)], "b.geojson"), "background", "run07", str(store), annotator="tester")
    fc = json.loads(store.read_text())
    assert len(fc["features"]) == 2  # prior feature preserved


def test_export_with_no_polygons_adds_nothing(tmp_path):
    line = {"type": "Feature", "geometry": {"type": "LineString",
            "coordinates": [[-111.9, 33.4], [-111.9, 33.41]]}, "properties": {}}
    store = tmp_path / "labels.geojson"
    rep = ingest_labels(_export(tmp_path, [line]), "object", "run07", str(store), annotator="tester")
    assert rep.added == 0 and rep.skipped_non_polygon == 1
    assert json.loads(store.read_text())["features"] == []


def test_reingesting_same_file_is_idempotent(tmp_path):
    box = [[-111.90, 33.40], [-111.90, 33.41], [-111.89, 33.41], [-111.90, 33.40]]
    export = _export(tmp_path, [_poly(box)])
    store = tmp_path / "labels.geojson"
    ingest_labels(export, "object", "run07", str(store), annotator="tester")
    rep2 = ingest_labels(export, "object", "run07", str(store), annotator="tester")
    assert rep2.added == 0
    assert rep2.skipped_duplicate == 1
    assert len(json.loads(store.read_text())["features"]) == 1


def test_same_geometry_different_class_is_flagged_conflict(tmp_path):
    # Same area tagged as a DIFFERENT class is a contradictory label (the folium
    # Export-all trap). Flag it and skip it — do NOT store the conflicting one.
    box = [[-111.90, 33.40], [-111.90, 33.41], [-111.89, 33.41], [-111.90, 33.40]]
    store = tmp_path / "labels.geojson"
    ingest_labels(_export(tmp_path, [_poly(box)], "d.geojson"), "object", "run07", str(store), annotator="tester")
    rep = ingest_labels(_export(tmp_path, [_poly(box)], "c.geojson"), "background", "run07", str(store), annotator="tester")
    assert rep.added == 0 and rep.conflicting_class_skipped == 1
    fc = json.loads(store.read_text())
    assert len(fc["features"]) == 1                                 # conflicting label NOT stored
    assert fc["features"][0]["properties"]["class"] == "object"     # original kept


def test_group_classes_reports_coverage(tmp_path):
    box1 = [[-111.90, 33.40], [-111.90, 33.41], [-111.89, 33.41], [-111.90, 33.40]]
    box2 = [[-111.80, 33.50], [-111.80, 33.51], [-111.79, 33.51], [-111.80, 33.50]]
    store = tmp_path / "labels.geojson"
    rep1 = ingest_labels(_export(tmp_path, [_poly(box1)], "d.geojson"), "object", "run07", str(store), annotator="tester")
    assert rep1.group_classes == {"object"}          # one class so far
    rep2 = ingest_labels(_export(tmp_path, [_poly(box2)], "c.geojson"), "background", "run07", str(store), annotator="tester")
    assert rep2.group_classes == {"object", "background"}  # both now present


def test_group_classes_is_scoped_to_the_group(tmp_path):
    box1 = [[-111.90, 33.40], [-111.90, 33.41], [-111.89, 33.41], [-111.90, 33.40]]
    box2 = [[-111.80, 33.50], [-111.80, 33.51], [-111.79, 33.51], [-111.80, 33.50]]
    store = tmp_path / "labels.geojson"
    ingest_labels(_export(tmp_path, [_poly(box1)], "d.geojson"), "object", "runA", str(store), annotator="tester")
    rep = ingest_labels(_export(tmp_path, [_poly(box2)], "c.geojson"), "background", "runB", str(store), annotator="tester")
    assert rep.group_classes == {"background"}  # runB only, not runA's object


def test_outside_canal_polygon_warns_but_is_stored(tmp_path):
    frame = _straight_frame()  # centerline runs N-S along lon -111.90
    # centroid ~40 m east of the centerline (0.0004 deg lon ~ 37 m) → |n| >> W=6
    box = _box_around(-111.8996, 33.405)
    store = tmp_path / "labels.geojson"
    rep = ingest_labels(_export(tmp_path, [_poly(box)]), "object", "run07", str(store), annotator="tester",
                        frame=frame, half_width_m=6.0)
    assert rep.added == 1                 # still stored
    assert rep.outside_canal_warned == 1
    assert len(json.loads(store.read_text())["features"]) == 1


def test_inside_canal_polygon_does_not_warn(tmp_path):
    frame = _straight_frame()
    box = _box_around(-111.90, 33.405)    # centroid on the centerline → |n| ~ 0
    store = tmp_path / "labels.geojson"
    rep = ingest_labels(_export(tmp_path, [_poly(box)]), "object", "run07", str(store), annotator="tester",
                        frame=frame, half_width_m=6.0)
    assert rep.added == 1 and rep.outside_canal_warned == 0


def test_cli_ingest_happy_path(tmp_path):
    box = [[-111.90, 33.40], [-111.90, 33.41], [-111.89, 33.41], [-111.90, 33.40]]
    export = _export(tmp_path, [_poly(box)])
    store = tmp_path / "labels.geojson"
    r = CliRunner().invoke(cli.main, [
        "label-ingest", export, "--class", "object",
        "--run-dir", "results/newsite_dirty_0707", "--store", str(store), "--annotator", "tester"])
    assert r.exit_code == 0, r.output
    fc = json.loads(store.read_text())
    assert len(fc["features"]) == 1
    assert fc["features"][0]["properties"]["group"] == "newsite_dirty_0707"


def test_cli_requires_a_group(tmp_path):
    box = [[-111.90, 33.40], [-111.90, 33.41], [-111.89, 33.41], [-111.90, 33.40]]
    export = _export(tmp_path, [_poly(box)])
    store = tmp_path / "labels.geojson"
    r = CliRunner().invoke(cli.main, [
        "label-ingest", export, "--class", "object", "--store", str(store), "--annotator", "tester"])
    assert r.exit_code != 0
    assert "group is required" in r.output
    assert not store.exists()  # nothing written


def test_cli_warns_on_single_class_group(tmp_path):
    box = [[-111.90, 33.40], [-111.90, 33.41], [-111.89, 33.41], [-111.90, 33.40]]
    export = _export(tmp_path, [_poly(box)])
    store = tmp_path / "labels.geojson"
    r = CliRunner().invoke(cli.main, [
        "label-ingest", export, "--class", "object", "--group", "run07",
        "--store", str(store), "--annotator", "tester"])
    assert r.exit_code == 0, r.output
    assert "add the other class" in r.output


def test_degenerate_polygon_does_not_crash_validation(tmp_path):
    frame = _straight_frame()
    degenerate = {"type": "Feature", "geometry": {"type": "Polygon", "coordinates": [[]]},
                  "properties": {}}
    store = tmp_path / "labels.geojson"
    rep = ingest_labels(_export(tmp_path, [degenerate]), "object", "run07", str(store), annotator="tester",
                        frame=frame, half_width_m=6.0)
    assert rep.added == 1
    assert rep.outside_canal_warned == 0


def test_store_with_null_properties_feature_does_not_crash(tmp_path):
    store = tmp_path / "labels.geojson"
    store.write_text(json.dumps({
        "type": "FeatureCollection",
        "features": [{
            "type": "Feature",
            "geometry": {"type": "Polygon", "coordinates": [[
                [-111.70, 33.60], [-111.70, 33.61], [-111.69, 33.61], [-111.70, 33.60]]]},
            "properties": None,
        }],
    }))
    box = [[-111.90, 33.40], [-111.90, 33.41], [-111.89, 33.41], [-111.90, 33.40]]
    export = _export(tmp_path, [_poly(box)])
    rep = ingest_labels(export, "object", "run07", str(store), annotator="tester")
    assert rep.added == 1


def test_cli_malformed_export_is_clean_error(tmp_path):
    p = tmp_path / "export.geojson"
    p.write_text("{not json")
    store = tmp_path / "labels.geojson"
    r = CliRunner().invoke(cli.main, [
        "label-ingest", str(p), "--class", "object", "--group", "run07",
        "--store", str(store), "--annotator", "tester"])
    assert r.exit_code != 0
    assert "Traceback" not in r.output
    assert not store.exists()  # no partial write


# ---------------------------------------------------------------------------
# label_features_for_group / label_class_counts — report/map query helpers
# ---------------------------------------------------------------------------

def test_label_features_for_group_filters_by_group(tmp_path):
    from zanjerobot.core.labels import label_features_for_group
    box1 = [[-111.90, 33.40], [-111.90, 33.41], [-111.89, 33.41], [-111.90, 33.40]]
    box2 = [[-111.80, 33.50], [-111.80, 33.51], [-111.79, 33.51], [-111.80, 33.50]]
    store = tmp_path / "labels.geojson"
    ingest_labels(_export(tmp_path, [_poly(box1)], "a.geojson"), "object", "runA", str(store), annotator="tester")
    ingest_labels(_export(tmp_path, [_poly(box2)], "b.geojson"), "background", "runB", str(store), annotator="tester")
    feats = label_features_for_group(str(store), "runA")
    assert len(feats) == 1
    assert feats[0]["properties"]["class"] == "object"


def test_label_features_for_group_missing_store_returns_empty(tmp_path):
    from zanjerobot.core.labels import label_features_for_group
    assert label_features_for_group(str(tmp_path / "nope.geojson"), "runA") == []


def test_label_class_counts_tallies_the_given_features():
    """Counts whatever feature list it's given — compose with
    label_features_for_group(store, group) to scope to one run."""
    from zanjerobot.core.labels import label_class_counts
    feats = [
        {"properties": {"class": "object"}},
        {"properties": {"class": "object"}},
        {"properties": {"class": "background"}},
    ]
    assert label_class_counts(feats) == {"object": 2, "background": 1}


def test_label_class_counts_empty_list():
    from zanjerobot.core.labels import label_class_counts
    assert label_class_counts([]) == {"object": 0, "background": 0}


def test_label_ingest_class_choice_is_object_background(tmp_path):
    from click.testing import CliRunner
    from zanjerobot.cli import main
    # Create the export so the positional Path(exists=True) passes and the failure
    # is genuinely the --class Choice, not a missing-file error.
    export = tmp_path / "x.geojson"
    export.write_text('{"type":"FeatureCollection","features":[]}')
    # --store is explicit: without it the command defaults to the REPO's
    # labels/by_annotator/<annotator>.geojson and the test litters the real store.
    store = str(tmp_path / "store.geojson")
    r = CliRunner().invoke(main, ["label-ingest", str(export), "--class", "dirty",
                                  "--group", "g", "--annotator", "tester",
                                  "--store", store])
    assert r.exit_code != 0                                    # 'dirty' no longer valid
    assert "object" in r.output and "background" in r.output   # Choice lists valid values
    r2 = CliRunner().invoke(main, ["label-ingest", str(export), "--class", "object",
                                   "--group", "g", "--annotator", "tester",
                                   "--store", store])
    assert r2.exit_code == 0                                   # valid class, empty export -> clean


# --- label-ingest resolves the canal frame from the RUN, not just the yaml -----
# The run's 03_sidescan/canal_trim.json records the exact centerline + W the trim
# used, including a notebook CANAL_HALF_WIDTH_M that deliberately differs from the
# yaml. Resolving from config alone filtered labels at the wrong W (2026-08-16).

def _run_with_trim_meta(tmp_path, half_width_m, name="newsite_x"):
    """A results/<run> dir carrying a canal_trim.json, as run_sidescan writes it."""
    run = tmp_path / name
    (run / "03_sidescan").mkdir(parents=True)
    lat = [33.40 + 0.001 * i for i in range(6)]
    lon = [-111.90] * 6
    (run / "03_sidescan" / "canal_trim.json").write_text(json.dumps(
        {"centerline_lat": lat, "centerline_lon": lon, "half_width_m": half_width_m}))
    return run


def _cfg_file(tmp_path, geojson_path, half_width_m):
    import yaml as _yaml
    p = tmp_path / "cfg.yaml"
    p.write_text(_yaml.safe_dump({"sidescan": {
        "canal_trim_enabled": True,
        "canal_centerline_geojson": str(geojson_path),
        "canal_trim_half_width_m": half_width_m}}))
    return p


def _centerline_geojson(tmp_path):
    p = tmp_path / "centerline.geojson"
    p.write_text(json.dumps({"type": "FeatureCollection", "features": [
        {"type": "Feature", "properties": {}, "geometry": {
            "type": "LineString",
            "coordinates": [[-111.90, 33.40 + 0.001 * i] for i in range(6)]}}]}))
    return p


def test_cli_prefers_run_trim_meta_over_config_half_width(tmp_path):
    """Run trimmed at 8.625 (notebook W); yaml says 8.5. The run must win."""
    run = _run_with_trim_meta(tmp_path, 8.625)
    cfg = _cfg_file(tmp_path, _centerline_geojson(tmp_path), 8.5)
    box = _box_around(-111.90, 33.4025)
    export = _export(tmp_path, [_poly(box)])
    store = tmp_path / "labels.geojson"
    r = CliRunner().invoke(cli.main, [
        "label-ingest", export, "--class", "object", "--run-dir", str(run),
        "--store", str(store), "--config", str(cfg), "--annotator", "tester"])
    assert r.exit_code == 0, r.output
    assert "8.625" in r.output, (
        f"must report the run's W, not the yaml's 8.5:\n{r.output}")
    assert "canal_trim.json" in r.output


def test_cli_falls_back_to_config_when_run_has_no_trim_meta(tmp_path):
    run = tmp_path / "no_meta"; (run / "03_sidescan").mkdir(parents=True)
    cfg = _cfg_file(tmp_path, _centerline_geojson(tmp_path), 8.5)
    export = _export(tmp_path, [_poly(_box_around(-111.90, 33.4025))])
    store = tmp_path / "labels.geojson"
    r = CliRunner().invoke(cli.main, [
        "label-ingest", export, "--class", "object", "--run-dir", str(run),
        "--store", str(store), "--config", str(cfg), "--annotator", "tester"])
    assert r.exit_code == 0, r.output
    assert "8.5" in r.output and "config" in r.output


def test_cli_uses_run_trim_meta_without_a_config_flag(tmp_path):
    """--run-dir alone is enough: the run carries its own centerline and W."""
    run = _run_with_trim_meta(tmp_path, 7.25)
    export = _export(tmp_path, [_poly(_box_around(-111.90, 33.4025))])
    store = tmp_path / "labels.geojson"
    r = CliRunner().invoke(cli.main, [
        "label-ingest", export, "--class", "object", "--run-dir", str(run),
        "--store", str(store), "--annotator", "tester"])
    assert r.exit_code == 0, r.output
    assert "7.25" in r.output, f"no --config should not mean no canal frame:\n{r.output}"


# ---------------------------------------------------------------------------
# annotator attribution — three people label the same runs independently, so
# every polygon must carry who drew it and each annotator gets their own store
# file (one shared JSON blob would conflict on every commit).
# ---------------------------------------------------------------------------

def test_stamps_the_annotator_on_every_polygon(tmp_path):
    box = [[-111.90, 33.40], [-111.90, 33.41], [-111.89, 33.41], [-111.90, 33.40]]
    export = _export(tmp_path, [_poly(box)])
    store = tmp_path / "labels.geojson"
    ingest_labels(export, "object", "run07", str(store), annotator="mz")
    props = json.loads(store.read_text())["features"][0]["properties"]
    assert props["annotator"] == "mz"


def test_empty_annotator_is_rejected(tmp_path):
    box = [[-111.90, 33.40], [-111.90, 33.41], [-111.89, 33.41], [-111.90, 33.40]]
    export = _export(tmp_path, [_poly(box)])
    store = tmp_path / "labels.geojson"
    try:
        ingest_labels(export, "object", "run07", str(store), annotator="")
    except ValueError as exc:
        assert "annotator" in str(exc)
    else:
        raise AssertionError("empty annotator must raise ValueError")
    assert not store.exists()  # nothing written


def test_annotator_is_normalised_to_a_safe_slug(tmp_path):
    """The annotator becomes a filename, so spaces/case are normalised and a
    path separator is refused outright rather than escaping the store dir."""
    from zanjerobot.core.labels import normalise_annotator
    assert normalise_annotator("  Prof Smith ") == "prof_smith"
    for bad in ("../evil", "a/b", "a\\b", "."):
        try:
            normalise_annotator(bad)
        except ValueError:
            pass
        else:
            raise AssertionError(f"{bad!r} must be refused")


def test_cli_requires_an_annotator(tmp_path):
    box = [[-111.90, 33.40], [-111.90, 33.41], [-111.89, 33.41], [-111.90, 33.40]]
    export = _export(tmp_path, [_poly(box)])
    store = tmp_path / "labels.geojson"
    r = CliRunner().invoke(cli.main, [
        "label-ingest", export, "--class", "object", "--group", "run07",
        "--store", str(store)])
    assert r.exit_code != 0
    assert "annotator" in r.output
    assert not store.exists()  # nothing written


def test_cli_default_store_is_the_annotators_own_file(tmp_path):
    """No --store means labels/by_annotator/<annotator>.geojson — never the
    shared corpus, so two people can never append to the same JSON blob."""
    box = [[-111.90, 33.40], [-111.90, 33.41], [-111.89, 33.41], [-111.90, 33.40]]
    runner = CliRunner()
    with runner.isolated_filesystem():
        export = _export(Path("."), [_poly(box)])
        r = runner.invoke(cli.main, [
            "label-ingest", export, "--class", "object", "--group", "run07",
            "--annotator", "Prof Smith"])
        assert r.exit_code == 0, r.output
        store = Path("labels/by_annotator/prof_smith.geojson")
        assert store.exists(), f"expected {store}, got {list(Path('.').rglob('*.geojson'))}"
        assert not Path("labels/labels.geojson").exists()
        assert json.loads(store.read_text())["features"][0]["properties"]["annotator"] \
            == "prof_smith"


def test_stamp_annotator_backfills_an_existing_unattributed_store(tmp_path):
    """Migration for the 84 features drawn before attribution existed."""
    from zanjerobot.core.labels import stamp_annotator
    src = tmp_path / "labels.geojson"
    box1 = [[-111.90, 33.40], [-111.90, 33.41], [-111.89, 33.41], [-111.90, 33.40]]
    box2 = [[-111.80, 33.50], [-111.80, 33.51], [-111.79, 33.51], [-111.80, 33.50]]
    ingest_labels(_export(tmp_path, [_poly(box1)], "a.geojson"), "object", "runA",
                  str(src), annotator="tmp")
    ingest_labels(_export(tmp_path, [_poly(box2)], "b.geojson"), "background", "runA",
                  str(src), annotator="tmp")
    # simulate the pre-attribution store: drop the annotator key entirely
    fc = json.loads(src.read_text())
    for f in fc["features"]:
        del f["properties"]["annotator"]
    src.write_text(json.dumps(fc))

    dst = tmp_path / "by_annotator" / "mz.geojson"
    n = stamp_annotator(str(src), "mz", str(dst))
    assert n == 2
    out = json.loads(dst.read_text())["features"]
    assert [f["properties"]["annotator"] for f in out] == ["mz", "mz"]
    # class/group/provenance survive untouched
    assert [f["properties"]["class"] for f in out] == ["object", "background"]
    assert [f["properties"]["group"] for f in out] == ["runA", "runA"]
    assert json.loads(src.read_text())["features"][0]["properties"].get("annotator") is None


def test_stamp_annotator_refuses_to_overwrite_a_different_annotators_file(tmp_path):
    from zanjerobot.core.labels import stamp_annotator
    src = tmp_path / "labels.geojson"
    box = [[-111.90, 33.40], [-111.90, 33.41], [-111.89, 33.41], [-111.90, 33.40]]
    ingest_labels(_export(tmp_path, [_poly(box)]), "object", "runA", str(src),
                  annotator="mz")
    dst = tmp_path / "prof.geojson"
    ingest_labels(_export(tmp_path, [_poly(box)], "z.geojson"), "object", "runA",
                  str(dst), annotator="prof")
    try:
        stamp_annotator(str(src), "mz", str(dst))
    except ValueError as exc:
        assert "prof" in str(exc)
    else:
        raise AssertionError("must refuse to clobber another annotator's store")


# ---------------------------------------------------------------------------
# Excluded-band flag (non-blocking, mirrors the outside-canal warning)
# ---------------------------------------------------------------------------

def _track_along(lat_a=33.40, lat_b=33.41, lon_c=-111.90, npts=500):
    """A due-north ping track ~1.1 km long, so metre bands map to known latitudes."""
    return np.linspace(lat_a, lat_b, npts), np.full(npts, lon_c)


def _bands(lo, hi, **kw):
    """Flag pings [lo, hi) of the track by time, the way run_sidescan does."""
    import pandas as pd
    from zanjerobot.core.excluded_bands import ExcludedBands
    lat, lon = _track_along(**kw)
    times = pd.date_range("2026-07-07T20:00:00Z", periods=len(lat), freq="s")
    epoch = pd.DatetimeIndex(times).astype("int64").to_numpy() / 1e9
    return ExcludedBands.from_times(epoch, [(str(times[lo]), str(times[hi - 1]))],
                                    lat, lon)


def test_label_in_an_excluded_band_is_stored_and_flagged(tmp_path):
    lat, lon = _track_along()
    eb = _bands(0, 100)                      # first ~200 m of the track
    export = _export(tmp_path, [_poly(_box_around(lon[0], lat[10]))])
    store = tmp_path / "labels.geojson"
    rep = ingest_labels(export, "object", "runA", str(store), annotator="mz",
                        exclude_bands=eb)
    assert rep.added == 1                        # stored anyway — the flag never blocks
    assert rep.in_excluded_band == 1
    props = json.loads(store.read_text())["features"][0]["properties"]
    assert props["in_excluded_band"] is True


def test_label_outside_every_band_is_flagged_false(tmp_path):
    lat, lon = _track_along()
    eb = _bands(0, 100)
    export = _export(tmp_path, [_poly(_box_around(lon[0], lat[-10]))])
    store = tmp_path / "labels.geojson"
    rep = ingest_labels(export, "object", "runA", str(store), annotator="mz",
                        exclude_bands=eb)
    assert rep.in_excluded_band == 0
    props = json.loads(store.read_text())["features"][0]["properties"]
    assert props["in_excluded_band"] is False


def test_without_bands_no_flag_is_invented(tmp_path):
    """An unflagged store must not gain a misleading `false` it never checked."""
    export = _export(tmp_path, [_poly(_box_around(-111.90, 33.405))])
    store = tmp_path / "labels.geojson"
    rep = ingest_labels(export, "object", "runA", str(store), annotator="mz")
    assert rep.in_excluded_band == 0
    assert "in_excluded_band" not in json.loads(store.read_text())["features"][0]["properties"]


# ---------------------------------------------------------------------------
# label_context_for_run: everything ingest needs, loaded from disk
# ---------------------------------------------------------------------------
# Ingesting a drawn GeoJSON must not require re-running the sidescan stage. Three
# annotators label the same runs from their own machines; making each of them
# rebuild a 141M-return mosaic just to stamp a polygon is the difference between
# "label whenever" and "label only right after a full pipeline run".

def _run_on_disk(tmp_path, *, trim=True, bands=True, geom=True, n=500):
    import pandas as pd
    from zanjerobot.core.canal_trim import save_canal_trim_meta
    from zanjerobot.core.excluded_bands import ExcludedBands, save_excluded_bands
    from zanjerobot.core.object_features import save_ping_geometry
    lat = np.linspace(33.40, 33.41, n)
    lon = np.full(n, -111.90)
    (tmp_path / "03_sidescan").mkdir(parents=True, exist_ok=True)
    if geom:
        save_ping_geometry(tmp_path / "03_sidescan", lat=lat, lon=lon,
                           heading=np.zeros(n), depth=np.full(n, 2.0),
                           max_range=np.full(n, 15.0), max_ground_range=15.0)
    if trim:
        save_canal_trim_meta(tmp_path / "03_sidescan", lat[::50], lon[::50], 7.3)
    if bands:
        times = pd.date_range("2026-07-07T20:00:00Z", periods=n, freq="s")
        epoch = pd.DatetimeIndex(times).astype("int64").to_numpy() / 1e9
        save_excluded_bands(tmp_path, ExcludedBands.from_times(
            epoch, [(str(times[0]), str(times[99]))], lat, lon))
    return lat, lon


def test_label_context_recovers_the_centerline_and_width(tmp_path):
    from zanjerobot.core.labels import label_context_for_run
    _run_on_disk(tmp_path)
    frame, half_w, bands = label_context_for_run(tmp_path)
    assert half_w == 7.3
    s, n = frame.project(np.array([33.405]), np.array([-111.90]))
    assert abs(float(n[0])) < 1.0          # a point on the line projects to n ~ 0


def test_label_context_recovers_the_excluded_bands(tmp_path):
    from zanjerobot.core.labels import label_context_for_run
    lat, lon = _run_on_disk(tmp_path)
    _, _, bands = label_context_for_run(tmp_path)
    assert bands.contains_latlon(lat[50], lon[50]) is True
    assert bands.contains_latlon(lat[400], lon[400]) is False


def test_label_context_returns_none_bands_when_the_run_never_recorded_any(tmp_path):
    """None, not an empty ExcludedBands — so ingest omits the property rather than
    stamping a `false` that was never actually checked against a record."""
    from zanjerobot.core.labels import label_context_for_run
    _run_on_disk(tmp_path, bands=False)
    _, _, bands = label_context_for_run(tmp_path)
    assert bands is None


def test_label_context_without_a_centerline_still_returns_the_bands(tmp_path):
    from zanjerobot.core.labels import label_context_for_run
    _run_on_disk(tmp_path, trim=False)
    frame, half_w, bands = label_context_for_run(tmp_path)
    assert frame is None and half_w is None
    assert bands is not None


def test_label_context_survives_a_run_with_no_ping_geometry(tmp_path):
    """A run that predates the geometry sidecar must not raise — just no bands."""
    from zanjerobot.core.labels import label_context_for_run
    _run_on_disk(tmp_path, geom=False)
    frame, half_w, bands = label_context_for_run(tmp_path)
    assert half_w == 7.3
    assert bands is None


def test_label_context_on_an_empty_dir_returns_all_none(tmp_path):
    from zanjerobot.core.labels import label_context_for_run
    assert label_context_for_run(tmp_path) == (None, None, None)
