"""Renaming a run id everywhere it is used, atomically.

A run id is not just a directory name — it is the CV group stamped on every label
polygon, the key `resolve_half_width` looks up, and a column in the feature table.
Renaming one place and not the others does not raise: the lookup simply misses and W
falls back to the config default (8.5 m instead of the reach's 7.3 m), silently
producing a wrong trim band and a wrong artifact filter on every row. So the migration
is all-or-nothing, and it verifies afterwards.

Driven by an explicit mapping so it is re-runnable: settling on different names later
costs one command, not another hand migration.
"""
import json

import pandas as pd
import pytest

from zanjerobot.stages.rename import RenameError, plan_rename, rename_runs


def _corpus(tmp_path, run="old_dirty1"):
    """A miniature of the real layout: results root, centerline, labels, features, manifest."""
    res = tmp_path / "results" / run / "03_sidescan"
    res.mkdir(parents=True)
    (res / "canal_trim.json").write_text(json.dumps(
        {"run": run, "centerline_lat": [33.6, 33.61], "centerline_lon": [-112.18, -112.17],
         "half_width_m": 7.2}))

    cl = tmp_path / "centerlines"; cl.mkdir()
    (cl / f"{run}.json").write_text(json.dumps(
        {"run": run, "centerline_lat": [33.6, 33.61], "centerline_lon": [-112.18, -112.17],
         "half_width_m": 7.2}))

    lab = tmp_path / "labels" / "by_annotator"; lab.mkdir(parents=True)
    (lab / "zw.geojson").write_text(json.dumps({"type": "FeatureCollection", "features": [
        {"type": "Feature", "geometry": {"type": "Polygon", "coordinates": [[]]},
         "properties": {"class": "object", "run": run, "group": run}},
        {"type": "Feature", "geometry": {"type": "Polygon", "coordinates": [[]]},
         "properties": {"class": "object", "run": "other", "group": "other"}}]}))

    feat = tmp_path / "features"; feat.mkdir()
    pd.DataFrame({"run": [run, run, "other"], "group": [run, run, "other"],
                  "mean": [1.0, 2.0, 3.0]}).to_csv(feat / "features_zw.csv", index=False)

    (tmp_path / "surveys.yaml").write_text(
        f"surveys:\n  - id: {run}\n    sources: [\"a.sl3\"]\n  - id: other\n    sources: [\"b.sl3\"]\n")
    (tmp_path / "a.sl3").write_bytes(b""); (tmp_path / "b.sl3").write_bytes(b"")
    return tmp_path


def test_rename_moves_the_results_directory(tmp_path):
    root = _corpus(tmp_path)

    rename_runs({"old_dirty1": "new_reach2"}, pkg_dir=root, results_roots=[root / "results"])

    assert (root / "results" / "new_reach2").is_dir()
    assert not (root / "results" / "old_dirty1").exists()


def test_rename_moves_the_centerline_and_rewrites_its_run_field(tmp_path):
    """find_trim_spec looks up centerlines/<run>.json by name, and the file also names
    itself — both have to move together."""
    root = _corpus(tmp_path)

    rename_runs({"old_dirty1": "new_reach2"}, pkg_dir=root, results_roots=[root / "results"])

    new = root / "centerlines" / "new_reach2.json"
    assert new.exists() and not (root / "centerlines" / "old_dirty1.json").exists()
    assert json.loads(new.read_text())["run"] == "new_reach2"


def test_rename_rewrites_the_per_run_trim_meta(tmp_path):
    """<run>/03_sidescan/canal_trim.json carries the run name too."""
    root = _corpus(tmp_path)

    rename_runs({"old_dirty1": "new_reach2"}, pkg_dir=root, results_roots=[root / "results"])

    meta = json.loads((root / "results" / "new_reach2" / "03_sidescan"
                       / "canal_trim.json").read_text())
    assert meta["run"] == "new_reach2"
    assert meta["half_width_m"] == 7.2, "W must survive untouched"


def test_rename_restamps_every_annotators_label_store(tmp_path):
    """The run is the CV group stamped on each polygon. Miss it and the labels orphan."""
    root = _corpus(tmp_path)

    rename_runs({"old_dirty1": "new_reach2"}, pkg_dir=root, results_roots=[root / "results"])

    feats = json.loads((root / "labels" / "by_annotator" / "zw.geojson").read_text())["features"]
    props = [f["properties"] for f in feats]
    assert props[0]["run"] == "new_reach2" and props[0]["group"] == "new_reach2"
    assert props[1]["run"] == "other", "polygons of other runs are untouched"


def test_rename_rewrites_the_feature_table_columns(tmp_path):
    root = _corpus(tmp_path)

    rename_runs({"old_dirty1": "new_reach2"}, pkg_dir=root, results_roots=[root / "results"])

    df = pd.read_csv(root / "features" / "features_zw.csv")
    assert list(df["run"]) == ["new_reach2", "new_reach2", "other"]
    assert list(df["group"]) == ["new_reach2", "new_reach2", "other"]
    assert list(df["mean"]) == [1.0, 2.0, 3.0], "feature VALUES do not depend on the name"


def test_rename_updates_the_survey_manifest_id(tmp_path):
    root = _corpus(tmp_path)

    rename_runs({"old_dirty1": "new_reach2"}, pkg_dir=root, results_roots=[root / "results"])

    text = (root / "surveys.yaml").read_text()
    assert "id: new_reach2" in text and "old_dirty1" not in text
    assert "id: other" in text


def test_rename_refuses_when_the_target_name_is_taken(tmp_path):
    """Renaming onto an existing run would merge two corpora silently."""
    root = _corpus(tmp_path)
    (root / "results" / "taken").mkdir()

    with pytest.raises(RenameError, match="taken"):
        rename_runs({"old_dirty1": "taken"}, pkg_dir=root, results_roots=[root / "results"])


def test_rename_refuses_an_unsafe_target_name(tmp_path):
    root = _corpus(tmp_path)

    with pytest.raises(RenameError, match="directory name"):
        rename_runs({"old_dirty1": "../escape"}, pkg_dir=root,
                    results_roots=[root / "results"])


def test_rename_refuses_a_source_that_does_not_exist_anywhere(tmp_path):
    """A typo in the mapping would otherwise report a silent no-op success."""
    root = _corpus(tmp_path)

    with pytest.raises(RenameError, match="ghost"):
        rename_runs({"ghost": "new"}, pkg_dir=root, results_roots=[root / "results"])


def test_dry_run_changes_nothing_but_reports_what_would_change(tmp_path):
    root = _corpus(tmp_path)

    plan = plan_rename({"old_dirty1": "new_reach2"}, pkg_dir=root,
                       results_roots=[root / "results"])

    assert (root / "results" / "old_dirty1").is_dir(), "nothing moved"
    assert any("results" in str(p) for p in plan["dirs"])
    assert plan["label_polygons"]["old_dirty1"] == 1
    assert plan["feature_rows"]["old_dirty1"] == 2


def test_rename_leaves_a_mapping_record(tmp_path):
    """So a later reader can tell what a run used to be called, and reverse it."""
    root = _corpus(tmp_path)

    rename_runs({"old_dirty1": "new_reach2"}, pkg_dir=root, results_roots=[root / "results"])

    rec = json.loads((root / "run_renames.json").read_text())
    assert rec[-1]["mapping"] == {"old_dirty1": "new_reach2"}
    assert "renamed_at" in rec[-1]


def test_verify_accepts_a_run_that_never_had_a_centerline(tmp_path):
    """Mesa reaches have no traced centerline, so resolve_half_width legitimately falls
    back to config. That is NOT the signature of a broken rename — the signature is a
    run whose canal_trim.json exists but no longer resolves."""
    from zanjerobot.config import PipelineConfig
    from zanjerobot.stages.rename import verify_renamed

    root = tmp_path
    (root / "results" / "no_centerline").mkdir(parents=True)      # no 03_sidescan at all

    out = verify_renamed(["no_centerline"], pkg_dir=root,
                         results_roots=[root / "results"], config=PipelineConfig())

    assert out["no_centerline"]["ok"] is True
    assert out["no_centerline"]["source"] == "no-centerline"


def test_verify_flags_a_run_whose_trim_meta_did_not_move(tmp_path):
    from zanjerobot.config import PipelineConfig
    from zanjerobot.stages.rename import verify_renamed

    root = tmp_path
    (root / "results" / "gone").mkdir(parents=True)   # dir exists, but nothing else did

    out = verify_renamed(["missing_dir"], pkg_dir=root,
                         results_roots=[root / "results"], config=PipelineConfig())

    assert out["missing_dir"]["ok"] is False


def test_verify_flags_a_leftover_old_id(tmp_path):
    """The real corruption signature: the old name still appears somewhere."""
    root = _corpus(tmp_path, run="old_dirty1")
    from zanjerobot.stages.rename import find_stale_ids

    assert find_stale_ids(["old_dirty1"], pkg_dir=root,
                          results_roots=[root / "results"]), "should find the leftovers"
    assert not find_stale_ids(["never_used"], pkg_dir=root,
                              results_roots=[root / "results"])


# ---------------------------------------------------------------------------------
# The per-run SCORING tables were missed by the first version of this tool. Found
# 2026-09-04 after the real rename: results/<new>/05_objects/windows.csv still carried
# `run: newsite_clean_0707` inside a directory called newsite_reach1_0707, and
# detect-objects inherits that column, so every regenerated detections.csv reproduced
# the dead id. Exactly the silent partial migration this module's docstring warns about.
# ---------------------------------------------------------------------------------

def _scoring_tables(tmp_path, run):
    """windows.csv + windows_scored.csv as `extract-features --all-windows` writes them."""
    d = tmp_path / "results" / run / "05_objects"
    d.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"run": [run, run], "group": [run, ""], "mean": [1.0, 2.0]}
                 ).to_csv(d / "windows.csv", index=False)
    pd.DataFrame({"run": [run], "group": [run], "p_object": [0.4]}
                 ).to_csv(d / "windows_scored.csv", index=False)
    return d


def test_rename_rewrites_the_per_run_scoring_tables(tmp_path):
    """The bug: the directory moved, the `run` column inside it did not."""
    _corpus(tmp_path, run="old_dirty1")
    _scoring_tables(tmp_path, "old_dirty1")

    rename_runs({"old_dirty1": "new_reach1"}, pkg_dir=tmp_path,
                results_roots=[tmp_path / "results"])

    d = tmp_path / "results" / "new_reach1" / "05_objects"
    assert set(pd.read_csv(d / "windows.csv")["run"]) == {"new_reach1"}
    assert set(pd.read_csv(d / "windows_scored.csv")["run"]) == {"new_reach1"}


def test_scoring_table_group_column_is_rewritten_too_and_blanks_survive(tmp_path):
    """`group` is blank on unlabelled scoring rows; rewriting must not invent a value."""
    _corpus(tmp_path, run="old_dirty1")
    _scoring_tables(tmp_path, "old_dirty1")

    rename_runs({"old_dirty1": "new_reach1"}, pkg_dir=tmp_path,
                results_roots=[tmp_path / "results"])

    g = pd.read_csv(tmp_path / "results" / "new_reach1" / "05_objects" / "windows.csv",
                    keep_default_na=False)["group"].tolist()
    assert g == ["new_reach1", ""], "a blank group must stay blank"


def test_find_stale_ids_reports_a_scoring_table_left_behind(tmp_path):
    """Without this, the post-rename verification passes while the id is still in there."""
    from zanjerobot.stages.rename import find_stale_ids
    _corpus(tmp_path, run="old_dirty1")
    d = _scoring_tables(tmp_path, "old_dirty1")
    # simulate a partial migration: everything else renamed, this table missed
    rename_runs({"old_dirty1": "new_reach1"}, pkg_dir=tmp_path,
                results_roots=[tmp_path / "results"])
    nd = tmp_path / "results" / "new_reach1" / "05_objects"
    pd.DataFrame({"run": ["old_dirty1"], "group": ["old_dirty1"], "mean": [1.0]}
                 ).to_csv(nd / "windows.csv", index=False)

    stale = find_stale_ids(["old_dirty1"], pkg_dir=tmp_path,
                           results_roots=[tmp_path / "results"])

    assert "old_dirty1" in stale
    assert any("windows.csv" in w for w in stale["old_dirty1"]), stale


def test_a_scoring_table_without_the_columns_is_skipped_not_crashed(tmp_path):
    _corpus(tmp_path, run="old_dirty1")
    d = tmp_path / "results" / "old_dirty1" / "05_objects"; d.mkdir(parents=True)
    (d / "windows.csv").write_text("a,b\n1,2\n")

    rename_runs({"old_dirty1": "new_reach1"}, pkg_dir=tmp_path,
                results_roots=[tmp_path / "results"])

    assert (tmp_path / "results" / "new_reach1" / "05_objects" / "windows.csv"
            ).read_text() == "a,b\n1,2\n"


# --- Which results trees the rename covers -----------------------------------------
#
# The default used to be ("results",) while the corpus carried results/ AND results_v3/.
# A rename run with defaults would move one tree, leave the other holding the old ids,
# and then VERIFY CLEAN — find_stale_ids only scans the roots it is handed, so the one
# check that exists for this cannot see the tree nobody mentioned.

def test_discover_finds_every_results_tree(tmp_path):
    from zanjerobot.stages.rename import discover_results_roots
    _corpus(tmp_path, run="old_dirty1")
    (tmp_path / "results_v3" / "old_dirty1" / "02_downscan").mkdir(parents=True)
    (tmp_path / "notes").mkdir()                       # not a results tree
    (tmp_path / "results_empty").mkdir()               # no run dirs inside

    found = [p.name for p in discover_results_roots(tmp_path)]

    assert found == ["results", "results_v3"]


def test_stale_check_is_blind_to_a_tree_it_was_not_given(tmp_path):
    """The failure the default now prevents: a second tree keeps the dead id, silently."""
    from zanjerobot.stages.rename import find_stale_ids
    _corpus(tmp_path, run="old_dirty1")
    (tmp_path / "results_v3" / "old_dirty1" / "02_downscan").mkdir(parents=True)

    rename_runs({"old_dirty1": "new_reach1"}, pkg_dir=tmp_path,
                results_roots=[tmp_path / "results"])

    assert (tmp_path / "results_v3" / "old_dirty1").is_dir()   # never moved
    assert find_stale_ids(["old_dirty1"], pkg_dir=tmp_path,
                          results_roots=[tmp_path / "results"]) == {}
    assert "old_dirty1" in find_stale_ids(
        ["old_dirty1"], pkg_dir=tmp_path,
        results_roots=[tmp_path / "results", tmp_path / "results_v3"])


def test_rename_moves_every_discovered_tree(tmp_path):
    from zanjerobot.stages.rename import discover_results_roots
    _corpus(tmp_path, run="old_dirty1")
    (tmp_path / "results_v3" / "old_dirty1" / "02_downscan").mkdir(parents=True)

    rename_runs({"old_dirty1": "new_reach1"}, pkg_dir=tmp_path,
                results_roots=discover_results_roots(tmp_path))

    assert (tmp_path / "results" / "new_reach1").is_dir()
    assert (tmp_path / "results_v3" / "new_reach1" / "02_downscan").is_dir()
    assert not (tmp_path / "results_v3" / "old_dirty1").exists()


def test_cli_refuses_an_explicit_root_list_that_skips_a_tree(tmp_path):
    from click.testing import CliRunner
    from zanjerobot.cli import main
    _corpus(tmp_path, run="old_dirty1")
    (tmp_path / "results_v3" / "old_dirty1" / "02_downscan").mkdir(parents=True)

    res = CliRunner().invoke(main, [
        "rename-runs", "--map", "old_dirty1=new_reach1",
        "--pkg-dir", str(tmp_path), "--results-root", str(tmp_path / "results")])

    assert res.exit_code != 0
    assert "results_v3" in res.output
    assert (tmp_path / "results" / "old_dirty1").is_dir()      # nothing moved
