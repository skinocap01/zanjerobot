import math
from zanjerobot.stages.detector_validation import build_validation_table, separation_summary


def _rec(run_id, label, pct):
    return {"run_id": run_id, "label": label, "mean_depth_m": 0.5,
            "n_zones": 3, "flagged_window_pct": pct, "zones_per_100m": 1.0}


def test_build_table_columns():
    table = build_validation_table([_rec("a", "clean", 5.0), _rec("b", "dirty", 46.0)])
    assert list(table.columns) == [
        "run_id", "label", "mean_depth_m", "n_zones",
        "flagged_window_pct", "zones_per_100m",
    ]
    assert len(table) == 2


def test_separation_positive_margin():
    """Documented §5j pattern: clean max 9.5, dirty min 10.0 → +0.5 pp, separates."""
    table = build_validation_table([
        _rec("c1", "clean", 8.2), _rec("c2", "clean", 9.5),
        _rec("d_heavy", "dirty", 46.0), _rec("d_light", "dirty", 10.0),
    ])
    s = separation_summary(table)
    assert math.isclose(s["clean_max_pct"], 9.5)
    assert math.isclose(s["dirty_min_pct"], 10.0)
    assert math.isclose(s["margin_pp"], 0.5)
    assert s["separates"] is True


def test_separation_negative_margin():
    table = build_validation_table([
        _rec("c1", "clean", 12.0), _rec("d1", "dirty", 10.0),
    ])
    s = separation_summary(table)
    assert s["margin_pp"] < 0
    assert s["separates"] is False


from pathlib import Path

import numpy as np
import zanjerobot.stages.detector_validation as dv
from zanjerobot.config import PipelineConfig


def test_run_detector_validation_orchestrates(tmp_path, monkeypatch):
    """End-to-end with ingest/downscan stubbed: one clean + one dirty (stitched) unit."""
    runs_yaml = tmp_path / "runs.yaml"
    runs_yaml.write_text(
        "runs:\n"
        "  - id: clean_a\n    path: clean_a.sl3\n    label: clean\n    segment: seg1\n"
        "  - id: dirty_t1\n    path: dirty_t1.sl3\n    label: dirty\n    segment: seg2\n"
        "    tile_order: 1\n"
        "  - id: dirty_t2\n    path: dirty_t2.sl3\n    label: dirty\n    segment: seg2\n"
        "    tile_order: 2\n"
        "  - id: locked\n    path: locked.sl3\n    label: clean\n    segment: seg3\n"
        "    holdout: true\n"
    )

    def fake_ingest(sl3_path, out_dir, config, **kw):
        out = tmp_path / "ing" / Path(sl3_path).stem
        out.mkdir(parents=True, exist_ok=True)
        csv = out / "downscan.csv"
        csv.write_text("stub")
        return {"downscan_csv": csv}

    def fake_downscan(csv, out_dir, config, mode="single", **kw):
        # NB: key on "clean" — the stitched DIRTY unit's path is .../seg2/01_ingest/
        # downscan_stitched.csv and contains no "dirty" substring.
        dist = np.arange(0.0, 250.0, 0.1)
        is_clean = "clean" in str(csv)
        zones = [{"start_distance_m": 30.0, "end_distance_m": 31.0, "length_m": 1.0,
                  "max_offset_m": 0.09, "mean_offset_m": 0.07, "direction": "shallowing"}]
        if not is_clean:
            zones += [{"start_distance_m": 80.0 + 25 * i, "end_distance_m": 81.0 + 25 * i,
                       "length_m": 1.0, "max_offset_m": 0.09, "mean_offset_m": 0.07,
                       "direction": "shallowing"} for i in range(4)]
        return {"distance": dist, "depth_clean": np.full_like(dist, 0.6),
                "obstruction_zones": zones, "section_summary": None}

    monkeypatch.setattr(dv, "run_ingest", fake_ingest)
    monkeypatch.setattr(dv, "run_downscan", fake_downscan)
    monkeypatch.setattr(dv, "REPO_ROOT", tmp_path)

    res = dv.run_detector_validation(PipelineConfig(), runs_yaml,
                                     output_dir=str(tmp_path / "out"),
                                     cache_dir=str(tmp_path / "nocache"))
    table = res["table"]
    ids = set(table["run_id"])
    assert ids == {"clean_a", "seg2"}          # holdout skipped; tiles stitched into segment unit
    assert res["separation"]["separates"] is True
    assert res["csv"].exists()


def test_run_detector_validation_split_crop(tmp_path, monkeypatch):
    """A split:first_half unit is cropped to its first half before scoring."""
    runs_yaml = tmp_path / "runs.yaml"
    runs_yaml.write_text(
        "runs:\n"
        "  - id: clean_split\n    path: clean_split.sl3\n    label: clean\n    segment: seg1\n"
        "    split: first_half\n"
    )

    def fake_ingest(sl3_path, out_dir, config, **kw):
        out = tmp_path / "ing" / Path(sl3_path).stem
        out.mkdir(parents=True, exist_ok=True)
        csv = out / "downscan.csv"
        csv.write_text("stub")
        return {"downscan_csv": csv}

    def fake_downscan(csv, out_dir, config, mode="single", **kw):
        dist = np.arange(0.0, 250.0, 0.1)   # full run 0..250; first_half → ~0..125
        zones = [
            {"start_distance_m": 30.0, "end_distance_m": 31.0, "length_m": 1.0,
             "max_offset_m": 0.09, "mean_offset_m": 0.07, "direction": "shallowing"},
            {"start_distance_m": 200.0, "end_distance_m": 201.0, "length_m": 1.0,
             "max_offset_m": 0.09, "mean_offset_m": 0.07, "direction": "shallowing"},
        ]
        return {"distance": dist, "depth_clean": np.full_like(dist, 0.6),
                "obstruction_zones": zones, "section_summary": None}

    monkeypatch.setattr(dv, "run_ingest", fake_ingest)
    monkeypatch.setattr(dv, "run_downscan", fake_downscan)
    monkeypatch.setattr(dv, "REPO_ROOT", tmp_path)

    res = dv.run_detector_validation(PipelineConfig(), runs_yaml,
                                     output_dir=str(tmp_path / "out"),
                                     cache_dir=str(tmp_path / "nocache"))
    table = res["table"]
    assert set(table["run_id"]) == {"clean_split"}
    row = table[table["run_id"] == "clean_split"].iloc[0]
    # first_half keeps only the zone at 30 m; the 200 m zone is in the dropped second half
    assert row["n_zones"] == 1
