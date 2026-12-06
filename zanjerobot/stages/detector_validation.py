"""Labeled-run validation harness for the localized-shallowing detector.

Runs the detector across every labeled run in runs.yaml and reports the clean-vs-dirty
separation, reproducing the documented §5h/§5j/§5k tables. The superseded tuning framework
(tuning.py) is NOT modified; only its pure helpers are imported read-only.
"""

import logging
from pathlib import Path

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

from zanjerobot.stages.ingest import run_ingest
from zanjerobot.stages.downscan import run_downscan
from zanjerobot.core.shallowing import classify_section
from zanjerobot.stages.tuning import load_runs, stitch_tiles, _truncate_zones

REPO_ROOT = Path(__file__).resolve().parents[2]   # repo root; runs.yaml paths resolve against it

_COLUMNS = ["run_id", "label", "mean_depth_m", "n_zones",
            "flagged_window_pct", "zones_per_100m"]


def build_validation_table(records):
    """A DataFrame with one row per labeled unit, columns in _COLUMNS order."""
    return pd.DataFrame(records, columns=_COLUMNS)


def separation_summary(table):
    """Clean-max vs dirty-min dirty-window %, the margin, and whether it separates."""
    clean = table.loc[table["label"] == "clean", "flagged_window_pct"]
    dirty = table.loc[table["label"] == "dirty", "flagged_window_pct"]
    clean_max = float(clean.max()) if len(clean) else float("nan")
    dirty_min = float(dirty.min()) if len(dirty) else float("nan")
    margin_pp = dirty_min - clean_max
    return {
        "clean_max_pct": clean_max,
        "dirty_min_pct": dirty_min,
        "margin_pp": margin_pp,
        "separates": bool(margin_pp > 0),
    }


def _group_units(runs):
    """Group runs into processing units: stitch same-segment tiles; keep singletons; skip holdouts.

    Returns a list of dicts: {id, label, split, members} where members is an ordered list of
    run entries. Tiled units use the segment name as id (matches the tuning convention).
    """
    tiles = {}
    units = []
    for r in runs:
        if r.get("holdout"):
            continue
        if "tile_order" in r:
            tiles.setdefault(r["segment"], []).append(r)
        else:
            units.append({"id": r["id"], "label": r["label"],
                          "split": r.get("split"), "members": [r]})
    for seg, members in tiles.items():
        members = sorted(members, key=lambda m: int(m["tile_order"]))
        units.append({"id": seg, "label": members[0]["label"],
                      "split": None, "members": members})
    return units


def _downscan_csv_for(member, config, cache_dir, work_dir, reingest):
    """Reuse a cached ingest CSV when present (e.g. tuning/<id>/01_ingest/downscan.csv), else ingest."""
    cached = Path(cache_dir) / member["id"] / "01_ingest" / "downscan.csv"
    if cached.exists() and not reingest:
        return cached
    ing = run_ingest(REPO_ROOT / member["path"], str(Path(work_dir) / member["id"]), config)
    return Path(ing["downscan_csv"])


def run_detector_validation(config, runs_yaml, output_dir="detector_validation",
                            cache_dir="tuning", reingest=False, edge_trim_m=None):
    """Run the detector across every labeled unit and report the clean-vs-dirty separation.

    edge_trim_m, when given, overrides config.shallowing_detector.edge_trim_m for this run
    (used to sweep the launch/recovery trim length).
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    if edge_trim_m is not None:
        config.shallowing_detector.edge_trim_m = edge_trim_m

    runs = load_runs(runs_yaml)
    records = []
    for unit in _group_units(runs):
        member_csvs = [_downscan_csv_for(m, config, cache_dir, output_dir, reingest)
                       for m in unit["members"]]
        if len(member_csvs) > 1:
            ds_csv = output_dir / unit["id"] / "01_ingest" / "downscan_stitched.csv"
            ds_csv.parent.mkdir(parents=True, exist_ok=True)
            stitch_tiles(member_csvs, ds_csv)
        else:
            ds_csv = member_csvs[0]

        ds = run_downscan(ds_csv, str(output_dir / unit["id"]), config, mode="single")
        distance = np.asarray(ds["distance"], float)
        depth = np.asarray(ds["depth_clean"], float)
        zones = ds["obstruction_zones"]

        if unit["split"] in ("first_half", "second_half"):
            dmid = 0.5 * (distance[0] + distance[-1])
            smask = distance <= dmid if unit["split"] == "first_half" else distance > dmid
            if not smask.any():
                raise ValueError(
                    f"split {unit['split']!r} for unit {unit['id']!r} selected no samples"
                )
            distance, depth = distance[smask], depth[smask]
            zones = _truncate_zones(zones, float(distance[0]), float(distance[-1]))

        section = classify_section(
            zones, distance,
            window_m=config.shallowing_detector.window_m,
            edge_trim_m=config.shallowing_detector.edge_trim_m,
        )
        records.append({
            "run_id": unit["id"],
            "label": unit["label"],
            "mean_depth_m": float(np.mean(depth)),
            "n_zones": len(zones),
            "flagged_window_pct": section["flagged_fraction"] * 100.0,
            "zones_per_100m": section["zones_per_100m"],
        })

    table = build_validation_table(records)
    separation = separation_summary(table)
    csv_path = output_dir / "detector_validation.csv"
    table.to_csv(csv_path, index=False)
    logger.info("Detector validation: clean_max=%.1f%% dirty_min=%.1f%% margin=%+.1fpp separates=%s",
                separation["clean_max_pct"], separation["dirty_min_pct"],
                separation["margin_pp"], separation["separates"])
    return {"table": table, "separation": separation, "csv": csv_path}
