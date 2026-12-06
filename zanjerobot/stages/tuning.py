import hashlib
import logging
import shutil
import subprocess
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import scipy
import yaml

from zanjerobot.config import PipelineConfig
from zanjerobot.core.geometry import path_distance, fit_centerline, project_to_centerline
from zanjerobot.core.plotting import plot_comparison_grid
from zanjerobot.core.signal import depth_fft
from zanjerobot.stages.ingest import run_ingest
from zanjerobot.stages.downscan import run_downscan

logger = logging.getLogger(__name__)

REPO_ROOT = Path(__file__).resolve().parents[2]   # repo root; runs.yaml paths resolve against it


def load_runs(runs_yaml: str | Path) -> list[dict]:
    """Parse runs.yaml into a list of run entry dicts (order preserved)."""
    with open(runs_yaml) as f:
        raw = yaml.safe_load(f) or {}
    return list(raw.get("runs", []))


def validate_runs(runs: list[dict], config: PipelineConfig) -> None:
    """Validate the registry and the sediment band up front (before ingest). Raises ValueError."""
    ids = [r.get("id") for r in runs]
    if len(ids) != len(set(ids)):
        dupes = sorted({i for i in ids if ids.count(i) > 1})
        raise ValueError(f"duplicate run id(s): {dupes}")
    for r in runs:
        if not r.get("segment"):
            raise ValueError(f"run {r.get('id')!r} missing 'segment'")
        if r.get("label") not in {"clean", "dirty"}:
            raise ValueError(f"run {r.get('id')!r} label must be clean|dirty, got {r.get('label')!r}")
        if "split" in r and r["split"] not in {"first_half", "second_half"}:
            raise ValueError(f"run {r.get('id')!r} split must be first_half|second_half")
        cw = r.get("compare_with")
        if cw is not None and cw not in ids:
            raise ValueError(f"run {r.get('id')!r} compare_with={cw!r} not in registry")
    # tile_order contiguous from 1 within each segment where present
    by_seg: dict[str, list[int]] = {}
    for r in runs:
        if "tile_order" in r:
            by_seg.setdefault(r["segment"], []).append(int(r["tile_order"]))
    for seg, orders in by_seg.items():
        if sorted(orders) != list(range(1, len(orders) + 1)):
            raise ValueError(f"segment {seg!r} tile_order not contiguous from 1: {sorted(orders)}")
    # band within passband (C3)
    sd, bp = config.obstruction_detection, config.bandpass_filter
    if not (bp.cutoff_short <= sd.obstruction_band_min < sd.obstruction_band_max <= bp.cutoff_long):
        raise ValueError(
            f"obstruction_band [{sd.obstruction_band_min}, {sd.obstruction_band_max}] outside "
            f"passband [{bp.cutoff_short}, {bp.cutoff_long}] (C3)"
        )


def compute_window_features(distance, depth_bp, sw_centers, sw_ratios, window_m):
    """Per-window geometry + profile-spectrum features on the SAME grid as sliding_window_psd.

    shallowing_asymmetry (geometry channel): lopsidedness of the residual toward shallowing,
        zero-mean under symmetric noise of any amplitude, in [-1, 1].
    profile_roughness_ratio (profile-spectrum channel): taken from sw_ratios (already computed
        once in run_downscan) so there is one implementation of the PSD.
    """
    distance = np.asarray(distance, dtype=float)
    depth_bp = np.asarray(depth_bp, dtype=float)
    half = window_m / 2.0
    asym = np.zeros(len(sw_centers))
    for i, c in enumerate(sw_centers):
        m = (distance >= c - half) & (distance < c + half)
        seg = depth_bp[m]
        if seg.size == 0:
            asym[i] = 0.0
            continue
        shallow = np.maximum(0.0, -seg).mean()      # depth_bp < 0 == shallower
        deep = np.maximum(0.0, seg).mean()
        denom = np.abs(seg).mean()
        asym[i] = (shallow - deep) / denom if denom > 0 else 0.0
    return pd.DataFrame({
        "center": np.asarray(sw_centers, dtype=float),
        "shallowing_asymmetry": asym,
        "profile_roughness_ratio": np.asarray(sw_ratios, dtype=float),
    })


from scipy.stats import median_abs_deviation

FEATURES = ("shallowing_asymmetry", "profile_roughness_ratio")
EPS = {"shallowing_asymmetry": 0.02, "profile_roughness_ratio": 0.01}


def feature_scale(values, feature):
    """Single robust scale used in BOTH the limit and the peak_exceedance denominator (nit 3)."""
    mad = float(median_abs_deviation(np.asarray(values, dtype=float)))
    return max(1.4826 * mad, EPS[feature])


def build_limits(clean_feats, population_k):
    limit, scale, median = {}, {}, {}
    for f in FEATURES:
        v = clean_feats[f].to_numpy(float)
        median[f] = float(np.median(v))
        scale[f] = feature_scale(v, f)
        limit[f] = median[f] + population_k * scale[f]
    return {"limit": limit, "scale": scale, "median": median}


def _window_exceedances(feats, limits):
    """Boolean per-window over-limit mask per feature, and standardized exceedance per feature."""
    over, std = {}, {}
    for f in FEATURES:
        v = feats[f].to_numpy(float)
        over[f] = v > limits["limit"][f]
        std[f] = (v - limits["limit"][f]) / limits["scale"][f]
    return over, std


def score_run(run_feats, limits):
    over, std = _window_exceedances(run_feats, limits)
    n = len(run_feats)
    anomalous = over["shallowing_asymmetry"] | over["profile_roughness_ratio"]     # OR
    af = 100.0 * anomalous.sum() / n if n else 0.0
    per_feat_peak = {f: float(std[f].max()) if n else 0.0 for f in FEATURES}
    driving = max(FEATURES, key=lambda f: per_feat_peak[f])
    out = {
        "anomaly_fraction": float(af),
        "peak_exceedance": float(max(per_feat_peak.values())) if n else 0.0,
        "driving_feature": driving,
        "peak_exceedance_asym": per_feat_peak["shallowing_asymmetry"],
        "peak_exceedance_roughness": per_feat_peak["profile_roughness_ratio"],
        "asym_exceedance_pct": 100.0 * over["shallowing_asymmetry"].sum() / n if n else 0.0,
        "roughness_exceedance_pct": 100.0 * over["profile_roughness_ratio"].sum() / n if n else 0.0,
    }
    assert 0.0 <= out["anomaly_fraction"] <= 100.0, "anomaly_fraction out of [0,100] (nit 42)"
    return out


def measured_fp_floor(clean_feats, limits):
    over, _ = _window_exceedances(clean_feats, limits)
    n = len(clean_feats)
    return {f: (100.0 * over[f].sum() / n if n else 0.0) for f in FEATURES}


from itertools import combinations
from scipy.stats import ks_2samp, anderson_ksamp


def comparability_gate(clean_feats_by_segment, population_k, tau):
    """Pool segment clean models iff every feature's MAX pairwise limit gap <= tau (B10).

    Gates on the CONTROL LIMIT (which governs anomaly_fraction's far-right tail), NOT KS D.
    KS D / AD A2 are reported as descriptive effect sizes only (no p-value claim: windows
    overlap ~4x, samples are not i.i.d.).
    """
    segments = list(clean_feats_by_segment)
    per_segment_limits = {
        s: build_limits(clean_feats_by_segment[s], population_k)["limit"] for s in segments
    }
    pooled_all = pd.concat(clean_feats_by_segment.values(), ignore_index=True)
    s_pooled = {f: feature_scale(pooled_all[f].to_numpy(float), f) for f in FEATURES}

    gap, ks_d, ad_a2 = {}, {}, {}
    for f in FEATURES:
        pair_gaps = [
            abs(per_segment_limits[x][f] - per_segment_limits[y][f]) / s_pooled[f]
            for x, y in combinations(segments, 2)
        ]
        gap[f] = float(max(pair_gaps)) if pair_gaps else 0.0
        if len(segments) == 2:
            x, y = segments
            ks_d[f] = float(ks_2samp(clean_feats_by_segment[x][f],
                                     clean_feats_by_segment[y][f]).statistic)
            try:
                ad_a2[f] = float(anderson_ksamp(
                    [clean_feats_by_segment[x][f].to_numpy(),
                     clean_feats_by_segment[y][f].to_numpy()]).statistic)
            except (ValueError, UserWarning):
                ad_a2[f] = float("nan")
        else:
            ks_d[f] = float("nan")
            ad_a2[f] = float("nan")

    pooled = all(gap[f] <= tau for f in FEATURES)
    return {
        "pooled": bool(pooled),
        "per_segment_limits": per_segment_limits,
        "per_feature_limit_gap": gap,
        "tau": float(tau),
        "per_feature_ks_d": ks_d,
        "per_feature_ad_a2": ad_a2,
        "note": "descriptive only — no p-value/distributional claim; windows overlap ~4x",
    }


def clean_ucl(clean_af):
    """n-1-tolerant clean band edge: 2nd-highest segment-out clean anomaly_fraction (max if <3)."""
    if not clean_af:
        return float("nan"), None
    items = sorted(clean_af.items(), key=lambda kv: kv[1], reverse=True)
    forgiven = items[0][0]
    vals = [v for _, v in items]
    ucl = vals[1] if len(vals) >= 3 else vals[0]
    return float(ucl), forgiven


def n_eff(n_windows, sw_window_m, sw_step_m):
    """Effective de-overlapped window count (B8): N * step/window."""
    return float(n_windows) * float(sw_step_m) / float(sw_window_m)


def se_anomaly_fraction(p_pct, n_eff_val):
    p = p_pct / 100.0
    if n_eff_val <= 0:
        return float("nan")
    return 100.0 * float(np.sqrt(max(p * (1.0 - p), 0.0) / n_eff_val))


def dirty_threshold(ucl_pct, min_sep_pp, sensitivity_factor):
    return float(max(sensitivity_factor * ucl_pct, ucl_pct + min_sep_pp))


def bootstrap_clean_ucl(clean_af_by_segment, n_boot=1000, seed=0):
    """CI on clean_ucl: resample segments (outer), runs within a segment (inner), recompute."""
    rng = np.random.default_rng(seed)
    segs = list(clean_af_by_segment)
    boots = []
    for _ in range(n_boot):
        chosen = rng.choice(segs, size=len(segs), replace=True)
        af = {}
        for k, s in enumerate(chosen):
            runs = clean_af_by_segment[s]
            picks = rng.choice(runs, size=len(runs), replace=True)
            for j, v in enumerate(picks):
                af[f"{s}_{k}_{j}"] = float(v)
        boots.append(clean_ucl(af)[0])
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return float(lo), float(hi)


def score_clean_runs(clean_feats_by_run, run_segment, population_k, pooled):
    """PRIMARY = leave-one-SEGMENT-out; secondary = per-run leave-one-out (B9)."""
    run_ids = list(clean_feats_by_run)
    segments = sorted(set(run_segment.values()))

    segment_out = {}
    for seg in segments:
        others = [r for r in run_ids if run_segment[r] != seg]
        if not others:
            for r in [x for x in run_ids if run_segment[x] == seg]:
                segment_out[r] = float("nan")          # only one liner -> not self-scorable
            continue
        model = build_limits(pd.concat([clean_feats_by_run[r] for r in others],
                                       ignore_index=True), population_k)
        for r in [x for x in run_ids if run_segment[x] == seg]:
            segment_out[r] = score_run(clean_feats_by_run[r], model)["anomaly_fraction"]

    per_run_loo = {}
    for r in run_ids:
        others = [x for x in run_ids if x != r]
        if not others:
            per_run_loo[r] = float("nan")
            continue
        model = build_limits(pd.concat([clean_feats_by_run[x] for x in others],
                                       ignore_index=True), population_k)
        per_run_loo[r] = score_run(clean_feats_by_run[r], model)["anomaly_fraction"]

    return {"segment_out": segment_out, "per_run_loo": per_run_loo}


def score_dirty_run(dirty_feats, model_limits):
    return score_run(dirty_feats, model_limits)


def edge_trim_arrays(edge_trim_m, distance, *arrays):
    distance = np.asarray(distance, dtype=float)
    span = distance[-1] - distance[0]
    if span < 2 * edge_trim_m:
        raise ValueError(f"run span {span:.1f} m shorter than 2x edge_trim_m ({2*edge_trim_m} m)")
    keep = (distance >= distance[0] + edge_trim_m) & (distance <= distance[-1] - edge_trim_m)
    return (distance[keep], *[np.asarray(a)[keep] for a in arrays])


def stitch_tiles(csv_paths_in_order, out_csv):
    frames = [pd.read_csv(p, low_memory=False) for p in csv_paths_in_order]
    combined = pd.concat(frames, ignore_index=True)
    combined.to_csv(out_csv, index=False)
    return Path(out_csv)


def ping_spacing_m(ingest_csv, reference_point):
    df = pd.read_csv(ingest_csv, low_memory=False)
    d = path_distance(df["latitude"].values, df["longitude"].values,
                      ref_lat=reference_point.latitude, ref_lon=reference_point.longitude)
    steps = np.diff(d)
    return float(np.median(steps[steps > 0])) if steps.size else float("nan")


def sigma_depth_from_pair(along_a, depth_a, along_b, depth_b, dx=0.5):
    """Empirical single-pass depth uncertainty from two co-located passes (B6)."""
    lo = max(np.min(along_a), np.min(along_b))
    hi = min(np.max(along_a), np.max(along_b))
    grid = np.arange(lo, hi, dx)
    # sort each pass by along-coordinate before interpolation (a reversed pass is descending)
    oa, ob = np.argsort(along_a), np.argsort(along_b)
    da = np.interp(grid, np.asarray(along_a)[oa], np.asarray(depth_a)[oa])
    db = np.interp(grid, np.asarray(along_b)[ob], np.asarray(depth_b)[ob])
    diff = da - db
    robust_spread = 1.4826 * float(median_abs_deviation(diff))
    # registration lag: shift b by +/- a few samples, pick the min-variance offset
    best_lag, best_var = 0, np.var(diff)
    for k in range(-10, 11):
        d = da - np.roll(db, k)
        v = np.var(d[10:-10]) if len(d) > 20 else np.var(d)
        if v < best_var:
            best_var, best_lag = v, k
    return {
        "sigma_depth_cm": robust_spread / np.sqrt(2) * 100.0,
        "mean_diff_cm": float(np.mean(diff)) * 100.0,
        "median_diff_cm": float(np.median(diff)) * 100.0,
        "lag_m": float(best_lag * dx),
    }


def repeatability_table(records):
    df = pd.DataFrame(records)
    clean = df[df["label"] == "clean"]
    cols = ["anomaly_fraction", "abs_shallowing_p95_cm", "run_band_ratio",
            "obstructed_fraction_pct", "n_zones"]
    g = clean.groupby(["segment", "condition"], dropna=False)
    out = g[cols].agg(["mean", "std"])
    out.columns = [f"{c}_{stat}" for c, stat in out.columns]
    if "sigma_depth_cm" in clean.columns:
        out["sigma_depth_cm"] = g["sigma_depth_cm"].mean()
    return out


def _noise_rms_cm(distance, depth_bp, config):
    """RMS of depth_bp band-limited to [cutoff_short, obstruction_band_min) — a roughness proxy (B3)."""
    lo = config.bandpass_filter.cutoff_short
    hi = config.obstruction_detection.obstruction_band_min
    if len(depth_bp) < 8 or hi <= lo:
        return float("nan")
    wl, power = depth_fft(distance, depth_bp)
    band = (wl >= lo) & (wl < hi)
    # Parseval: variance in band ~ integral of one-sided PSD over band frequencies
    dx = distance[1] - distance[0]
    var = power[band].sum() / (2 * dx * len(depth_bp)) if band.any() else 0.0
    return float(np.sqrt(max(var, 0.0))) * 100.0


def build_metrics_row(run_id, segment, condition, label, distance, depth_clean, depth_bp,
                      sw_ratios, zones, ping_spacing, config, survey_datetime,
                      n_windows, n_windows_after_trim, trimmed_length_m):
    distance = np.asarray(distance, float); depth_bp = np.asarray(depth_bp, float)
    track_length = float(distance[-1] - distance[0])
    n_zones = len(zones)
    shallowing = np.maximum(0.0, -depth_bp)             # cm-scale after *100
    row = {
        "run_id": run_id, "segment": segment, "condition": condition, "label": label,
        "ping_spacing_m": float(ping_spacing), "track_length_m": track_length,
        "n_zones": n_zones,
        "mean_offset_cm": float(np.mean([z["mean_offset_m"] for z in zones]) * 100) if n_zones else float("nan"),
        "wmean_offset_cm": (float(sum(z["mean_offset_m"] * z["length_m"] for z in zones)
                                  / sum(z["length_m"] for z in zones) * 100) if n_zones else float("nan")),
        "max_offset_cm": float(max(z["max_offset_m"] for z in zones) * 100) if n_zones else float("nan"),
        "abs_shallowing_p95_cm": float(np.percentile(shallowing, 95) * 100),
        "abs_shallowing_max_cm": float(shallowing.max() * 100),
        "obstructed_fraction_pct": float(sum(z["length_m"] for z in zones) / track_length * 100) if n_zones else 0.0,
        "run_band_ratio": float(np.mean(sw_ratios)) if len(sw_ratios) else float("nan"),
        "mean_depth_m": float(np.mean(depth_clean)),
        "depth_range_m": float(np.max(depth_clean) - np.min(depth_clean)),
        "noise_rms_cm": _noise_rms_cm(distance, depth_bp, config),
        "survey_datetime": survey_datetime,
        "n_windows": int(n_windows), "n_windows_after_trim": int(n_windows_after_trim),
        "trimmed_length_m": float(trimmed_length_m),
    }
    return row


# ---------------------------------------------------------------------------
# Orchestrator (Task 14)
# ---------------------------------------------------------------------------

def _resolve(arg, config, name):
    """Knob precedence: explicit arg > config.tuning.* (> built-in default, already in config)."""
    return arg if arg is not None else getattr(config.tuning, name)


def _truncate_zones(zones, lo, hi):
    """Drop zones fully outside [lo, hi]; truncate straddlers to the retained span (R9)."""
    out = []
    for z in zones:
        s, e = max(z["start_distance_m"], lo), min(z["end_distance_m"], hi)
        if e <= s:
            continue
        z2 = dict(z)
        z2["start_distance_m"], z2["end_distance_m"] = float(s), float(e)
        z2["length_m"] = float(e - s)
        out.append(z2)
    return out


def _provenance(runs_yaml, resolved_files, knobs):
    """params_<ts>.yaml payload: resolved knobs, git SHA, runs.yaml hash, file stats, pkg versions (nit 21)."""
    prov = {"knobs": {k: (float(v) if isinstance(v, (int, float)) else v) for k, v in knobs.items()}}
    try:
        sha = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO_ROOT,
                                      stderr=subprocess.DEVNULL).decode().strip()
        dirty = bool(subprocess.check_output(["git", "status", "--porcelain"], cwd=REPO_ROOT,
                                             stderr=subprocess.DEVNULL).decode().strip())
        prov["git_sha"] = sha + ("-dirty" if dirty else "")
    except Exception:
        prov["git_sha"] = "unknown"
    try:
        prov["runs_yaml_sha256"] = hashlib.sha256(Path(runs_yaml).read_bytes()).hexdigest()
    except Exception:
        prov["runs_yaml_sha256"] = None
    files = {}
    for rid, path in resolved_files.items():
        try:
            st = Path(path).stat()
            files[rid] = {"path": str(path), "st_size": int(st.st_size), "st_mtime": float(st.st_mtime)}
        except OSError:
            files[rid] = {"path": str(path), "st_size": None, "st_mtime": None}
    prov["resolved_files"] = files
    prov["package_versions"] = {"numpy": np.__version__, "scipy": scipy.__version__, "pandas": pd.__version__}
    return prov


def run_tuning_comparison(config, runs_yaml, output_dir="tuning", reingest=False,
                          reference_min_offset_m=None, unlock_holdout=False, edge_trim_m=None,
                          population_k=None, comparability_tau=None, sensitivity_factor=None,
                          min_separation_k=None, min_separation_pp=None, allow_missing=False):
    """Score every registered run against a pooled clean reference model and report a verdict.

    Orchestrates the Task 3-13 helpers end-to-end. The heavy per-run work (ingest, downscan)
    is delegated to module-level ``run_ingest`` / ``run_downscan`` so tests can monkeypatch them.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    fig_dir = output_dir / "figures"
    fig_dir.mkdir(exist_ok=True)

    # --- Step 2: resolve knobs (arg > config.tuning.* > default) ---
    et = _resolve(edge_trim_m, config, "edge_trim_m")
    pk = _resolve(population_k, config, "population_k")
    tau = _resolve(comparability_tau, config, "comparability_tau")
    sf = _resolve(sensitivity_factor, config, "sensitivity_factor")
    msk = _resolve(min_separation_k, config, "min_separation_k")
    msp = min_separation_pp if min_separation_pp is not None else config.tuning.min_separation_pp
    sw_window = config.obstruction_detection.sw_window_m
    sw_step = config.obstruction_detection.sw_step_m

    # --- Step 1: load + validate registry, resolve paths ---
    runs = load_runs(runs_yaml)
    validate_runs(runs, config)
    resolved_files = {r["id"]: (REPO_ROOT / r["path"]) for r in runs}

    # --- Step 3: group into processing units (stitch tiles; keep singletons) ---
    tile_runs, singles = {}, []
    for r in runs:
        if "tile_order" in r:
            tile_runs.setdefault(r["segment"], []).append(r)
        else:
            singles.append(r)

    units = []   # each: dict(id, segment, condition, label, holdout, compare_with, split, members)
    for seg, members in tile_runs.items():
        members = sorted(members, key=lambda m: int(m["tile_order"]))
        units.append({"id": seg, "segment": seg, "condition": None,
                      "label": members[0]["label"], "holdout": False,
                      "compare_with": None, "split": None, "members": members})
    for r in singles:
        units.append({"id": r["id"], "segment": r["segment"], "condition": r.get("condition"),
                      "label": r["label"], "holdout": bool(r.get("holdout")),
                      "compare_with": r.get("compare_with"), "split": r.get("split"),
                      "members": [r]})

    skipped, records = [], []   # records accumulate per-unit processed data
    for u in units:
        try:
            # --- Step 3: ingest each member (reuse cache unless reingest), stitch if multiple ---
            member_csvs, survey_dt, tile_boundaries = [], None, []
            for m in u["members"]:
                run_out = output_dir / m["id"]
                cached = run_out / "01_ingest" / "downscan.csv"
                if cached.exists() and not reingest:
                    member_csvs.append(cached)
                else:
                    ing = run_ingest(resolved_files[m["id"]], run_out, config)
                    member_csvs.append(Path(ing["downscan_csv"]))
                    dr = (ing.get("metadata") or {}).get("date_range")
                    if dr and survey_dt is None:
                        survey_dt = dr[0]
            if len(member_csvs) > 1:
                ds_csv = output_dir / u["id"] / "01_ingest" / "downscan_stitched.csv"
                ds_csv.parent.mkdir(parents=True, exist_ok=True)
                # tile boundaries = cumulative row lengths mapped later; record cut points in distance
                stitch_tiles(member_csvs, ds_csv)
            else:
                ds_csv = member_csvs[0]

            ping_spacing = ping_spacing_m(ds_csv, config.reference_point)

            # --- Step 4: downscan ---
            ds = run_downscan(ds_csv, output_dir / u["id"], config, mode="single")
            distance = np.asarray(ds["distance"], float)
            depth_clean = np.asarray(ds["depth_clean"], float)
            depth_bp = np.asarray(ds["depth_bandpass"], float)
            lat = np.asarray(ds["latitude"], float)
            lon = np.asarray(ds["longitude"], float)
            sw_centers = np.asarray(ds["sw_centers"], float)
            sw_ratios = np.asarray(ds["sw_ratios"], float)
            zones = ds.get("obstruction_zones", [])
            n_windows = len(sw_centers)

            # --- Step 3 (split): crop new_clean halves along the centerline extent ---
            if u["split"] in ("first_half", "second_half"):
                dmid = 0.5 * (distance[0] + distance[-1])
                smask = distance <= dmid if u["split"] == "first_half" else distance > dmid
                wmask = sw_centers <= dmid if u["split"] == "first_half" else sw_centers > dmid
                distance, depth_clean, depth_bp, lat, lon = (distance[smask], depth_clean[smask],
                                                             depth_bp[smask], lat[smask], lon[smask])
                sw_centers, sw_ratios = sw_centers[wmask], sw_ratios[wmask]

            # --- Step 5: edge trim (raises if run too short) ---
            distance, depth_clean, depth_bp, lat, lon = edge_trim_arrays(
                et, distance, depth_clean, depth_bp, lat, lon)
            sw_centers, sw_ratios = edge_trim_arrays(et, sw_centers, sw_ratios)
            zones = _truncate_zones(zones, distance[0], distance[-1])
            trimmed_length = float(distance[-1] - distance[0])

            # --- Step 6: window features + centerline projection ---
            feats = compute_window_features(distance, depth_bp, sw_centers, sw_ratios, sw_window)
            centerline = fit_centerline(lat, lon)
            along = project_to_centerline(lat, lon, centerline)

            records.append({
                "id": u["id"], "segment": u["segment"], "condition": u["condition"],
                "label": u["label"], "holdout": u["holdout"], "compare_with": u["compare_with"],
                "distance": distance, "depth_clean": depth_clean, "depth_bp": depth_bp,
                "along": along, "sw_ratios": sw_ratios, "zones": zones, "feats": feats,
                "ping_spacing": ping_spacing, "survey_dt": survey_dt,
                "n_windows": n_windows, "n_windows_after_trim": len(sw_centers),
                "trimmed_length": trimmed_length, "tile_boundaries": tile_boundaries,
                "centerline_residual_m": centerline["residual_rms_m"],
            })
        except ValueError as e:
            skipped.append({"id": u["id"], "reason": f"too short: {e}"})
        except (FileNotFoundError, OSError) as e:
            if allow_missing:
                skipped.append({"id": u["id"], "reason": "file not found"})
            else:
                raise
        except Exception as e:                          # noqa: BLE001 - surface as skip if permitted
            if allow_missing:
                skipped.append({"id": u["id"], "reason": f"{type(e).__name__}: {e}"})
            else:
                raise

    print(f"used {len(records)} of {len(units)} registered runs")

    # --- scored subsets ---
    scored = [r for r in records if not r["holdout"]]
    clean = [r for r in scored if r["label"] == "clean"]
    dirty = [r for r in scored if r["label"] == "dirty"]
    clean_feats_by_run = {r["id"]: r["feats"] for r in clean}
    run_segment = {r["id"]: r["segment"] for r in clean}

    # --- Step 7: comparability + models ---
    clean_by_seg = {}
    for r in clean:
        clean_by_seg.setdefault(r["segment"], []).append(r["feats"])
    seg_feats = {s: pd.concat(v, ignore_index=True) for s, v in clean_by_seg.items()}
    if len(seg_feats) >= 2:
        gate = comparability_gate(seg_feats, pk, tau)
        pooled = gate["pooled"]
    else:
        gate = {"pooled": True, "note": "single clean segment — nothing to pool"}
        pooled = True
    seg_model = {s: build_limits(f, pk) for s, f in seg_feats.items()}
    universal_model = build_limits(pd.concat(seg_feats.values(), ignore_index=True), pk) if seg_feats else None
    backbone = max(seg_feats, key=lambda s: len(seg_feats[s])) if seg_feats else None

    # --- Step 8: leave-one-out clean scoring + separation limits ---
    loo = score_clean_runs(clean_feats_by_run, run_segment, pk, pooled) if clean else {
        "segment_out": {}, "per_run_loo": {}}
    segment_out = loo["segment_out"]
    ucl, forgiven = clean_ucl(segment_out) if segment_out else (float("nan"), None)
    clean_af_by_seg = {}
    for rid, af in segment_out.items():
        clean_af_by_seg.setdefault(run_segment[rid], []).append(af)
    boot_lo, boot_hi = bootstrap_clean_ucl(clean_af_by_seg, n_boot=1000, seed=0) if clean_af_by_seg else (
        float("nan"), float("nan"))
    mean_windows = float(np.mean([r["n_windows_after_trim"] for r in clean])) if clean else 0.0
    ne = n_eff(mean_windows, sw_window, sw_step)
    derived_msp = msp if msp is not None else (msk * se_anomaly_fraction(ucl, ne) if np.isfinite(ucl) else float("nan"))
    thr = dirty_threshold(ucl, derived_msp, sf) if np.isfinite(ucl) else float("nan")

    # per-run full score dicts (for metrics columns) against the run's scoring model
    def clean_seg_out_model(seg):
        others = [rr for rr in clean if rr["segment"] != seg]
        return build_limits(pd.concat([o["feats"] for o in others], ignore_index=True), pk) if others else None

    not_assessable = []
    scores = {}         # id -> (score_dict, model_scope)
    for r in clean:
        model = clean_seg_out_model(r["segment"])
        if model is None:
            scores[r["id"]] = (score_run(r["feats"], seg_model[r["segment"]]), "self-segment (no other segment)")
        else:
            scores[r["id"]] = (score_run(r["feats"], model), f"segment-out")
    for r in dirty:
        # Step 9: own-segment clean model -> pooled -> not_assessable
        if r["segment"] in seg_model:
            model, scope = seg_model[r["segment"]], f"own-segment:{r['segment']}"
        elif pooled and universal_model is not None:
            model, scope = universal_model, "pooled"
        else:
            not_assessable.append(r["id"])
            continue
        scores[r["id"]] = (score_run(r["feats"], model), scope)

    # --- Step 10-11: metrics rows + scoring columns; sigma_depth per replicate group ---
    metric_rows = []
    for r in scored:
        if r["id"] not in scores:
            continue
        score, scope = scores[r["id"]]
        row = build_metrics_row(
            r["id"], r["segment"], r["condition"], r["label"], r["distance"], r["depth_clean"],
            r["depth_bp"], r["sw_ratios"], r["zones"], r["ping_spacing"], config, r["survey_dt"],
            r["n_windows"], r["n_windows_after_trim"], r["trimmed_length"])
        af = score["anomaly_fraction"]
        ne_run = n_eff(r["n_windows_after_trim"], sw_window, sw_step)
        row.update({
            "anomaly_fraction": af,
            "anomaly_fraction_se": se_anomaly_fraction(af, ne_run),
            "peak_exceedance": score["peak_exceedance"],
            "peak_exceedance_asym": score["peak_exceedance_asym"],
            "peak_exceedance_roughness": score["peak_exceedance_roughness"],
            "driving_feature": score["driving_feature"],
            "asym_exceedance_pct": score["asym_exceedance_pct"],
            "roughness_exceedance_pct": score["roughness_exceedance_pct"],
            "confirms_sensitivity": (af >= thr) if (r["label"] == "dirty" and np.isfinite(thr)) else pd.NA,
            "model_scope": scope,
            "is_loo": r["label"] == "clean",
            "centerline_residual_m": r["centerline_residual_m"],
        })
        metric_rows.append(row)

    # sigma_depth per (segment, condition) clean replicate group
    sigma_by_group = {}
    groups = {}
    for r in clean:
        groups.setdefault((r["segment"], r["condition"]), []).append(r)
    for key, grp in groups.items():
        if len(grp) >= 2:
            a, b = grp[0], grp[1]
            sig = sigma_depth_from_pair(a["along"], a["depth_clean"], b["along"], b["depth_clean"])
            sigma_by_group[key] = sig["sigma_depth_cm"]
        else:
            sigma_by_group[key] = float("nan")
    for row in metric_rows:
        if row["label"] == "clean":
            row["sigma_depth_cm"] = sigma_by_group.get((row["segment"], row["condition"]), float("nan"))

    metrics = pd.DataFrame(metric_rows)
    if not metrics.empty:
        metrics["confirms_sensitivity"] = metrics["confirms_sensitivity"].astype("boolean")
        metrics["condition"] = metrics["condition"].where(metrics["condition"].notna(), other=pd.NA)

    repeatability = repeatability_table(metric_rows) if metric_rows else pd.DataFrame()

    # --- Step 12: verdict ---
    assessable_dirty = [row for row in metric_rows if row["label"] == "dirty"
                        and not (row["run_id"] in not_assessable)]
    separates_assessable = all(row["confirms_sensitivity"] is True for row in assessable_dirty) if assessable_dirty else False
    n_not_assessable = len(not_assessable)
    separates_overall = bool(separates_assessable and n_not_assessable == 0)

    # --- Step 13: reference summary = highest-anomaly dirty run per segment ---
    reference_summary = {}
    for row in metric_rows:
        if row["label"] != "dirty":
            continue
        cur = reference_summary.get(row["segment"])
        if cur is None or row["anomaly_fraction"] > cur[1]:
            reference_summary[row["segment"]] = (row["run_id"], row["anomaly_fraction"])
    reference_summary = {s: rid for s, (rid, _) in reference_summary.items()}

    reference_model = {
        "pooled": pooled, "backbone": backbone, "clean_ucl": ucl, "clean_ucl_forgiven_run": forgiven,
        "clean_ucl_ci": [boot_lo, boot_hi], "min_separation_pp": derived_msp,
        "dirty_threshold": thr, "population_k": pk, "comparability": gate,
        "per_segment_limits": {s: m["limit"] for s, m in seg_model.items()},
    }
    separation_summary = {
        "clean_ucl": ucl, "dirty_threshold": thr, "min_separation_pp": derived_msp,
        "clean_ucl_ci": [boot_lo, boot_hi], "sensitivity_factor": sf,
        "separates_assessable": separates_assessable, "n_not_assessable": n_not_assessable,
        "separates_overall": separates_overall,
    }

    # --- Step 14: figures + outputs + provenance + snapshots ---
    figure_paths = {}   # {segment: png path} — consumed by notebook Section 7
    by_seg_rows = {}
    for r in scored:
        if r["id"] in scores:
            by_seg_rows.setdefault(r["segment"], []).append(r)
    af_lookup = {row["run_id"]: row["anomaly_fraction"] for row in metric_rows}
    for seg, rs in by_seg_rows.items():
        top = max(rs, key=lambda r: af_lookup.get(r["id"], 0.0))
        panels = [{
            "run_id": r["id"], "condition": r["condition"],
            "anomaly_fraction": af_lookup.get(r["id"], float("nan")),
            "along": r["along"], "depth_bp": r["depth_bp"], "zones": r["zones"],
            "featured": r["id"] == top["id"], "tile_boundaries": r["tile_boundaries"],
        } for r in rs]
        out_png = str(fig_dir / f"grid_{seg}.png")
        plot_comparison_grid(panels, out_png, config.dpi, f"segment {seg}")
        figure_paths[seg] = out_png

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    metrics_csv = output_dir / "metrics.csv"
    metrics.to_csv(metrics_csv, index=False)
    metrics_snapshot_csv = output_dir / f"metrics_{ts}.csv"
    metrics.to_csv(metrics_snapshot_csv, index=False)

    knobs = {"edge_trim_m": et, "population_k": pk, "comparability_tau": tau,
             "sensitivity_factor": sf, "min_separation_k": msk, "min_separation_pp": derived_msp}
    params_yaml = output_dir / f"params_{ts}.yaml"
    with open(params_yaml, "w") as f:
        yaml.safe_dump(_provenance(runs_yaml, resolved_files, knobs), f, sort_keys=False)

    snap_dir = output_dir / "snapshots" / ts
    snap_dir.mkdir(parents=True, exist_ok=True)
    for fp in figure_paths.values():
        p = Path(fp)
        if p.exists():
            shutil.copy(p, snap_dir / p.name)
            pdf = p.with_suffix(".pdf")
            if pdf.exists():
                shutil.copy(pdf, snap_dir / pdf.name)

    # --- Step 15: holdout (scored only if unlock_holdout) ---
    holdout = {}
    for r in records:
        if r["holdout"]:
            if unlock_holdout and r["segment"] in seg_model:
                s = score_run(r["feats"], seg_model[r["segment"]])
                holdout[r["id"]] = {"anomaly_fraction": s["anomaly_fraction"], "scored": True}
            else:
                holdout[r["id"]] = {"scored": False, "reason": "locked (pass unlock_holdout)"}

    return {
        "metrics": metrics, "repeatability": repeatability, "reference_model": reference_model,
        "separation_summary": separation_summary, "holdout": holdout,
        "not_assessable": not_assessable, "separates_assessable": separates_assessable,
        "pooled": pooled, "n_not_assessable": n_not_assessable, "separates_overall": separates_overall,
        "reference_summary": reference_summary, "skipped": skipped,
        "metrics_csv": str(metrics_csv), "metrics_snapshot_csv": str(metrics_snapshot_csv),
        "params_yaml": str(params_yaml), "figure_paths": figure_paths,
    }
