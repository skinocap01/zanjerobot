from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from zanjerobot.config import PipelineConfig, load_config


def test_config_has_tuning_and_window_defaults():
    cfg = PipelineConfig()
    # Sliding-window params now live on obstruction_detection (C4)
    assert cfg.obstruction_detection.sw_window_m == 20.0
    assert cfg.obstruction_detection.sw_step_m == 5.0
    # tuning block defaults (C5b)
    assert cfg.tuning.population_k == 3.0
    assert cfg.tuning.comparability_tau == 0.30
    assert cfg.tuning.sensitivity_factor == 2.0
    assert cfg.tuning.min_separation_k == 3.0
    assert cfg.tuning.min_separation_pp is None      # derived unless pinned
    assert cfg.tuning.edge_trim_m == 15.0            # provisional default (B7)
    # uncertainty block (M4/nit 18)
    assert cfg.uncertainty.sigma_depth_cm is None


def test_config_merges_tuning_from_yaml(tmp_path):
    p = tmp_path / "c.yaml"
    p.write_text("tuning:\n  population_k: 4.0\n  comparability_tau: 0.2\n")
    cfg = load_config(p)
    assert cfg.tuning.population_k == 4.0
    assert cfg.tuning.comparability_tau == 0.2
    assert cfg.tuning.sensitivity_factor == 2.0      # untouched default


def _write_synthetic_downscan_csv(path, n=4000, dx_track=0.1):
    # Straight track heading east; flat 0.5 m bed + one shallow mound near the middle.
    lon = -111.98 + np.arange(n) * (dx_track / 92000.0)   # ~0.1 m per step at 33.5N
    lat = np.full(n, 33.50)
    depth = 0.5 * np.ones(n)
    depth[n // 2 - 40 : n // 2 + 40] -= 0.15               # shallow bump
    pd.DataFrame({
        "latitude": lat, "longitude": lon,
        "gps_altitude": np.zeros(n), "water_depth": depth,
    }).to_csv(path, index=False)


def test_run_downscan_returns_sliding_window_arrays(tmp_path):
    from zanjerobot.stages.downscan import run_downscan
    csv = tmp_path / "downscan.csv"
    _write_synthetic_downscan_csv(csv)
    res = run_downscan(csv, tmp_path / "out", PipelineConfig(), mode="single")
    assert "sw_centers" in res and "sw_ratios" in res
    assert res["sw_centers"].ndim == 1 and res["sw_ratios"].ndim == 1
    assert len(res["sw_centers"]) == len(res["sw_ratios"])
    assert len(res["sw_centers"]) > 0


from zanjerobot.stages import tuning as T


def test_load_and_validate_runs(tmp_path):
    y = tmp_path / "runs.yaml"
    y.write_text(
        "runs:\n"
        "  - {id: c1, path: a.sl3, label: clean, segment: s1, condition: auto}\n"
        "  - {id: d1, path: b.sl3, label: dirty, segment: s1, compare_with: c1}\n"
    )
    runs = T.load_runs(y)
    assert [r["id"] for r in runs] == ["c1", "d1"]
    T.validate_runs(runs, PipelineConfig())  # no raise


def test_validate_runs_rejects_bad_registry():
    cfg = PipelineConfig()
    with pytest.raises(ValueError, match="duplicate"):
        T.validate_runs([{"id": "x", "path": "a", "label": "clean", "segment": "s"},
                         {"id": "x", "path": "b", "label": "clean", "segment": "s"}], cfg)
    with pytest.raises(ValueError, match="label"):
        T.validate_runs([{"id": "x", "path": "a", "label": "muddy", "segment": "s"}], cfg)
    with pytest.raises(ValueError, match="compare_with"):
        T.validate_runs([{"id": "d", "path": "a", "label": "dirty", "segment": "s",
                          "compare_with": "ghost"}], cfg)


def test_validate_runs_rejects_band_outside_passband():
    cfg = PipelineConfig()
    cfg.obstruction_detection.obstruction_band_min = 0.1   # < cutoff_short 0.3
    with pytest.raises(ValueError, match="passband"):
        T.validate_runs([{"id": "x", "path": "a", "label": "clean", "segment": "s"}], cfg)


def test_window_features_zero_mean_under_symmetric_noise():
    dist = np.arange(0, 300, 0.1)
    rng = np.random.default_rng(0)
    bp = rng.normal(0, 0.02, len(dist))            # symmetric noise
    centers = np.arange(20, 280, 5.0)
    ratios = np.zeros_like(centers)
    feats = T.compute_window_features(dist, bp, centers, ratios, window_m=20.0)
    assert list(feats.columns) == ["center", "shallowing_asymmetry", "profile_roughness_ratio"]
    assert len(feats) == len(centers)
    # symmetric noise -> asymmetry near zero regardless of amplitude
    assert abs(feats["shallowing_asymmetry"].mean()) < 0.05


def test_window_features_positive_under_one_sided_shallowing():
    dist = np.arange(0, 300, 0.1)
    bp = np.zeros(len(dist))
    bp[1450:1550] = -0.15                           # one-sided shallowing bump
    centers = np.arange(20, 280, 5.0)
    ratios = np.zeros_like(centers)
    feats = T.compute_window_features(dist, bp, centers, ratios, window_m=20.0)
    near = feats.loc[(feats["center"] > 130) & (feats["center"] < 170), "shallowing_asymmetry"]
    assert (near > 0.5).any()                       # strongly positive where the bump sits


def _flat_feats(n, asym=0.0, rough=0.0, seed=0):
    rng = np.random.default_rng(seed)
    return pd.DataFrame({
        "center": np.arange(n) * 5.0,
        "shallowing_asymmetry": rng.normal(asym, 0.01, n),
        "profile_roughness_ratio": np.clip(rng.normal(rough, 0.01, n), 0, 1),
    })


def test_build_limits_and_degeneracy_guard():
    feats = _flat_feats(500)
    lim = T.build_limits(feats, population_k=3.0)
    for f in T.FEATURES:
        assert lim["scale"][f] >= T.EPS[f]                      # ε floor holds
        assert lim["limit"][f] == pytest.approx(lim["median"][f] + 3.0 * lim["scale"][f])
    # near-constant feature: scale floored to ε, not zero
    const = pd.DataFrame({"center": np.arange(50) * 5.0,
                          "shallowing_asymmetry": np.zeros(50),
                          "profile_roughness_ratio": np.zeros(50)})
    lim2 = T.build_limits(const, population_k=3.0)
    assert lim2["scale"]["shallowing_asymmetry"] == pytest.approx(T.EPS["shallowing_asymmetry"])


def test_score_run_or_combination_and_units():
    clean = _flat_feats(500)
    lim = T.build_limits(clean, population_k=3.0)
    # a run that exceeds ONLY the roughness limit still flags (OR)
    run = _flat_feats(200, seed=1)
    run.loc[:19, "profile_roughness_ratio"] = 0.9                # 20 windows over roughness limit
    s = T.score_run(run, lim)
    assert 0.0 <= s["anomaly_fraction"] <= 100.0
    assert s["anomaly_fraction"] == pytest.approx(20 / 200 * 100, abs=2.0)
    assert s["driving_feature"] == "profile_roughness_ratio"
    assert s["peak_exceedance"] > 0


def test_measured_fp_floor_is_computed():
    clean = _flat_feats(1000)
    lim = T.build_limits(clean, population_k=3.0)
    floor = T.measured_fp_floor(clean, lim)
    for f in T.FEATURES:
        assert 0.0 <= floor[f] <= 100.0


def test_comparability_pools_when_limits_agree():
    # n=1000 (not 400): with only 400 windows the segment-limit estimates are noisy enough
    # that the normalized gap (~0.44, amplified by population_k=3) exceeds tau even for
    # identical distributions. More windows stabilize the limits so genuinely-agreeing
    # segments pool (gap ~0.11 < tau).
    a = _flat_feats(1000, asym=0.0, rough=0.05, seed=1)
    b = _flat_feats(1000, asym=0.0, rough=0.05, seed=2)
    g = T.comparability_gate({"segA": a, "segB": b}, population_k=3.0, tau=0.30)
    assert g["pooled"] is True
    assert set(g["per_feature_limit_gap"]) == set(T.FEATURES)


def test_comparability_splits_when_limits_differ():
    a = _flat_feats(400, rough=0.05, seed=1)
    b = _flat_feats(400, rough=0.60, seed=2)          # very different roughness level
    g = T.comparability_gate({"segA": a, "segB": b}, population_k=3.0, tau=0.30)
    assert g["pooled"] is False
    assert "no p-value" in g["note"]


def test_comparability_k_gt_2_uses_max_gap():
    a = _flat_feats(400, rough=0.05, seed=1)
    b = _flat_feats(400, rough=0.05, seed=2)
    c = _flat_feats(400, rough=0.60, seed=3)          # one outlier segment
    g = T.comparability_gate({"a": a, "b": b, "c": c}, population_k=3.0, tau=0.30)
    assert g["pooled"] is False                        # max pairwise gap fails


def test_clean_ucl_n_minus_1_tolerance():
    # >=3 clean runs -> second-highest is the bar; the max is the forgiven run
    af = {"c1": 1.0, "c2": 2.9, "c3": 3.4}
    ucl, forgiven = T.clean_ucl(af)
    assert ucl == pytest.approx(2.9)
    assert forgiven == "c3"
    # a SECOND high run raises the bar
    af2 = {"c1": 3.3, "c2": 2.9, "c3": 3.4}
    assert T.clean_ucl(af2)[0] == pytest.approx(3.3)
    # <3 runs -> fall back to max
    assert T.clean_ucl({"c1": 1.0, "c2": 4.0})[0] == pytest.approx(4.0)


def test_n_eff_deoverlaps_and_threshold():
    # windows overlap 4x at defaults (20 m window, 5 m step) -> N_eff = N/4
    assert T.n_eff(400, 20.0, 5.0) == pytest.approx(100.0)
    se = T.se_anomaly_fraction(3.0, 100.0)
    assert se > T.se_anomaly_fraction(3.0, 400.0)      # fewer effective windows -> larger SE
    assert T.dirty_threshold(2.9, 4.7, 2.0) == pytest.approx(max(2.0 * 2.9, 2.9 + 4.7))


def test_bootstrap_clean_ucl_returns_interval():
    by_seg = {"mesa": [1.0, 1.2, 0.9, 1.1, 1.3, 1.0], "newclean": [3.4]}
    lo, hi = T.bootstrap_clean_ucl(by_seg, n_boot=200, seed=0)
    assert lo <= hi


def test_segment_out_is_more_conservative_than_per_run_loo():
    # Two segments; segA replicates are internally tight but slightly offset from segB.
    clean_by_run, run_segment = {}, {}
    for i in range(5):
        clean_by_run[f"a{i}"] = _flat_feats(300, rough=0.05, seed=i)
        run_segment[f"a{i}"] = "segA"
    clean_by_run["b0"] = _flat_feats(300, rough=0.09, seed=99)   # lone other-liner realization
    run_segment["b0"] = "segB"
    out = T.score_clean_runs(clean_by_run, run_segment, population_k=3.0, pooled=True)
    assert set(out["segment_out"]) == set(clean_by_run)
    assert set(out["per_run_loo"]) == set(clean_by_run)
    # per-run LOO leaves same-liner siblings in the model -> optimistically LOWER on average
    seg_mean = np.mean([out["segment_out"][r] for r in clean_by_run if run_segment[r] == "segA"])
    loo_mean = np.mean([out["per_run_loo"][r] for r in clean_by_run if run_segment[r] == "segA"])
    assert loo_mean <= seg_mean + 1e-9


def test_edge_trim_drops_both_ends_and_guards_short_runs():
    dist = np.arange(0, 100, 0.1)
    depth = np.arange(len(dist), dtype=float)
    d2, v2 = T.edge_trim_arrays(15.0, dist, depth)
    assert d2[0] >= 15.0 - 1e-9 and d2[-1] <= 100.0 - 15.0 + 1e-9
    assert len(d2) == len(v2)
    with pytest.raises(ValueError, match="shorter than"):
        T.edge_trim_arrays(60.0, dist, depth)          # 2*60 > 100 m run


def test_stitch_tiles_concatenates_in_order(tmp_path):
    paths = []
    for k, base in enumerate([0.0, 10.0, 20.0]):
        p = tmp_path / f"t{k}.csv"
        pd.DataFrame({"latitude": [33.5, 33.5], "longitude": [-112.0, -112.0],
                      "gps_altitude": [0, 0], "water_depth": [base, base + 1]}).to_csv(p, index=False)
        paths.append(p)
    out = T.stitch_tiles(paths, tmp_path / "stitched.csv")
    df = pd.read_csv(out)
    assert len(df) == 6
    assert df["water_depth"].tolist() == [0, 1, 10, 11, 20, 21]     # order preserved


def test_ping_spacing_from_raw_track(tmp_path):
    from zanjerobot.config import ReferencePoint
    n = 500
    lon = -111.98 + np.arange(n) * (0.4 / 92000.0)     # ~0.4 m raw steps
    p = tmp_path / "ing.csv"
    pd.DataFrame({"latitude": np.full(n, 33.5), "longitude": lon,
                  "gps_altitude": np.zeros(n), "water_depth": np.full(n, 0.5)}).to_csv(p, index=False)
    ps = T.ping_spacing_m(p, ReferencePoint())
    assert 0.3 < ps < 0.5                               # recovers raw ~0.4 m, not resample_dx 0.1


def test_centerline_projection_is_direction_consistent():
    from zanjerobot.core.geometry import fit_centerline, project_to_centerline
    n = 500
    lat = np.full(n, 33.50)
    lon = np.linspace(-111.99, -111.97, n)             # straight WE track
    cl = fit_centerline(lat, lon)
    fwd = project_to_centerline(lat, lon, cl)
    rev = project_to_centerline(lat[::-1], lon[::-1], cl)
    # a feature at index i (forward) is the same geographic point as index n-1-i (reversed)
    assert np.allclose(fwd, rev[::-1], atol=1e-6)
    assert cl["residual_rms_m"] < 1.0                  # straight track -> tiny residual


def test_centerline_flags_curvature():
    from zanjerobot.core.geometry import fit_centerline
    t = np.linspace(0, 1, 400)
    lat = 33.50 + 0.01 * np.sin(np.pi * t)             # strongly curved
    lon = np.linspace(-111.99, -111.95, 400)
    cl = fit_centerline(lat, lon)
    assert cl["residual_rms_m"] > 5.0                  # large residual -> PCA axis approximate


def test_sigma_depth_recovers_known_noise_and_is_direction_invariant():
    from zanjerobot.core.geometry import fit_centerline, project_to_centerline
    n = 2000
    lat = np.full(n, 33.50); lon = np.linspace(-111.99, -111.97, n)
    cl = fit_centerline(lat, lon)
    along = project_to_centerline(lat, lon, cl)
    s = along - along[0]
    # Gentle real slope PLUS shared along-track structure. A pure linear ramp cancels under
    # np.roll (constant diff), so it cannot pin the registration lag: with only white noise
    # the min-variance offset is decided by 1/sqrt(N) sampling noise and wanders (seed-dependent).
    # Real bathymetry has along-track structure; the sine below makes mis-registration genuinely
    # raise the difference variance, so lag=0 is the true minimum. sigma is unaffected (the shared
    # bed cancels in the pointwise difference). (Corrected 2026-07-12 during execution.)
    bed = 0.5 + 0.0005 * s + 0.08 * np.sin(2 * np.pi * s / 40.0)
    rng = np.random.default_rng(0); sigma = 0.03       # 3 cm single-pass noise
    a = bed + rng.normal(0, sigma, n)
    b = bed + rng.normal(0, sigma, n)
    res = T.sigma_depth_from_pair(along, a, along[::-1], b[::-1])   # one pass reversed
    assert res["sigma_depth_cm"] == pytest.approx(sigma * 100, abs=1.0)
    assert abs(res["lag_m"]) < 1.0                     # well-registered


def test_repeatability_groups_and_dropna_false():
    recs = [
        {"segment": "mesa", "condition": "auto", "label": "clean", "anomaly_fraction": 1.4,
         "run_band_ratio": 0.1, "obstructed_fraction_pct": 2.0, "n_zones": 1,
         "abs_shallowing_p95_cm": 3.0},
        {"segment": "mesa", "condition": "auto", "label": "clean", "anomaly_fraction": 1.6,
         "run_band_ratio": 0.1, "obstructed_fraction_pct": 2.2, "n_zones": 1,
         "abs_shallowing_p95_cm": 3.1},
        {"segment": "newclean", "condition": None, "label": "clean", "anomaly_fraction": 3.4,
         "run_band_ratio": 0.1, "obstructed_fraction_pct": 3.0, "n_zones": 0,
         "abs_shallowing_p95_cm": 3.0},
    ]
    rt = T.repeatability_table(recs)
    assert "anomaly_fraction_mean" in rt.columns and "anomaly_fraction_std" in rt.columns
    # the condition-less newclean run still appears (dropna=False), with NaN std
    assert ("newclean", np.nan) in [(s, c) for s, c in rt.index] or rt.shape[0] == 2


def test_metrics_row_threshold_independent_and_zero_zone_cases():
    dist = np.arange(0, 200, 0.1)
    depth_clean = 0.5 * np.ones_like(dist)
    depth_bp = np.zeros_like(dist)
    depth_bp[900:1000] = -0.12                          # a shallowing excursion (12 cm)
    sw_ratios = np.full(30, 0.1)
    zones = [{"start_distance_m": 90.0, "end_distance_m": 100.0, "length_m": 10.0,
              "mean_offset_m": 0.10, "max_offset_m": 0.12, "severity": "moderate"}]
    row = T.build_metrics_row("r1", "s1", "auto", "dirty", dist, depth_clean, depth_bp,
                              sw_ratios, zones, ping_spacing=0.4, config=PipelineConfig(),
                              survey_datetime="2025-11-07T18:00:00", n_windows=30,
                              n_windows_after_trim=28, trimmed_length_m=15.0)
    assert row["abs_shallowing_max_cm"] == pytest.approx(12.0, abs=0.5)   # MAD-free peak
    assert row["abs_shallowing_max_cm"] >= row["abs_shallowing_p95_cm"]
    assert row["run_band_ratio"] == pytest.approx(0.1)
    assert row["n_zones"] == 1
    assert row["track_length_m"] == pytest.approx(dist[-1] - dist[0])

    # zero-zone run: offsets NaN, abs_shallowing still defined
    row0 = T.build_metrics_row("r0", "s1", None, "clean", dist, depth_clean, np.zeros_like(dist),
                               sw_ratios, [], 0.4, PipelineConfig(), "2026-02-24T09:00:00",
                               30, 28, 15.0)
    assert np.isnan(row0["mean_offset_cm"])
    assert not np.isnan(row0["abs_shallowing_max_cm"])


def test_severity_colors_shared_and_grid_writes_png(tmp_path):
    from zanjerobot.core import plotting
    from zanjerobot.stages import downscan
    # constant is now module-level and imported by downscan
    assert set(plotting.SEVERITY_COLORS) >= {"significant", "moderate", "minor", "negligible"}
    along = np.linspace(0, 100, 500)
    panels = [
        {"run_id": "c1", "condition": "auto", "anomaly_fraction": 1.5, "along": along,
         "depth_bp": np.zeros_like(along), "zones": [], "featured": False, "tile_boundaries": []},
        {"run_id": "d1", "condition": None, "anomaly_fraction": 40.0, "along": along,
         "depth_bp": -0.1 * (np.abs(along - 50) < 5), "zones":
            [{"start_distance_m": 45, "end_distance_m": 55, "severity": "moderate"}],
         "featured": True, "tile_boundaries": [50.0]},
    ]
    out = tmp_path / "grid_s1.png"
    # PDF companions are OFF by default since 2026-09-02 (Errno 60 stalls on
    # cloud-synced folders), so this asks for one explicitly rather than leaning on
    # the global default — which is what it used to do.
    prev, plotting.SAVE_PDF = plotting.SAVE_PDF, True
    try:
        plotting.plot_comparison_grid(panels, str(out), dpi=80, title="segment s1")
    finally:
        plotting.SAVE_PDF = prev
    assert out.exists() and out.with_suffix(".pdf").exists()


def test_run_tuning_comparison_end_to_end_synthetic(tmp_path, monkeypatch):
    from zanjerobot.stages import tuning as T2
    # registry: 3 clean (2 segments) + 1 dirty, all "present" (we stub ingest+downscan)
    y = tmp_path / "runs.yaml"
    y.write_text(
        "runs:\n"
        "  - {id: ca, path: a.sl3, label: clean, segment: mesa, condition: auto}\n"
        "  - {id: cb, path: b.sl3, label: clean, segment: mesa, condition: auto}\n"
        "  - {id: cn, path: c.sl3, label: clean, segment: newclean}\n"
        "  - {id: dd, path: d.sl3, label: dirty, segment: mesa, compare_with: ca}\n"
    )

    def fake_ingest(path, out, cfg, **kw):
        p = Path(out) / "01_ingest"; p.mkdir(parents=True, exist_ok=True)
        csv = p / "downscan.csv"; _write_synthetic_downscan_csv(csv)
        return {"downscan_csv": csv, "metadata": {"date_range": ["2026-02-24", "2026-02-24"]}}

    def fake_downscan(ds_csv, out, cfg, mode="single", **kw):
        dist = np.arange(0, 400, 0.1)
        dirty = "d.sl3" in str(ds_csv) or "dd" in str(out)
        bp = np.zeros_like(dist)
        if dirty:
            bp[1800:2200] = -0.15                       # strong one-sided shallowing
        centers = np.arange(20, 380, 5.0)
        ratios = np.full(len(centers), 0.5 if dirty else 0.05)
        return {"distance": dist, "depth_clean": 0.5 * np.ones_like(dist),
                "depth_bandpass": bp, "latitude": np.full_like(dist, 33.5),
                "longitude": -111.98 + np.arange(len(dist)) * 1e-6,
                "sw_centers": centers, "sw_ratios": ratios, "obstruction_zones": []}

    monkeypatch.setattr(T2, "run_ingest", fake_ingest, raising=False)
    monkeypatch.setattr(T2, "run_downscan", fake_downscan, raising=False)

    res = T2.run_tuning_comparison(PipelineConfig(), y, output_dir=tmp_path / "tuning",
                                   edge_trim_m=15.0, allow_missing=True)
    assert isinstance(res["metrics"], pd.DataFrame)
    assert set(res["metrics"]["run_id"]) >= {"ca", "cb", "cn", "dd"}
    assert res["separates_overall"] in (True, False)
    assert res["n_not_assessable"] == 0                 # dd is scored against mesa/pooled clean
    # the dirty run scores far above clean
    dd = res["metrics"].set_index("run_id").loc["dd", "anomaly_fraction"]
    ca = res["metrics"].set_index("run_id").loc["ca", "anomaly_fraction"]
    assert dd > ca
    assert Path(res["metrics_csv"]).exists() and Path(res["params_yaml"]).exists()


def test_cli_tune_registered_and_invokes(monkeypatch):
    from click.testing import CliRunner
    from zanjerobot import cli
    called = {}

    def fake_run(config, runs_yaml, **kw):
        called.update(kw); called["runs_yaml"] = runs_yaml
        return {"metrics": pd.DataFrame({"run_id": ["r"], "label": ["clean"],
                                         "anomaly_fraction": [1.0], "segment": ["s"]}),
                "repeatability": pd.DataFrame(), "separation_summary": {},
                "separates_overall": True, "separates_assessable": True, "pooled": True,
                "n_not_assessable": 0, "not_assessable": [], "reference_model": {},
                "reference_summary": {}, "skipped": []}

    monkeypatch.setattr("zanjerobot.stages.tuning.run_tuning_comparison", fake_run)
    r = CliRunner().invoke(cli.main, ["tune", "--population-k", "4.0", "--runs", "runs.yaml"])
    assert r.exit_code == 0, r.output
    assert called["population_k"] == 4.0


def test_comparison_mode_colocates_and_differences_residuals(tmp_path):
    from zanjerobot.stages.downscan import run_downscan
    # baseline run and a run with an added shallow bump over the SAME track
    base = tmp_path / "base.csv"; _write_synthetic_downscan_csv(base)
    df = pd.read_csv(base); df.loc[1960:2040, "water_depth"] -= 0.15
    dirty = tmp_path / "dirty.csv"; df.to_csv(dirty, index=False)
    res = run_downscan(dirty, tmp_path / "out", PipelineConfig(),
                       mode="compare", comparison_csv=base)
    zones = res["obstruction_zones"]
    assert any(z["detection_mode"] == "comparison" for z in zones)
    # a fully non-overlapping baseline is refused
    far = tmp_path / "far.csv"
    d2 = pd.read_csv(base); d2["longitude"] = d2["longitude"] + 1.0    # ~90 km away
    d2.to_csv(far, index=False)
    res2 = run_downscan(dirty, tmp_path / "out2", PipelineConfig(),
                        mode="compare", comparison_csv=far)
    assert res2["obstruction_zones"] == []


def test_comparison_mode_ignores_uniform_water_level_offset(tmp_path):
    # A uniform water-level / draft offset between passes must NOT masquerade as shallowing:
    # differencing the BANDPASS RESIDUALS cancels the DC. (Raw-depth differencing — the old
    # behavior — would flag ~the entire track as one false zone.)
    from zanjerobot.stages.downscan import run_downscan
    base = tmp_path / "base.csv"; _write_synthetic_downscan_csv(base)
    df = pd.read_csv(base); df["water_depth"] += 0.10   # +10 cm level, identical bed
    shifted = tmp_path / "shifted.csv"; df.to_csv(shifted, index=False)
    res = run_downscan(shifted, tmp_path / "out", PipelineConfig(),
                       mode="compare", comparison_csv=base)
    total_flagged_m = sum(z["length_m"] for z in res["obstruction_zones"])
    assert total_flagged_m < 50.0    # residual differencing -> ~0; raw diff would flag ~400 m
