import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from zanjerobot.config import PipelineConfig
from zanjerobot.ml import dataset as ds


def _table(**over):
    base = {"run": ["r"] * 4, "side": ["port"] * 4,
            "ping_start": [0, 1, 2, 3], "ping_end": [1, 2, 3, 4],
            "samp_start": [0, 0, 0, 0], "samp_end": [9, 9, 9, 9],
            "centroid_lat": [33.0] * 4, "centroid_lon": [-112.0] * 4,
            "s_along": [0.0, 1.0, 2.0, 3.0],
            "depth": [1.0] * 4, "ground_range": [1.3, 2.3, 3.3, 4.3],
            "n_signed": [0.0, 2.0, 7.4, 7.6],
            "class": ["background", "object", "background", "object"],
            "group": ["r"] * 4}
    for c in ds.ACOUSTIC:
        base.setdefault(c, [1.0, 2.0, 3.0, 4.0])
    base.update(over)
    return pd.DataFrame(base)


def test_inner_filter_drops_the_nadir_band():
    """gr 1.3 goes (nadir); gr 4.3 also goes because its n_signed is 7.6 > 7.5."""
    out = ds.artifact_filter(_table(), min_ground_range_m=2.3,
                             wall_margin_m=1.0, half_width_m=8.5)
    assert list(out["ground_range"]) == [2.3, 3.3]


def test_outer_filter_uses_W_minus_margin_not_ground_range():
    """|n_signed| <= W - wall_margin_m. With W=8.5 and margin=1.0 the limit is exactly
    7.5, so n=7.4 stays and n=7.6 goes — the boundary, not a wide margin."""
    out = ds.artifact_filter(_table(), min_ground_range_m=0.0,
                             wall_margin_m=1.0, half_width_m=8.5)
    assert list(out["n_signed"]) == [0.0, 2.0, 7.4]


def test_outer_filter_keeps_nan_n_signed_and_warns(caplog):
    df = _table(n_signed=[np.nan, np.nan, 2.0, 9.9])
    with caplog.at_level(logging.WARNING, logger="zanjerobot.ml.dataset"):
        out = ds.artifact_filter(df, min_ground_range_m=0.0,
                                 wall_margin_m=1.0, half_width_m=8.5)
    assert len(out) == 3                                # two NaN rows kept, 9.9 dropped
    assert sum("outer (wall) filter is inactive" in r.message
               for r in caplog.records) == 1            # warned exactly once


def test_feature_sets_hold_exactly_the_intended_columns_and_no_provenance():
    assert len(ds.FEATURE_SETS["full"]) == 20
    assert len(ds.FEATURE_SETS["acoustic"]) == 17
    assert ds.FEATURE_SETS["context"] == ["depth", "ground_range", "n_signed"]
    assert set(ds.FEATURE_SETS["acoustic"]).isdisjoint(ds.FEATURE_SETS["context"])
    for name, cols in ds.FEATURE_SETS.items():
        assert set(cols).isdisjoint(ds.PROVENANCE), name
        assert "class" not in cols and "group" not in cols and "label_id" not in cols


def test_feature_matrix_shapes_and_label_encoding():
    df = _table()
    X, y, groups, s = ds.feature_matrix(df, "full")
    assert X.shape == (4, 20)
    assert list(y) == [0, 1, 0, 1]
    assert list(groups) == ["r"] * 4 and list(s) == [0.0, 1.0, 2.0, 3.0]
    with pytest.raises(ValueError, match="feature_set"):
        ds.feature_matrix(df, "nope")


def test_attach_label_ids_object_precedence_and_minus_one(tmp_path):
    big = [[-112.0, 33.0], [-111.99, 33.0], [-111.99, 33.01], [-112.0, 33.01], [-112.0, 33.0]]
    small = [[-111.999, 33.001], [-111.995, 33.001], [-111.995, 33.005],
             [-111.999, 33.005], [-111.999, 33.001]]
    p = tmp_path / "labels.geojson"
    p.write_text(json.dumps({"type": "FeatureCollection", "features": [
        {"type": "Feature", "geometry": {"type": "Polygon", "coordinates": [big]},
         "properties": {"class": "background", "group": "g"}},
        {"type": "Feature", "geometry": {"type": "Polygon", "coordinates": [small]},
         "properties": {"class": "object", "group": "g"}}]}))
    df = _table(centroid_lat=[33.003, 33.008, 34.0, 33.003],
                centroid_lon=[-111.997, -111.995, -111.0, -111.997])
    out = ds.attach_label_ids(df, p)
    assert list(out["label_id"]) == [1, 0, -1, 1]


def test_resolve_half_width_precedence_and_warns_never_raises(tmp_path, caplog):
    cfg = PipelineConfig()
    cfg.sidescan.canal_trim_half_width_m = 8.5
    run = tmp_path / "run"; (run / "03_sidescan").mkdir(parents=True)
    assert ds.resolve_half_width(run, cfg) == (8.5, "config")      # no meta yet
    (run / "03_sidescan" / "canal_trim.json").write_text(
        json.dumps({"centerline_lat": [], "centerline_lon": [], "half_width_m": 8.625}))
    with caplog.at_level(logging.WARNING, logger="zanjerobot.ml.dataset"):
        w, src = ds.resolve_half_width(run, cfg)
    assert (w, src) == (8.625, "canal_trim.json")
    assert any("disagrees with config" in r.message for r in caplog.records)
    assert ds.resolve_half_width(run, cfg, override=7.0) == (7.0, "override")


def test_resolve_half_width_malformed_meta_warns_and_falls_back_to_config(tmp_path, caplog):
    """A canal_trim.json that is valid JSON but has a non-numeric half_width_m must not
    be more fatal than a missing file — warn and fall back to config, never raise."""
    cfg = PipelineConfig()
    cfg.sidescan.canal_trim_half_width_m = 8.5
    run = tmp_path / "run"; (run / "03_sidescan").mkdir(parents=True)
    (run / "03_sidescan" / "canal_trim.json").write_text(
        json.dumps({"centerline_lat": [], "centerline_lon": [], "half_width_m": "N/A"}))
    with caplog.at_level(logging.WARNING, logger="zanjerobot.ml.dataset"):
        w, src = ds.resolve_half_width(run, cfg)
    assert (w, src) == (8.5, "config")
    assert any("not numeric" in r.message for r in caplog.records)


@pytest.mark.parametrize("missing_w", [None, float("nan")])
def test_artifact_filter_disables_outer_filter_for_none_and_nan_half_width(missing_w, caplog):
    """No half_width_m (None, or NaN — the 'unresolved' sentinel) still applies the
    inner filter but drops nothing for the outer one; it warns once and never crashes."""
    with caplog.at_level(logging.WARNING, logger="zanjerobot.ml.dataset"):
        out = ds.artifact_filter(_table(), min_ground_range_m=2.3,
                                 wall_margin_m=1.0, half_width_m=missing_w)
    # inner filter still drops gr=1.3; nothing else is dropped for n_signed
    assert list(out["ground_range"]) == [2.3, 3.3, 4.3]
    assert any("outer (wall) filter is inactive" in r.message for r in caplog.records)


def test_objects_config_defaults_and_yaml_merge():
    cfg = PipelineConfig()
    o = cfg.objects
    # linear_probe + vgg19 since 2026-10-04 (rf + acoustic before): pre-registered test v3
    # passed on tile3's blinded grid. docs/ML/2026-10-04-linear-probe-RESULTS.md.
    assert (o.model_kind, o.feature_set) == ("linear_probe", "vgg19")
    assert (o.min_ground_range_m, o.wall_margin_m) == (1.0, 1.6)
    assert (o.cv_buffer_m, o.cv_blocks) == (7.5, 5)   # 5 blocks = 80/20
    assert (o.threshold_policy, o.threshold_recall) == ("max_f1", 0.8)
    assert (o.min_windows, o.balanced_weights) == (2, False)


def test_objects_artifact_band_defaults_match_the_shipped_yaml():
    """The dataclass defaults ARE the fallback: ``load_config(None)`` searches upward
    for zanjerobot_config.yaml and returns bare defaults when it finds none. A dataclass
    default that drifts from the shipped yaml therefore trains on different artifact
    bands depending on the working directory, silently and with no warning — which is
    exactly what happened when the bands were retuned (2.3/1.0 -> 1.0/1.25) in the yaml
    alone. Pin them together so the two cannot separate again.
    """
    import yaml as _yaml
    shipped = Path(__file__).resolve().parents[1] / "zanjerobot_config.yaml"
    raw = (_yaml.safe_load(shipped.read_text()) or {}).get("objects") or {}
    d = PipelineConfig().objects
    # model_kind is in this list for the same reason as the bands: it is a dataclass
    # default that silently decides WHICH MODEL gets trained when no yaml is found
    # up-tree. Drift between the two is invisible and cwd-dependent.
    for key in ("min_ground_range_m", "wall_margin_m", "model_kind", "feature_set"):
        assert key in raw, f"{shipped.name} must state objects.{key} explicitly"
        want = getattr(d, key)
        got = raw[key] if isinstance(want, str) else float(raw[key])
        expect = want if isinstance(want, str) else pytest.approx(want)
        assert got == expect, (
            f"objects.{key}: zanjerobot_config.yaml has {raw[key]}, ObjectsConfig defaults "
            f"to {want} — they must match or the effective value depends on "
            f"the working directory")


# ---------------------------------------------------------------------------
# Excluded-band flag: recomputed per row, never a CSV column (decision 9)
# ---------------------------------------------------------------------------

def _run_with_bands(tmp_path, ping_ranges, n=500, lat0=33.0, lon0=-112.0):
    """A run dir carrying a ping-geometry sidecar and an excluded-band record."""
    import pandas as pd
    from zanjerobot.core.excluded_bands import ExcludedBands, save_excluded_bands
    from zanjerobot.core.object_features import save_ping_geometry
    m_per_deg_lon = 111_320.0 * np.cos(np.radians(lat0))
    lon = lon0 + np.arange(n) * (1.0 / m_per_deg_lon)      # 1 m per ping, due east
    lat = np.full(n, lat0)
    times = pd.date_range("2026-07-07T20:00:00Z", periods=n, freq="s")
    epoch = pd.DatetimeIndex(times).astype("int64").to_numpy() / 1e9
    (tmp_path / "03_sidescan").mkdir(parents=True, exist_ok=True)
    save_ping_geometry(tmp_path / "03_sidescan", lat=lat, lon=lon,
                       heading=np.full(n, 90.0), depth=np.full(n, 2.0),
                       max_range=np.full(n, 15.0), max_ground_range=15.0)
    if ping_ranges is not None:
        ranges = [(str(times[lo]), str(times[hi - 1])) for lo, hi in ping_ranges]
        save_excluded_bands(tmp_path, ExcludedBands.from_times(epoch, ranges, lat, lon))
    return lat, lon


def test_attach_excluded_band_flags_windows_by_ping_index(tmp_path):
    """features.csv rows carry ping_start/ping_end — an exact key, unlike a metre number."""
    _run_with_bands(tmp_path, [(0, 100)])
    df = _table(run=["newsite"] * 4,
                ping_start=[0, 50, 300, 400], ping_end=[4, 54, 304, 404])
    out = ds.attach_excluded_band(df, tmp_path, run_id="newsite")
    assert list(out["in_excluded_band"]) == [True, True, False, False]


def test_attach_excluded_band_flags_a_window_straddling_the_edge(tmp_path):
    _run_with_bands(tmp_path, [(0, 100)])
    df = _table(run=["newsite"] * 4,
                ping_start=[95, 98, 100, 120], ping_end=[105, 108, 110, 130])
    out = ds.attach_excluded_band(df, tmp_path, run_id="newsite")
    assert list(out["in_excluded_band"]) == [True, True, False, False]


def test_attach_excluded_band_keeps_every_row(tmp_path):
    """It is a flag, not a filter — filtering stays the caller's decision."""
    _run_with_bands(tmp_path, [(0, 500)])
    df = _table(run=["newsite"] * 4, ping_start=[0, 1, 2, 3], ping_end=[4, 5, 6, 7])
    out = ds.attach_excluded_band(df, tmp_path, run_id="newsite")
    assert len(out) == len(df)
    assert out["in_excluded_band"].all()


def test_attach_excluded_band_never_flags_another_runs_rows(tmp_path):
    """Ping indices are only meaningful inside their own run's ping array."""
    _run_with_bands(tmp_path, [(0, 500)])
    df = _table(run=["newsite", "newsite", "other_run", "other_run"],
                ping_start=[0, 1, 2, 3], ping_end=[4, 5, 6, 7])
    out = ds.attach_excluded_band(df, tmp_path, run_id="newsite")
    assert list(out["in_excluded_band"]) == [True, True, False, False]


def test_attach_excluded_band_is_all_false_when_the_run_recorded_none(tmp_path, caplog):
    _run_with_bands(tmp_path, None)
    df = _table(run=["newsite"] * 4, ping_start=[0, 1, 2, 3], ping_end=[4, 5, 6, 7])
    with caplog.at_level(logging.WARNING):
        out = ds.attach_excluded_band(df, tmp_path, run_id="newsite")
    assert not out["in_excluded_band"].any()
    assert "no excluded-band record" in caplog.text.lower()


def test_attach_excluded_band_does_not_leak_into_any_feature_set():
    """The design matrix is an allowlist; a new flag must never become a feature."""
    for cols in ds.FEATURE_SETS.values():
        assert "in_excluded_band" not in cols


def test_residual_features_are_extracted_but_not_trained_on():
    """They remain in the CSV schema so a future pre-registered test needs no
    re-extraction, but they are OUT of every training set: adding them was falsified
    twice (acoustic PR-AUC 0.187 -> 0.175). See the 2026-08-29 decision record."""
    from zanjerobot.core.object_features import FEATURE_COLUMNS
    resid = ["resid_min", "resid_max", "resid_contrast"]
    assert all(c in FEATURE_COLUMNS for c in resid)
    for name, cols in ds.FEATURE_SETS.items():
        assert not set(resid) & set(cols), name
