"""Consensus training is the SHIPPED default, and RF's leaf size travels with it.

Measured 2026-09-03 on three independent evaluations, the last of them the blinded
adjudication grid which owes nothing to either annotator's polygons: training only on
windows two annotators label identically beats training on one annotator's full store.
It was implemented as an opt-in CLI flag first, which meant the decision was made but not
shipped — the default path still trained on one store.

The two settings are COUPLED and must move together:

| training set | min_samples_leaf | grid PR-AUC |
|---|---|---|
| consensus | 5 | **0.362** |
| consensus | 1 | 0.336 |
| full | 1 | 0.314 |
| full | 5 | 0.301 |

`leaf=5` wins on consensus (+0.026, Bonferroni-corrected +0.002..+0.049) because consensus
training has 422 object rows against the full store's 1,563, so fully-grown trees overfit.
On the FULL store the same setting trends negative. Shipping one without the other lands on
a worse cell than either default.
"""
import json

import pytest
from click.testing import CliRunner

from pathlib import Path

from zanjerobot.config import PipelineConfig, load_config

# Resolved from THIS FILE, never from the cwd. `load_config(SHIPPED_YAML)` passes
# when pytest runs from the repo root and silently falls back to dataclass defaults
# when it runs from anywhere else — so the test would assert the shipped yaml's values
# against a config that never read it. Matches test_ml_dataset.py's shipped-yaml check.
SHIPPED_YAML = Path(__file__).resolve().parents[1] / "zanjerobot_config.yaml"
from zanjerobot.ml import model as ml


def test_dataclass_default_is_no_consensus_so_a_missing_yaml_cannot_silently_filter():
    """`load_config(None)` falls back to these defaults. A path baked in here would try
    to consensus-filter against a store that may not exist wherever the code is run."""
    assert PipelineConfig().objects.consensus_with is None


def test_shipped_yaml_turns_consensus_ON():
    cfg = load_config(SHIPPED_YAML)

    assert cfg.objects.consensus_with == "labels/by_annotator/mz.geojson"


def test_shipped_yaml_pairs_it_with_the_leaf_size_it_was_measured_with():
    """The coupling in this module's docstring. Consensus at leaf=1 leaves 0.026 on the
    table; leaf=5 on the full store is worse than leaf=1."""
    cfg = load_config(SHIPPED_YAML)

    assert cfg.objects.consensus_with is not None
    assert cfg.objects.rf_min_samples_leaf == 5


def test_rf_min_samples_leaf_actually_reaches_the_forest():
    """A config value that never arrives at the estimator is decoration."""
    pipe = ml.make_model("rf", rf_min_samples_leaf=7)

    assert pipe.named_steps["clf"].min_samples_leaf == 7


def test_rf_leaf_default_is_one_so_nothing_changes_for_callers_that_do_not_ask():
    assert ml.make_model("rf").named_steps["clf"].min_samples_leaf == 1


def test_the_leaf_setting_does_not_leak_into_the_linear_models():
    """lda and logreg have no such knob; passing it must not raise or be ignored loudly."""
    for kind in ("lda", "logreg"):
        pipe = ml.make_model(kind, rf_min_samples_leaf=7)
        assert not hasattr(pipe.named_steps["clf"], "min_samples_leaf")


def test_fit_calibrated_forwards_the_leaf_size(monkeypatch):
    import numpy as np
    from zanjerobot.ml import cv

    seen = {}
    real = ml.make_model

    def spy(kind, **kw):
        seen.update(kw)
        return real(kind, **kw)

    monkeypatch.setattr(ml, "make_model", spy)
    rng = np.random.default_rng(0)
    n = 200
    y = (np.arange(n) // 20) % 3 == 0
    X = rng.normal(size=(n, 3)) + y[:, None] * 2.0
    import pandas as pd
    df = pd.DataFrame({"s_along": np.arange(n, dtype=float), "group": ["r"] * n})
    split = cv.make_splitter(df, buffer_m=0.0, n_blocks=3, mode="block")

    ml.fit_calibrated(X, y.astype(int), split, kind="rf", rf_min_samples_leaf=9)

    assert seen.get("rf_min_samples_leaf") == 9


# --------------------------------------------------------------------------------
# CLI wiring. These use the synthetic corpus from test_ml_cli, plus a second store
# that agrees with it, so consensus filtering has something real to do.
# --------------------------------------------------------------------------------
from tests.test_ml_cli import _synthetic_features  # noqa: E402


def _second_store(labels_path, out, drop_last=1):
    """A store agreeing with `labels_path` except that it omits its last N objects,
    and blankets everything in background so nothing is 'uncovered'."""
    import json as _json
    gj = _json.loads(labels_path.read_text())
    feats = list(gj["features"])
    keep = feats[:-drop_last] if drop_last else feats
    blanket = {"type": "Feature", "properties": {"class": "background", "group": "r"},
               "geometry": {"type": "Polygon", "coordinates": [[
                   [-112.01, 32.99], [-111.99, 32.99], [-111.99, 33.02],
                   [-112.01, 33.02], [-112.01, 32.99]]]}}
    out.write_text(_json.dumps({"type": "FeatureCollection",
                                "features": [blanket] + keep}))
    return out


def _train(tmp_path, *extra, cfg=None):
    feats, labels = _synthetic_features(tmp_path)
    second = _second_store(labels, tmp_path / "second.geojson")
    out = tmp_path / "m.joblib"
    args = ["train-detector", "--features", str(feats), "--labels", str(labels),
            "--out", str(out), "--half-width-m", "8.5", *extra]
    if cfg:
        args += ["--config", str(cfg)]
    return CliRunner().invoke(__import__("zanjerobot.cli", fromlist=["main"]).main, args), out, second


def _cfg(tmp_path, **objects):
    import yaml as _yaml
    p = tmp_path / "cfg.yaml"
    # The synthetic tables carry hand features only, no VGG19 embeddings; the dataclass
    # default feature_set is vgg19 since 2026-10-04, so state the hand set explicitly.
    objects.setdefault("feature_set", "acoustic")
    p.write_text(_yaml.safe_dump({"objects": objects}))
    return p


def test_config_consensus_with_is_honoured_without_the_flag(tmp_path):
    """The whole point of this change: consensus happens by DEFAULT, not only when
    someone remembers to type --consensus-with."""
    feats, labels = _synthetic_features(tmp_path)
    second = _second_store(labels, tmp_path / "second.geojson")
    cfg = _cfg(tmp_path, consensus_with=str(second), model_kind="lda")
    out = tmp_path / "m.joblib"

    r = CliRunner().invoke(__import__("zanjerobot.cli", fromlist=["main"]).main,
                           ["train-detector", "--features", str(feats),
                            "--labels", str(labels), "--out", str(out),
                            "--half-width-m", "8.5", "--config", str(cfg)])

    assert r.exit_code == 0, r.output
    meta = json.loads(out.with_suffix(".json").read_text())
    assert meta["consensus_with"] == str(second)
    assert meta["consensus"] is not None
    assert "consensus with" in r.output


def test_no_consensus_flag_disables_a_configured_store(tmp_path):
    feats, labels = _synthetic_features(tmp_path)
    second = _second_store(labels, tmp_path / "second.geojson")
    cfg = _cfg(tmp_path, consensus_with=str(second), model_kind="lda")
    out = tmp_path / "m.joblib"

    r = CliRunner().invoke(__import__("zanjerobot.cli", fromlist=["main"]).main,
                           ["train-detector", "--features", str(feats),
                            "--labels", str(labels), "--out", str(out),
                            "--half-width-m", "8.5", "--config", str(cfg),
                            "--no-consensus"])

    assert r.exit_code == 0, r.output
    meta = json.loads(out.with_suffix(".json").read_text())
    assert meta["consensus_with"] is None and meta["consensus"] is None


def test_a_configured_store_that_does_not_exist_is_a_LOUD_error(tmp_path):
    """Silently falling back to full training is the exact confusion this change
    exists to end — a configured default must never quietly not happen."""
    feats, labels = _synthetic_features(tmp_path)
    cfg = _cfg(tmp_path, consensus_with=str(tmp_path / "missing.geojson"),
               model_kind="lda")

    r = CliRunner().invoke(__import__("zanjerobot.cli", fromlist=["main"]).main,
                           ["train-detector", "--features", str(feats),
                            "--labels", str(labels), "--out", str(tmp_path / "m.joblib"),
                            "--half-width-m", "8.5", "--config", str(cfg)])

    assert r.exit_code != 0
    assert "missing.geojson" in r.output
    assert "--no-consensus" in r.output, "must say how to opt out"


def test_the_flag_overrides_the_configured_store(tmp_path):
    feats, labels = _synthetic_features(tmp_path)
    a = _second_store(labels, tmp_path / "a.geojson")
    b = _second_store(labels, tmp_path / "b.geojson", drop_last=2)
    cfg = _cfg(tmp_path, consensus_with=str(a), model_kind="lda")
    out = tmp_path / "m.joblib"

    r = CliRunner().invoke(__import__("zanjerobot.cli", fromlist=["main"]).main,
                           ["train-detector", "--features", str(feats),
                            "--labels", str(labels), "--out", str(out),
                            "--half-width-m", "8.5", "--config", str(cfg),
                            "--consensus-with", str(b)])

    assert r.exit_code == 0, r.output
    assert json.loads(out.with_suffix(".json").read_text())["consensus_with"] == str(b)


def test_the_sidecar_records_the_leaf_size_that_was_used(tmp_path):
    feats, labels = _synthetic_features(tmp_path)
    cfg = _cfg(tmp_path, model_kind="rf", rf_min_samples_leaf=4)
    out = tmp_path / "m.joblib"

    r = CliRunner().invoke(__import__("zanjerobot.cli", fromlist=["main"]).main,
                           ["train-detector", "--features", str(feats),
                            "--labels", str(labels), "--out", str(out),
                            "--half-width-m", "8.5", "--config", str(cfg)])

    assert r.exit_code == 0, r.output
    assert json.loads(out.with_suffix(".json").read_text())["rf_min_samples_leaf"] == 4
