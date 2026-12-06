"""Shared test setup.

The deployed detector became ``model_kind: linear_probe`` + ``feature_set: vgg19`` on
2026-10-04. Most CLI tests build SYNTHETIC hand-feature tables with no VGG19 embeddings
and exercise CV, consensus, thresholds and sidecars — machinery that is the same for every
model kind. They used to inherit ``rf``/``acoustic`` from the shipped
``zanjerobot_config.yaml`` found by ``load_config(None)``'s upward search.

The same holds for ``threshold_policy: fixed`` (deployed 2026-10-04): with it every fold
threshold is one constant, and the tests of threshold SELECTION would pass trivially.

So that the deployment choices do not decide what those tests train, the upward search is
redirected, in tests only, to a copy of the shipped yaml whose ONLY changes are
``objects.model_kind: rf``, ``objects.feature_set: acoustic`` and
``objects.threshold_policy: max_f1``. Everything else (bands, CV, consensus) stays the
shipped values. Not affected: tests that pass
``--config`` / ``--kind`` / ``--feature-set`` explicitly (the linear-probe tests do), and
tests that read the shipped yaml file directly (the dataclass-vs-yaml pin test).
"""
from pathlib import Path

import pytest
import yaml

import zanjerobot.config as _config

SHIPPED = Path(__file__).resolve().parents[1] / "zanjerobot_config.yaml"
HAND_FEATURE_MODEL = {"model_kind": "rf", "feature_set": "acoustic",
                      "threshold_policy": "max_f1"}


@pytest.fixture(scope="session")
def _hand_feature_config(tmp_path_factory):
    raw = yaml.safe_load(SHIPPED.read_text()) or {}
    raw.setdefault("objects", {}).update(HAND_FEATURE_MODEL)
    p = tmp_path_factory.mktemp("config") / "zanjerobot_config.yaml"
    p.write_text(yaml.safe_dump(raw, sort_keys=False))
    return p


@pytest.fixture(autouse=True)
def _tests_default_to_the_hand_feature_model(monkeypatch, _hand_feature_config):
    original = _config._find_config_file

    def find():
        found = original()
        if found is not None and found.resolve() == SHIPPED:
            return _hand_feature_config
        return found

    monkeypatch.setattr(_config, "_find_config_file", find)
