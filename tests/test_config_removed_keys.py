"""`obstruction_detection.sigma_threshold` and `.poly_degree` were removed 2026-09-02.

Neither ever gated single-run detection — that has used the absolute
`shallowing_detector.threshold_m` since the 2026-07-14 detector landed — and
`poly_degree`'s RANSAC trend fit was replaced by the Butterworth bandpass. Both sat in
the dataclass and in `zanjerobot_config.yaml` advertising knobs that turned nothing.

The migration path matters more than the removal: an operator's own
`zanjerobot_config.yaml` may still name them, and loading it must warn rather than crash.
"""
import logging

from zanjerobot.config import PipelineConfig, load_config


def test_removed_obstruction_keys_are_gone_from_the_dataclass():
    od = PipelineConfig().obstruction_detection

    assert not hasattr(od, "sigma_threshold")
    assert not hasattr(od, "poly_degree")


def test_a_config_still_naming_the_removed_keys_loads_and_warns(tmp_path, caplog):
    """An older zanjerobot_config.yaml must keep working — the removed keys are reported
    as unrecognized and skipped, and every surviving key still merges."""
    p = tmp_path / "c.yaml"
    p.write_text(
        "obstruction_detection:\n"
        "  sigma_threshold: 2.0\n"
        "  poly_degree: 3\n"
        "  min_zone_length: 4.0\n"
    )

    with caplog.at_level(logging.WARNING, logger="zanjerobot.config"):
        cfg = load_config(p)

    assert cfg.obstruction_detection.min_zone_length == 4.0, "surviving keys still merge"
    warned = caplog.text
    assert "sigma_threshold" in warned
    assert "poly_degree" in warned


def test_the_shipped_config_names_no_removed_key(tmp_path):
    """zanjerobot_config.yaml itself must not carry them, or every load would warn."""
    from pathlib import Path

    shipped = Path(__file__).resolve().parents[1] / "zanjerobot_config.yaml"
    text = shipped.read_text()

    assert "sigma_threshold" not in text
    assert "poly_degree" not in text
