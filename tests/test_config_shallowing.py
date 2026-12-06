from zanjerobot.config import PipelineConfig, load_config
import yaml


def test_shallowing_detector_defaults():
    cfg = PipelineConfig()
    assert cfg.shallowing_detector.threshold_m == 0.05
    assert cfg.shallowing_detector.min_coherence_length_m == 0.5
    assert cfg.shallowing_detector.window_m == 10.0   # 25 -> 10 on 2026-09-02
    assert not hasattr(cfg.shallowing_detector, "dirty_fraction_threshold")
    assert cfg.shallowing_detector.edge_trim_m == 0.0   # dataclass fallback; operational value in yaml
    assert cfg.shallowing_detector.min_speed_mps == 0.0  # dataclass fallback; operational value in yaml


def test_shallowing_detector_merges_from_yaml(tmp_path):
    p = tmp_path / "c.yaml"
    p.write_text(
        "shallowing_detector:\n"
        "  threshold_m: 0.06\n"
        "  min_coherence_length_m: 0.7\n"
    )
    cfg = load_config(p)
    assert cfg.shallowing_detector.threshold_m == 0.06
    assert cfg.shallowing_detector.min_coherence_length_m == 0.7
    assert cfg.shallowing_detector.window_m == 10.0  # untouched default


def test_sidescan_canal_frame_defaults():
    ss = PipelineConfig().sidescan
    assert ss.canal_frame_enabled is False
    assert ss.canal_pixel_size_m == 0.2
    assert ss.canal_min_speed_mps == 0.25
    assert ss.canal_centerline_geojson is None
    assert ss.canal_smooth_m == 0.4
    assert ss.canal_overlay_egn is True
    assert ss.canal_overlay_pixel_m == 0.3
    assert ss.canal_overlay_max_px == 4000
    assert ss.overlay_track_smooth_window == 51
    assert ss.overlay_track_smooth_order == 2
    assert ss.overlay_tile_max_zoom == 20
    assert ss.overlay_tile_min_zoom is None
    assert ss.overlay_min_speed_mps == 0.50
    assert ss.overlay_gap_max_m == 5.0
    assert ss.overlay_exclude_min_speed_mps == 0.25
    assert ss.overlay_exclude_max_turn_degs == 45.0


def test_sidescan_canal_frame_yaml_override(tmp_path):
    p = tmp_path / "cfg.yaml"
    p.write_text(yaml.safe_dump(
        {"sidescan": {"canal_frame_enabled": True, "canal_pixel_size_m": 0.5}}))
    cfg = load_config(str(p))
    assert cfg.sidescan.canal_frame_enabled is True
    assert cfg.sidescan.canal_pixel_size_m == 0.5
