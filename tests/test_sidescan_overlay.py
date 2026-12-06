import numpy as np
from pathlib import Path
from zanjerobot.config import PipelineConfig
from zanjerobot.stages.sidescan import _georectify_and_save


def test_georectify_emits_tiles(tmp_path):
    from zanjerobot.core.geometry import from_local_enu
    lat0, lon0 = 33.5, -111.8
    east = np.linspace(0, 6, 80)
    lat, lon = from_local_enu(east, np.zeros(80), lat0, lon0)
    head = np.full(80, 90.0)
    speed = np.full(80, 0.7)
    max_range = np.full(80, 10.0)
    ss = np.random.default_rng(1).uniform(0.2, 1.0, (80, 61)).astype(np.float32)
    cfg = PipelineConfig()
    cfg.sidescan.overlay_tile_max_zoom = 21
    out = tmp_path / "03_sidescan"; out.mkdir(parents=True)
    figs = tmp_path / "figs"; figs.mkdir()
    res = _georectify_and_save(ss, np.asarray(lat), np.asarray(lon), head,
                               speed, max_range, out, figs, cfg)
    assert res is not None
    assert res["tiles"] is not None
    tiles_dir = Path(res["tiles"]["dir"])
    assert any(tiles_dir.glob(f"{res['tiles']['max_zoom']}/*/*.png"))
    assert len(res["bounds"]) == 2
