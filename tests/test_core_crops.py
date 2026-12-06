from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from zanjerobot.core import crops as C

SCRATCH = (Path(__file__).resolve().parents[1] / "scratch" / "2026-09-24-vgg19-finetune")


def synth_geom(n_p=400, n_s=201, mgr=10.0, cut_star=np.nan, zero=False):
    """A RunGeom without files: value = 0.5 + 0.02*|col - center| (brighter outward on
    both sides), independent of ping, so orientation is readable from the crop."""
    g = C.RunGeom.__new__(C.RunGeom)
    g.run, g.n_p, g.n_s, g.mgr = "synth", n_p, n_s, mgr
    g.center = n_s // 2
    cols = np.abs(np.arange(n_s) - g.center)
    img = np.tile(0.5 + 0.02 * cols, (n_p, 1)).astype(np.float32)
    g.img = np.zeros_like(img) if zero else img
    g.cut = np.full((n_p, 2), np.nan)
    g.cut[:, 1] = cut_star
    g.cum = np.arange(n_p) * 0.05
    return g


@pytest.mark.parametrize("side", ["port", "starboard"])
def test_axis1_is_ground_range_outward_axis0_is_along_track(side):
    g = synth_geom()
    crop, f = C.resample_crop(g, side, 200, 5.0, 2.0)
    assert f == 1.0
    assert (np.diff(crop[0]) >= -1e-6).all() and crop[0, -1] > crop[0, 0] + 0.01
    assert np.ptp(crop[:, 50]) < 1e-6


def test_all_invalid_crop_is_constant():
    crop, f = C.resample_crop(synth_geom(zero=True), "port", 200, 3.0, 4.0)
    assert f == 0.0 and (crop == 1.0).all()


def test_f16_roundtrip_matches_float16_storage():
    x = np.array([[0.123456789, 2.3456789]], np.float32)
    np.testing.assert_array_equal(C.f16_roundtrip(x), x.astype(np.float16).astype(np.float32))
    assert C.f16_roundtrip(x).dtype == np.float32


def test_clip_scale_maps_clip_range_to_unit_interval():
    out = C.clip_scale(np.array([0.0, 0.25, 1.375, 2.5, 9.0], np.float32), C.CLIP_GLOBAL)
    np.testing.assert_allclose(out, [0.0, 0.0, 0.5, 1.0, 1.0], atol=1e-7)


@pytest.mark.skipif(not (SCRATCH / "vggft" / "crops.py").exists(),
                    reason="tested experiment code not present")
@pytest.mark.parametrize("cut_star", [np.nan, 6.0])
def test_matches_the_tested_experiment_geometry_exactly(cut_star):
    import importlib.util
    spec = importlib.util.spec_from_file_location("exp_crops", SCRATCH / "vggft" / "crops.py")
    ref = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ref)
    rows = pd.DataFrame({"side": ["port", "starboard", "port", "starboard"],
                         "ping_start": [100, 150, 200, 380], "ping_end": [120, 170, 220, 399],
                         "ground_range": [3.0, 5.5, 1.2, 8.9]})
    g = synth_geom(cut_star=cut_star)
    gr = ref.RunGeom.__new__(ref.RunGeom)
    gr.__dict__.update(g.__dict__)
    for r in rows.itertuples():
        cp = C.ping_mid(r.ping_start, r.ping_end, g.n_p)
        a, fa = C.resample_crop(g, r.side, cp, r.ground_range, 4.0)
        b, fb = ref.resample_crop(gr, r.side, cp, r.ground_range, 4.0)
        np.testing.assert_array_equal(a, b)
        assert fa == fb
