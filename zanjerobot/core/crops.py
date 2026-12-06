"""Sidescan window crops for a CNN: geometry, float16 round-trip, clip/scale.

Ported unchanged from the tested experiment code (scratch/2026-09-24-vgg19-finetune/
vggft/crops.py, reviewed 2026-09-26), which is what the approved pre-registration v3
froze. Every crop has one orientation on both sides:

    axis 0 = along-track (ping order)     axis 1 = ground range, increasing outward
"""
from pathlib import Path

import numpy as np
from scipy.ndimage import map_coordinates

RASTER = 224
NADIR_BLANK_M = 0.3
CLIP_GLOBAL = (0.25, 2.50)


class RunGeom:
    """One run's corrected sidescan image plus what is needed to resample it."""

    def __init__(self, run_dir):
        run_dir = Path(run_dir)
        d = run_dir / "03_sidescan"
        self.run = run_dir.name
        self.img = np.load(d / "sidescan_corrected.npy", mmap_mode="r")
        self.cut = np.load(d / "cutoff_range.npy")
        g = np.load(d / "sidescan_pings.npz")
        self.mgr = float(np.atleast_1d(g["max_ground_range"])[0])
        self.n_p, self.n_s = self.img.shape
        self.center = self.n_s // 2
        from zanjerobot.core.object_features import cumulative_along_track_m
        self.cum = cumulative_along_track_m(g["lat"], g["lon"])

    def col_of_gr(self, gr, side):
        """Float column index for a ground range on one side (inverse of col_ground_range)."""
        if side == "port":
            return self.center - gr * self.center / self.mgr
        return self.center + gr * (self.n_s - self.center) / self.mgr


class Slab:
    """Monotonic ping-window cache: windows arrive in ping order, so each slab of the
    memory-mapped image is read once instead of once per crop."""

    def __init__(self, geom, span=4000):
        self.g, self.span, self.a, self.b, self.buf = geom, span, -1, -1, None

    def get(self, p_lo, p_hi, c_lo, c_hi):
        if not (self.a <= p_lo and p_hi <= self.b):
            self.a = max(0, p_lo)
            self.b = min(self.g.n_p, max(p_hi, self.a + self.span))
            self.buf = np.asarray(self.g.img[self.a:self.b], np.float32)
        return self.buf[p_lo - self.a:p_hi - self.a, c_lo:c_hi]


def ping_mid(ping_start, ping_end, n_p):
    return min((int(ping_start) + int(ping_end)) // 2, n_p - 1)


def resample_crop(geom, side, cp, ground_range, crop_m, *, raster=RASTER, slab=None):
    """(raster, raster) float32 PRE-CLIP crop centred on ping `cp` and `ground_range`,
    invalid pixels filled with the median of the valid ones (1.0 if none are valid),
    plus the valid fraction."""
    c = float(crop_m)
    d0 = float(geom.cum[cp])
    dt = np.linspace(d0 - c / 2, d0 + c / 2, raster)
    gt = np.linspace(float(ground_range) - c / 2, float(ground_range) + c / 2, raster)
    pf = np.interp(dt, geom.cum, np.arange(geom.n_p))
    on = (gt >= 0.0) & (gt <= geom.mgr)
    cf = geom.col_of_gr(np.clip(gt, 0.0, geom.mgr), side)

    p_lo = max(0, int(np.floor(pf.min())) - 1)
    p_hi = min(geom.n_p, int(np.ceil(pf.max())) + 2)
    c_lo = max(0, int(np.floor(cf.min())) - 1)
    c_hi = min(geom.n_s, int(np.ceil(cf.max())) + 2)
    blk = (slab.get(p_lo, p_hi, c_lo, c_hi) if slab is not None
           else np.asarray(geom.img[p_lo:p_hi, c_lo:c_hi], np.float32))

    PP, GG = np.meshgrid(pf - p_lo, cf - c_lo, indexing="ij")
    samp = map_coordinates(blk, [PP, GG], order=1, mode="nearest")

    side_i = 0 if side == "port" else 1
    pcut = np.interp(pf, np.arange(geom.n_p), geom.cut[:, side_i])[:, None]
    grg = gt[None, :]
    valid = ((samp > 0) & (grg >= NADIR_BLANK_M) & on[None, :]
             & (~np.isfinite(pcut) | (grg <= pcut)))
    med = np.median(samp[valid]) if valid.any() else 1.0
    return np.where(valid, samp, med).astype(np.float32), float(valid.mean())


def f16_roundtrip(x):
    """float32 -> float16 -> float32: the precision the v3 crop cache stored crops at.
    Applied before clipping so pipeline embeddings reproduce v3's."""
    return np.asarray(x, np.float32).astype(np.float16).astype(np.float32)


def clip_scale(x, clip):
    """Clip to [lo, hi] and scale to [0, 1]."""
    lo, hi = clip
    return ((np.clip(x, lo, hi) - lo) / (hi - lo)).astype(np.float32)
