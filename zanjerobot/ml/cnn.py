"""Frozen ImageNet VGG19 feature extractor: blocks 1-4, relu4_4, global-average-pooled
to 512 numbers per window. The v3 linear probe's features.

torch/torchvision are an OPTIONAL dependency (pip install 'zanjerobot[cnn]'), imported only
inside functions, so the rest of zanjerobot runs without them.
"""
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from zanjerobot.core import crops as C
from zanjerobot.ml import embeddings as E

WEIGHTS_PATH = Path.home() / ".cache" / "torch" / "hub" / "checkpoints" / "vgg19-dcbb9e9d.pth"
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
NODE_END = 27                      # features[:27] ends at features.26 = relu4_4
assert C.NADIR_BLANK_M == E.SETTINGS["nadir_blank_m"]
assert C.RASTER == E.SETTINGS["raster"]
assert list(C.CLIP_GLOBAL) == E.SETTINGS["clip"]


def _torch():
    try:
        import torch
        import torchvision  # noqa: F401
    except ImportError as exc:
        raise ImportError("embed-windows needs PyTorch: pip install 'zanjerobot[cnn]'") from exc
    return torch


def default_device():
    return "mps" if _torch().backends.mps.is_available() else "cpu"


def load_extractor(weights_path=WEIGHTS_PATH, *, device="cpu", random_init_seed=None):
    """VGG19 ``features[:27]``, frozen and in eval mode. ImageNet weights come ONLY from
    the local file; ``random_init_seed`` (tests) uses torchvision's random init instead."""
    torch = _torch()
    from torchvision.models import vgg19
    if random_init_seed is None:
        p = Path(weights_path)
        if not p.exists():
            raise FileNotFoundError(f"VGG19 weights not found at {p}. They are never "
                                    "downloaded; place vgg19-dcbb9e9d.pth there or pass "
                                    "--weights.")
        # Checked BEFORE load_state_dict, so a wrong or corrupt file fails fast (this
        # is the first thing embed_run does) rather than after a 20-minute embed run.
        found = E.sha256_file(p)
        if found != E.EXPECTED_WEIGHTS_SHA256:
            raise ValueError(
                f"{p}: weights sha256 {found} != expected {E.EXPECTED_WEIGHTS_SHA256} "
                "(torchvision VGG19_Weights.IMAGENET1K_V1, vgg19-dcbb9e9d.pth) -- wrong "
                "weights file or corrupt download.")
        m = vgg19(weights=None)
        m.load_state_dict(torch.load(p, map_location="cpu", weights_only=True))
    else:
        torch.manual_seed(int(random_init_seed))
        m = vgg19(weights=None)
    ext = m.features[:NODE_END].eval()
    for q in ext.parameters():
        q.requires_grad_(False)
    return ext.to(device)


def embed_crops(extractor, crops, *, device="cpu"):
    """(n, R, R) float32 crops in [0, 1] -> (n, 512) float32 GAP of relu4_4."""
    torch = _torch()
    x = torch.from_numpy(np.ascontiguousarray(crops, np.float32)).to(device)
    x = x.unsqueeze(1).expand(-1, 3, -1, -1)
    mean = torch.tensor(IMAGENET_MEAN, device=device).view(1, 3, 1, 1)
    std = torch.tensor(IMAGENET_STD, device=device).view(1, 3, 1, 1)
    with torch.no_grad():
        out = extractor((x - mean) / std).mean((2, 3))
    return out.float().cpu().numpy()


def embed_run(run_dir, *, weights_path=WEIGHTS_PATH, device=None, batch=128, log=print,
              random_init_seed=None):
    """Embed every unique-key window of <run_dir>/05_objects/windows.csv and write the
    file set (zanjerobot.ml.embeddings). Returns the number of windows embedded."""
    run_dir = Path(run_dir)
    d = run_dir / "05_objects"
    win_csv = d / "windows.csv"
    if not win_csv.exists():
        raise FileNotFoundError(f"{win_csv} not found — run extract-features --all-windows first")
    w = pd.read_csv(win_csv)
    n_rows = len(w)
    w = w.assign(_k=E.normalised_keys(w)).drop_duplicates("_k")
    w = w.sort_values("ping_start", kind="stable").reset_index(drop=True)
    device = device or default_device()
    ext = load_extractor(weights_path, device=device, random_init_seed=random_init_seed)
    geom = C.RunGeom(run_dir)
    slab = C.Slab(geom)
    emb = np.empty((len(w), E.DIM), np.float32)
    crop_m, raster, clip = E.SETTINGS["crop_m"], E.SETTINGS["raster"], tuple(E.SETTINGS["clip"])
    for a in range(0, len(w), batch):
        part = w.iloc[a:a + batch]
        crops = np.empty((len(part), raster, raster), np.float32)
        for i, r in enumerate(part.itertuples()):
            cp = C.ping_mid(r.ping_start, r.ping_end, geom.n_p)
            crop, _ = C.resample_crop(geom, str(r.side), cp, r.ground_range, crop_m,
                                      raster=raster, slab=slab)
            crops[i] = C.clip_scale(C.f16_roundtrip(crop), clip)
        emb[a:a + len(part)] = embed_crops(ext, crops, device=device)
        if (a // batch) % 50 == 0:
            log(f"  {run_dir.name}: {a + len(part)}/{len(w)} windows embedded")
    weights = (f"random-init seed {random_init_seed}" if random_init_seed is not None
               else "torchvision VGG19_Weights.IMAGENET1K_V1 (local file)")
    meta = {"weights": weights,
            "weights_sha256": (None if random_init_seed is not None
                               else E.sha256_file(weights_path)),
            "device": device, "batch": int(batch),
            "windows_csv_sha256": E.sha256_file(win_csv),
            "windows_csv_rows": int(n_rows),
            "written_at": datetime.now(timezone.utc).isoformat(timespec="seconds")}
    E.write_run_embeddings(d, w[E.KEY], emb, meta)
    return len(w)
