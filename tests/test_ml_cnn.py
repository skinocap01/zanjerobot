import json

import numpy as np
import pandas as pd
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("torchvision")

from zanjerobot.ml import cnn, embeddings as E  # noqa: E402


def test_extractor_is_frozen_features_27():
    ext = cnn.load_extractor(random_init_seed=0)
    assert len(ext) == 27 and not ext.training
    assert not any(p.requires_grad for p in ext.parameters())


def test_embed_crops_equals_manual_gap_of_relu4_4():
    ext = cnn.load_extractor(random_init_seed=1)
    crops = np.random.default_rng(0).random((2, 32, 32)).astype(np.float32)
    got = cnn.embed_crops(ext, crops)
    x = torch.from_numpy(crops).unsqueeze(1).repeat(1, 3, 1, 1)
    mean = torch.tensor(cnn.IMAGENET_MEAN).view(1, 3, 1, 1)
    std = torch.tensor(cnn.IMAGENET_STD).view(1, 3, 1, 1)
    with torch.no_grad():
        ref = ext((x - mean) / std).mean((2, 3)).numpy()
    assert got.shape == (2, 512)
    np.testing.assert_allclose(got, ref, rtol=1e-5, atol=1e-6)


def test_load_extractor_refuses_missing_weights(tmp_path):
    with pytest.raises(FileNotFoundError, match="never downloaded"):
        cnn.load_extractor(tmp_path / "none.pth")


def test_load_extractor_refuses_unexpected_weights_file(tmp_path):
    """A .pth that exists and loads fine under torch.load, but is not the expected
    ImageNet VGG19 file (wrong weights, or corrupt), must be refused BEFORE
    load_state_dict -- fail fast rather than after a 20-minute embed."""
    p = tmp_path / "bogus.pth"
    torch.save({"x": torch.zeros(1)}, p)
    with pytest.raises(ValueError) as exc:
        cnn.load_extractor(p)
    assert str(p) in str(exc.value)


def _synth_run(tmp_path):
    rd = tmp_path / "runS"
    (rd / "03_sidescan").mkdir(parents=True)
    (rd / "05_objects").mkdir()
    n_p, n_s = 300, 201
    cols = np.abs(np.arange(n_s) - n_s // 2)
    np.save(rd / "03_sidescan" / "sidescan_corrected.npy",
            np.tile(0.5 + 0.02 * cols, (n_p, 1)).astype(np.float32))
    np.save(rd / "03_sidescan" / "cutoff_range.npy", np.full((n_p, 2), np.nan))
    np.savez(rd / "03_sidescan" / "sidescan_pings.npz",
             lat=33.0 + np.arange(n_p) * 0.05 / 110_574.0, lon=np.full(n_p, -112.0),
             max_ground_range=np.array([10.0]))
    win = pd.DataFrame({"run": ["runS"] * 3, "side": ["port", "starboard", "port"],
                        "ping_start": [40, 100, 40], "ping_end": [60, 120, 60],
                        "samp_start": [10, 150, 10], "ground_range": [3.0, 4.0, 3.0]})
    win.to_csv(rd / "05_objects" / "windows.csv", index=False)
    return rd


def test_embed_run_dedups_keys(tmp_path):
    """embed_run with a test-only random-init extractor writes a valid file set (2
    rows from 3, one duplicate key) -- checked by reading the files directly, since
    random-init weights (weights_sha256: null) are exactly what H1 (load_run_embeddings)
    must now refuse to load."""
    rd = _synth_run(tmp_path)
    n = cnn.embed_run(rd, device="cpu", batch=2, log=lambda *a: None, random_init_seed=0)
    assert n == 2                                   # 3 rows, one duplicate key
    d = rd / "05_objects"
    emb = np.load(d / E.NPY)
    idx = pd.read_csv(d / E.INDEX)
    meta = json.loads((d / E.META).read_text())
    assert len(idx) == 2 and emb.shape == (2, 512) and np.isfinite(emb).all()
    assert list(idx.columns) == E.KEY
    assert meta["weights"].startswith("random-init")
    assert meta["weights_sha256"] is None
    assert meta["windows_csv_sha256"] == E.sha256_file(d / "windows.csv")
    with pytest.raises(E.EmbeddingError, match="weights"):
        E.load_run_embeddings(rd)
