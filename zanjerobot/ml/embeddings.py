"""Per-run VGG19 window embeddings: file format, staleness checks, and the key join.

One file set per run, next to windows.csv (spec 2026-09-29 §3):

    05_objects/embeddings_vgg19.npy         float32 (n, 512)
    05_objects/embeddings_vgg19_index.csv   run, side, ping_start, samp_start (row order of .npy)
    05_objects/embeddings_vgg19.json        settings + provenance; written LAST, complete=True

No torch here: training and scoring on existing embeddings need only numpy/pandas.
Only `embed-windows` (zanjerobot.ml.cnn) needs torch.
"""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

DIM = 512
FEATURE_COLS = [f"v{i:03d}" for i in range(DIM)]
_COLSET = frozenset(FEATURE_COLS)
KEY = ["run", "side", "ping_start", "samp_start"]
NPY, INDEX, META = "embeddings_vgg19.npy", "embeddings_vgg19_index.csv", "embeddings_vgg19.json"
# What pre-registration v3 froze (2026-09-27). An embedding file made with anything
# else is refused, never silently joined.
SETTINGS = {"layer": "relu4_4", "node": "features.26", "dim": DIM, "crop_m": 4.0,
            "raster": 224, "clip": [0.25, 2.5], "nadir_blank_m": 0.3,
            "float16_roundtrip": True}
# torchvision VGG19_Weights.IMAGENET1K_V1 (vgg19-dcbb9e9d.pth) -- the weights v3 used
# and every existing embedding file records. An embedding file whose weights_sha256
# does not match this (another .pth, or the test-only random-init path, which records
# null) is refused, never silently joined -- see load_run_embeddings.
EXPECTED_WEIGHTS_SHA256 = "dcbb9e9dad569fff7a846263a77324fc34978fea2bfb039c012d710e1776ae44"


class EmbeddingError(ValueError):
    """An embedding file is missing, incomplete, stale, or made with other settings."""


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def normalised_keys(df):
    """Window keys with dtypes normalised: run/side as str, ping/sample as int."""
    return list(zip(df["run"].astype(str), df["side"].astype(str),
                    pd.to_numeric(df["ping_start"]).astype(np.int64),
                    pd.to_numeric(df["samp_start"]).astype(np.int64)))


def needs_embeddings(feature_names):
    return any(c in _COLSET for c in feature_names)


def write_run_embeddings(objects_dir, index_df, emb, meta):
    """Write the file set. The .json is removed first and written LAST with
    complete=True, so an interrupted write can never be read."""
    objects_dir = Path(objects_dir)
    emb = np.asarray(emb, np.float32)
    if emb.shape != (len(index_df), DIM):
        raise ValueError(f"embedding shape {emb.shape} != ({len(index_df)}, {DIM})")
    mp = objects_dir / META
    if mp.exists():
        mp.unlink()
    np.save(objects_dir / NPY, emb)
    index_df[KEY].to_csv(objects_dir / INDEX, index=False)
    mp.write_text(json.dumps({**SETTINGS, **meta, "n": int(len(index_df)),
                              "complete": True}, indent=1))


def load_run_embeddings(run_dir):
    """``(index_df, emb, meta)`` for one run, after every check in spec §3."""
    d = Path(run_dir) / "05_objects"
    mp = d / META
    if not mp.exists():
        raise EmbeddingError(f"{mp} not found — build it first: "
                             f"zanjerobot embed-windows --run-dir {run_dir}")
    meta = json.loads(mp.read_text())
    if not meta.get("complete"):
        raise EmbeddingError(f"{mp} is not marked complete — re-run embed-windows")
    diff = {k: (meta.get(k), v) for k, v in SETTINGS.items() if meta.get(k) != v}
    if diff:
        raise EmbeddingError(f"{mp} was made with other settings {diff} "
                             "(file, expected) — re-run embed-windows")
    recorded_weights = meta.get("weights_sha256")
    if recorded_weights != EXPECTED_WEIGHTS_SHA256:
        shown = recorded_weights if recorded_weights else "none — random-init test weights"
        raise EmbeddingError(
            f"{mp} was made with other weights (recorded weights_sha256: {shown}, "
            f"expected {EXPECTED_WEIGHTS_SHA256}) — re-run embed-windows with the "
            "ImageNet VGG19 weights.")
    win = d / "windows.csv"
    recorded = meta.get("windows_csv_sha256")
    if not recorded or not win.exists() or sha256_file(win) != recorded:
        raise EmbeddingError(f"{mp} is stale or unverifiable: {win} changed (or is "
                             "missing) since it was embedded — re-run embed-windows")
    emb = np.load(d / NPY, mmap_mode="r")
    idx = pd.read_csv(d / INDEX)
    if emb.shape != (meta["n"], DIM) or len(idx) != meta["n"]:
        raise EmbeddingError(f"{d / NPY}: shape {emb.shape} / index {len(idx)} rows "
                             f"disagree with n={meta['n']}")
    return idx, emb, meta


def attach_embeddings(df, run_dir_for, *, strict):
    """``df`` plus the 512 FEATURE_COLS joined by window key, run by run.

    strict=True (training): any row whose key has no embedding raises.
    strict=False (scoring): such rows get NaN and stay unscored, exactly like
    non-finite hand features. In BOTH modes, a run whose embedding file is
    missing, incomplete, stale, or made with other settings raises
    ``EmbeddingError`` (see ``load_run_embeddings``) — re-run embed-windows;
    ``strict`` only governs missing keys inside an otherwise-valid file. The
    result keeps ``df``'s index and row order.
    """
    clash = [c for c in FEATURE_COLS if c in df.columns]
    if clash:
        raise ValueError(f"df already has embedding column(s) {clash[:3]}…")
    out = np.full((len(df), DIM), np.nan, np.float32)
    hit = np.zeros(len(df), bool)
    runs = df["run"].astype(str).to_numpy()
    keys = normalised_keys(df)
    for r in pd.unique(runs):
        idx, emb, _ = load_run_embeddings(run_dir_for(r))
        pos = {k: i for i, k in enumerate(normalised_keys(idx))}
        rows = np.where(runs == r)[0]
        pairs = [(j, pos[keys[j]]) for j in rows if keys[j] in pos]
        if pairs:
            j, i = (np.asarray(v) for v in zip(*pairs))
            out[j] = np.asarray(emb[i])
            hit[j] = True
    missing = int((~hit).sum())
    if strict and missing:
        raise EmbeddingError(f"{missing} row(s) have no embedding (e.g. key "
                             f"{keys[int(np.argmin(hit))]}) — re-run embed-windows for "
                             "that run, after extract-features")
    return pd.concat([df, pd.DataFrame(out, columns=FEATURE_COLS, index=df.index)], axis=1)


def reembedded_since_training(model_meta, run, run_dir):
    """``None``, or a one-line warning that ``run`` was re-embedded after
    ``model_meta``'s model was trained.

    The model sidecar's ``"embeddings"`` key (written by ``train-detector``) records,
    per training run, the sha256 of that run's ``05_objects/embeddings_vgg19.json`` AT
    TRAINING TIME. Comparing it against the file's CURRENT hash tells whether the
    embeddings backing this run have moved on since training -- e.g. re-embedded with
    updated weights or a re-extracted window table -- in which case a score computed
    now no longer exactly reflects what the model learned on.

    ``model_meta.get("embeddings")`` is ``None``/missing for a hand-feature model, and
    a run this model never trained on is simply absent from the dict: both cases return
    ``None`` -- there is nothing to have drifted from. This is a WARNING, never a
    refusal: scoring proceeds either way.
    """
    recorded = (model_meta.get("embeddings") or {}).get(str(run))
    if recorded is None:
        return None
    p = Path(run_dir) / "05_objects" / META
    current = sha256_file(p) if p.exists() else None
    if current != recorded:
        return (f"run {run} was re-embedded after this model was trained; its scores "
                "may differ slightly from the features the model learned on — retrain "
                "the model to be exact.")
    return None


def with_model_features(df, feature_names, run_dir_for, *, strict):
    """``df`` unchanged when the model needs no embeddings; else joined (above)."""
    if not needs_embeddings(feature_names):
        return df
    return attach_embeddings(df, run_dir_for, strict=strict)
