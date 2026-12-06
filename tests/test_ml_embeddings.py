import json

import numpy as np
import pandas as pd
import pytest

from zanjerobot.ml import embeddings as E


def _run(tmp_path, name="runA", keys=((0, "port", 10, 5), (0, "starboard", 20, 150))):
    d = tmp_path / name / "05_objects"
    d.mkdir(parents=True)
    win = pd.DataFrame([{"run": name, "side": s, "ping_start": p, "samp_start": q,
                         "ping_end": p + 10, "ground_range": 3.0} for _, s, p, q in keys])
    win.to_csv(d / "windows.csv", index=False)
    emb = np.arange(len(win) * E.DIM, dtype=np.float32).reshape(len(win), E.DIM)
    E.write_run_embeddings(d, win[E.KEY], emb,
                           {"windows_csv_sha256": E.sha256_file(d / "windows.csv"),
                            "weights_sha256": E.EXPECTED_WEIGHTS_SHA256})
    return tmp_path / name, win, emb


def test_write_then_load_roundtrip(tmp_path):
    rd, win, emb = _run(tmp_path)
    idx, got, meta = E.load_run_embeddings(rd)
    np.testing.assert_array_equal(np.asarray(got), emb)
    assert list(idx.columns) == E.KEY and meta["complete"] is True
    assert all(meta[k] == v for k, v in E.SETTINGS.items())


def test_load_refuses_missing_or_incomplete(tmp_path):
    with pytest.raises(E.EmbeddingError, match="embed-windows"):
        E.load_run_embeddings(tmp_path / "nope")
    rd, _, _ = _run(tmp_path)
    m = rd / "05_objects" / E.META
    meta = json.loads(m.read_text())
    meta["complete"] = False
    m.write_text(json.dumps(meta))
    with pytest.raises(E.EmbeddingError, match="complete"):
        E.load_run_embeddings(rd)


def test_load_refuses_settings_mismatch(tmp_path):
    rd, _, _ = _run(tmp_path)
    m = rd / "05_objects" / E.META
    meta = json.loads(m.read_text())
    meta["crop_m"] = 5.0
    m.write_text(json.dumps(meta))
    with pytest.raises(E.EmbeddingError, match="crop_m"):
        E.load_run_embeddings(rd)


def test_load_refuses_other_weights(tmp_path):
    rd, _, _ = _run(tmp_path)
    m = rd / "05_objects" / E.META
    meta = json.loads(m.read_text())
    meta["weights_sha256"] = "0" * 64
    m.write_text(json.dumps(meta))
    with pytest.raises(E.EmbeddingError, match="weights"):
        E.load_run_embeddings(rd)


def test_load_refuses_null_weights(tmp_path):
    rd, _, _ = _run(tmp_path)
    m = rd / "05_objects" / E.META
    meta = json.loads(m.read_text())
    meta["weights_sha256"] = None
    m.write_text(json.dumps(meta))
    with pytest.raises(E.EmbeddingError, match="random-init"):
        E.load_run_embeddings(rd)


def test_load_refuses_stale_windows_csv(tmp_path):
    rd, win, _ = _run(tmp_path)
    win.assign(ground_range=4.0).to_csv(rd / "05_objects" / "windows.csv", index=False)
    with pytest.raises(E.EmbeddingError, match="stale"):
        E.load_run_embeddings(rd)


def test_attach_normalises_key_types(tmp_path):
    rd, _, emb = _run(tmp_path)
    q = pd.DataFrame({"run": ["runA"], "side": ["starboard"],
                      "ping_start": ["20"], "samp_start": [150.0]})
    out = E.attach_embeddings(q, lambda r: rd, strict=True)
    np.testing.assert_array_equal(out[E.FEATURE_COLS].to_numpy(np.float32)[0], emb[1])


def test_attach_duplicate_keys_share_embedding(tmp_path):
    rd, _, emb = _run(tmp_path)
    q = pd.DataFrame({"run": ["runA"] * 2, "side": ["port"] * 2,
                      "ping_start": [10, 10], "samp_start": [5, 5], "extra": [1, 2]})
    out = E.attach_embeddings(q, lambda r: rd, strict=True)
    a = out[E.FEATURE_COLS].to_numpy(np.float32)
    np.testing.assert_array_equal(a[0], emb[0])
    np.testing.assert_array_equal(a[1], emb[0])
    assert list(out["extra"]) == [1, 2]


def test_attach_strict_raises_on_missing(tmp_path):
    rd, _, _ = _run(tmp_path)
    q = pd.DataFrame({"run": ["runA"], "side": ["port"], "ping_start": [999], "samp_start": [5]})
    with pytest.raises(E.EmbeddingError, match="1 row"):
        E.attach_embeddings(q, lambda r: rd, strict=True)


def test_attach_nonstrict_leaves_nan(tmp_path):
    rd, _, _ = _run(tmp_path)
    q = pd.DataFrame({"run": ["runA", "runA"], "side": ["port", "port"],
                      "ping_start": [10, 999], "samp_start": [5, 5]})
    out = E.attach_embeddings(q, lambda r: rd, strict=False)
    a = out[E.FEATURE_COLS].to_numpy(float)
    assert np.isfinite(a[0]).all() and np.isnan(a[1]).all()


def test_attach_nonstrict_still_refuses_missing_run_file(tmp_path):
    q = pd.DataFrame({"run": ["runB"], "side": ["port"], "ping_start": [10], "samp_start": [5]})
    with pytest.raises(E.EmbeddingError, match="embed-windows"):
        E.attach_embeddings(q, lambda r: tmp_path / "nope", strict=False)


def test_attach_preserves_index_and_rejects_existing_columns(tmp_path):
    rd, _, _ = _run(tmp_path)
    q = pd.DataFrame({"run": ["runA"], "side": ["port"], "ping_start": [10],
                      "samp_start": [5]}, index=[42])
    assert list(E.attach_embeddings(q, lambda r: rd, strict=True).index) == [42]
    with pytest.raises(ValueError, match="already"):
        E.attach_embeddings(q.assign(v000=0.0), lambda r: rd, strict=True)


def test_needs_embeddings_and_passthrough(tmp_path):
    assert E.needs_embeddings(["mean", "v007"]) and not E.needs_embeddings(["mean", "std"])
    q = pd.DataFrame({"run": ["runA"], "mean": [1.0]})
    assert E.with_model_features(q, ["mean"], lambda r: tmp_path, strict=True) is q


def test_with_model_features_joins_for_vgg19_models(tmp_path):
    rd, _, _ = _run(tmp_path)
    q = pd.DataFrame({"run": ["runA"], "side": ["port"], "ping_start": [10], "samp_start": [5]})
    joined = E.with_model_features(q, E.FEATURE_COLS, lambda r: rd, strict=True)
    assert "v000" in joined.columns and "v000" not in q.columns


def test_reembedded_since_training_none_when_unchanged(tmp_path):
    rd, _, _ = _run(tmp_path)
    recorded = E.sha256_file(rd / "05_objects" / E.META)
    model_meta = {"embeddings": {"runA": recorded}}
    assert E.reembedded_since_training(model_meta, "runA", rd) is None


def test_reembedded_since_training_warns_when_the_json_changed(tmp_path):
    rd, _, _ = _run(tmp_path)
    recorded = E.sha256_file(rd / "05_objects" / E.META)
    m = rd / "05_objects" / E.META
    meta = json.loads(m.read_text())
    meta["device"] = "a different value, to change the file's hash"
    m.write_text(json.dumps(meta))
    model_meta = {"embeddings": {"runA": recorded}}

    msg = E.reembedded_since_training(model_meta, "runA", rd)

    assert msg is not None and "runA" in msg and "retrain" in msg


def test_reembedded_since_training_none_for_a_hand_feature_model(tmp_path):
    rd, _, _ = _run(tmp_path)
    assert E.reembedded_since_training({}, "runA", rd) is None
    assert E.reembedded_since_training({"embeddings": {}}, "runA", rd) is None


def test_reembedded_since_training_none_for_a_run_the_model_never_trained_on(tmp_path):
    rd, _, _ = _run(tmp_path)
    model_meta = {"embeddings": {"otherRun": "deadbeef" * 8}}
    assert E.reembedded_since_training(model_meta, "runA", rd) is None


def test_embed_windows_cli_reports_missing_windows_csv(tmp_path):
    from click.testing import CliRunner
    from zanjerobot.cli import main
    (tmp_path / "runX").mkdir()
    res = CliRunner().invoke(main, ["embed-windows", "--run-dir", str(tmp_path / "runX")])
    assert res.exit_code != 0 and "windows.csv" in res.output


def test_train_detector_accepts_new_choices():
    from click.testing import CliRunner
    from zanjerobot.cli import main
    out = CliRunner().invoke(main, ["train-detector", "--help"]).output
    assert "linear_probe" in out and "vgg19" in out
