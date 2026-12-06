"""`train-detector --consensus-with` — train only where two annotators agree.

The flag exists because of a measurement, not a preference: holding the evaluation set
fixed and varying only the training labels, the consensus subset beat one annotator's full
store by +0.208 (lda) / +0.225 (logreg), and still tied or beat it on the OTHER annotator's
store — the test biased against it.

What these tests pin is the part that is easy to get quietly wrong: a window the second
store never covered is UNADJUDICATED, not a confirmed negative, and must be counted apart
from a real disagreement. Conflating the two would both poison training and overstate how
much the annotators actually disagree.
"""
import json

import numpy as np
import pandas as pd
import pytest
from click.testing import CliRunner

from zanjerobot.cli import main
from zanjerobot.ml import dataset as ds

N = 600
COVERED = 500          # second store's background polygon stops here
DISPUTED_CLUMP = 300   # this clump is object in store A, background in store B


def _lat(i):
    return 33.0 + 1e-5 * i


def _ring(lo_i, hi_i):
    lo, hi = _lat(lo_i) - 1e-6, _lat(hi_i) + 1e-6
    return [[-112.001, lo], [-111.999, lo], [-111.999, hi], [-112.001, hi], [-112.001, lo]]


def _feat(cls, ring):
    return {"type": "Feature", "properties": {"class": cls, "group": "r"},
            "geometry": {"type": "Polygon", "coordinates": [ring]}}


@pytest.fixture
def corpus(tmp_path):
    """600 windows, an object clump every 30 along s, and a SECOND store that:
       * agrees on every clump it covers,
       * calls the clump at s=300 BACKGROUND      -> disputed,
       * draws nothing at all beyond s=500        -> uncovered.
    """
    rng = np.random.default_rng(0)
    s = np.arange(N, dtype=float)
    y = ((s.astype(int) // 10) % 3 == 0).astype(int)
    data = {"run": ["r"] * N, "side": ["port"] * N,
            "ping_start": np.arange(N) * 4, "ping_end": np.arange(N) * 4 + 8,
            "samp_start": [100] * N, "samp_end": [288] * N,
            "centroid_lat": [_lat(i) for i in range(N)], "centroid_lon": [-112.0] * N,
            "s_along": s, "depth": rng.normal(1.5, 0.1, N), "ground_range": [3.3] * N,
            "n_signed": rng.normal(0.0, 2.0, N),
            "class": np.where(y == 1, "object", "background"), "group": ["r"] * N}
    for c in ds.ACOUSTIC:
        data[c] = rng.normal(size=N) + y * 2.0
    feats = tmp_path / "features.csv"
    pd.DataFrame(data).to_csv(feats, index=False)

    starts = [k for k in np.where(np.diff(np.concatenate([[0], y])) == 1)[0]]
    a = tmp_path / "a.geojson"
    a.write_text(json.dumps({"type": "FeatureCollection",
                             "features": [_feat("object", _ring(k, k + 9))
                                          for k in starts]}))
    b_feats = [_feat("background", _ring(0, COVERED - 1))]
    b_feats += [_feat("object", _ring(k, k + 9))
                for k in starts if k < COVERED and k != DISPUTED_CLUMP]
    b = tmp_path / "b.geojson"
    b.write_text(json.dumps({"type": "FeatureCollection", "features": b_feats}))
    return feats, a, b


def _run(feats, labels, out, *extra):
    return CliRunner().invoke(main, ["train-detector", "--features", str(feats),
                                     "--labels", str(labels), "--out", str(out),
                                     "--half-width-m", "8.5", *extra])


def test_consensus_shrinks_the_corpus_and_records_it_in_the_sidecar(corpus, tmp_path):
    feats, a, b = corpus
    out = tmp_path / "m.joblib"

    r = _run(feats, a, out, "--consensus-with", str(b))

    assert r.exit_code == 0, r.output
    meta = json.loads(out.with_suffix(".json").read_text())
    assert meta["consensus_with"] == str(b)
    c = meta["consensus"]
    assert c["rows_in"] == N
    assert c["rows_out"] == c["agreed_object"] + c["agreed_background"]
    assert c["rows_out"] < N, "the filter did nothing"
    # The operator must not read the depressed object hit rate as a bug: polygons
    # dropped from TRAINING still count against the object metric as misses.
    assert "counts as a MISS" in r.output


def test_disputed_and_uncovered_are_counted_SEPARATELY(corpus, tmp_path):
    """The distinction the whole design rests on. One clump (10 windows) is a real
    conflict; everything past s=500 is simply unlabelled by the second annotator."""
    feats, a, b = corpus
    out = tmp_path / "m.joblib"

    r = _run(feats, a, out, "--consensus-with", str(b))

    c = json.loads(out.with_suffix(".json").read_text())["consensus"]
    assert c["disputed"] == 10, "exactly the one clump store B calls background"
    assert c["uncovered"] == N - COVERED
    assert c["rows_in"] == c["rows_out"] + c["disputed"] + c["uncovered"]


def test_uncovered_rows_are_dropped_not_relabelled_background(corpus, tmp_path):
    """The silent-poisoning failure: turning 'nobody looked there' into a negative.
    If that happened, the object count would stay put while rows fell away."""
    feats, a, b = corpus
    out = tmp_path / "m.joblib"

    r = _run(feats, a, out, "--consensus-with", str(b))

    meta = json.loads(out.with_suffix(".json").read_text())
    n_obj_uncovered = 100 // 3 * 0 + sum(
        1 for i in range(COVERED, N) if (i // 10) % 3 == 0)
    assert meta["n_object_rows"] < 200
    assert meta["consensus"]["agreed_object"] == 200 - 10 - n_obj_uncovered


def test_no_consensus_turns_it_off_and_the_sidecar_says_so(corpus, tmp_path):
    """Consensus became ON-by-default on 2026-09-03 (objects.consensus_with), so the
    off-state now has to be asked for. The sidecar must record which happened, or a
    model's training set is unknowable after the fact."""
    feats, a, b = corpus
    out = tmp_path / "m.joblib"

    r = _run(feats, a, out, "--no-consensus")

    assert r.exit_code == 0, r.output
    meta = json.loads(out.with_suffix(".json").read_text())
    assert meta["consensus_with"] is None
    assert meta["consensus"] is None
    assert meta["consensus_source"] == "disabled"
    assert meta["rows_in"] == N


def test_refuses_a_store_identical_to_labels(corpus, tmp_path):
    """Agreeing with itself keeps every row and would silently mean nothing."""
    feats, a, b = corpus

    r = _run(feats, a, tmp_path / "m.joblib", "--consensus-with", str(a))

    assert r.exit_code != 0
    assert "DIFFERENT label store" in r.output


def test_refuses_a_disjoint_store_rather_than_training_on_nothing(corpus, tmp_path):
    feats, a, b = corpus
    far = tmp_path / "far.geojson"
    far.write_text(json.dumps({"type": "FeatureCollection",
                               "features": [_feat("object",
                                                  [[-100.0, 40.0], [-99.9, 40.0],
                                                   [-99.9, 40.1], [-100.0, 40.1],
                                                   [-100.0, 40.0]])]}))

    r = _run(feats, a, tmp_path / "m.joblib", "--consensus-with", str(far))

    assert r.exit_code != 0
    assert "0 rows" in r.output


def test_refuses_when_only_background_survives(corpus, tmp_path):
    """A store that agrees on background but names no object leaves nothing to learn."""
    feats, a, b = corpus
    bg_only = tmp_path / "bg.geojson"
    bg_only.write_text(json.dumps({"type": "FeatureCollection",
                                   "features": [_feat("background", _ring(0, N - 1))]}))

    r = _run(feats, a, tmp_path / "m.joblib", "--consensus-with", str(bg_only))

    assert r.exit_code != 0
    assert "0 OBJECT rows" in r.output


def test_label_stores_are_left_untouched(corpus, tmp_path):
    """Nothing is deleted — this is a training-set filter, fully reversible."""
    feats, a, b = corpus
    before_a, before_b = a.read_text(), b.read_text()

    _run(feats, a, tmp_path / "m.joblib", "--consensus-with", str(b))

    assert a.read_text() == before_a and b.read_text() == before_b
