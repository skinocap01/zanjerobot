"""One survey recorded as several files shares ONE side-scan range normalizer (2026-11-05).

Normalizing each file by its own Eq-3 mean put brightness steps at the file boundaries of
reach 2 once stationary pings were removed (normalizers 3-17% apart). The pooled mean is
the same plain per-column mean, taken over every ping of every file of the survey.
"""
import numpy as np
import pytest

from zanjerobot.stages.batch import load_surveys
from zanjerobot.stages.sidescan import _apply_egn, pooled_egn_profile


def test_pooled_profile_is_the_mean_over_all_pings_of_all_files():
    rng = np.random.default_rng(0)
    a = rng.random((30, 8)); b = 3 * rng.random((70, 8))
    pooled = pooled_egn_profile([(a.sum(0), len(a)), (b.sum(0), len(b))])
    assert np.allclose(pooled, np.vstack([a, b]).mean(0))


def test_one_normalizer_removes_the_step_between_files():
    bed = np.ones((50, 6))
    a = bed.copy(); a[:10] *= 0.2          # file A: many dark (stationary) pings
    b = bed.copy()                          # file B: none
    own_a, own_b = _apply_egn(a, 1), _apply_egn(b, 1)
    assert abs(own_a[20:].mean() - own_b.mean()) > 0.1          # per-file: a step
    prof = pooled_egn_profile([(a.sum(0), len(a)), (b.sum(0), len(b))])
    pa, pb = _apply_egn(a, 1, avg_profile=prof), _apply_egn(b, 1, avg_profile=prof)
    assert abs(pa[20:].mean() - pb.mean()) < 1e-9               # pooled: same bed level


def test_own_profile_is_the_default_and_unchanged():
    rng = np.random.default_rng(1)
    x = rng.random((40, 12))
    assert np.allclose(_apply_egn(x, 3), _apply_egn(x, 3, avg_profile=x.mean(0)))


def test_profile_width_must_match():
    with pytest.raises(ValueError):
        _apply_egn(np.ones((5, 4)), 1, avg_profile=np.ones(3))
    with pytest.raises(ValueError):
        pooled_egn_profile([(np.ones(4), 2), (np.ones(5), 2)])


def test_manifest_reads_normalize_group(tmp_path):
    sl3 = tmp_path / "a.sl3"; sl3.write_bytes(b"")
    (tmp_path / "s.yaml").write_text(
        "surveys:\n"
        "  - id: r2a\n    sources: [a.sl3]\n    normalize_group: reach2\n"
        "  - id: r1\n    sources: [a.sl3]\n")
    s = {x.id: x for x in load_surveys(tmp_path / "s.yaml")}
    assert s["r2a"].normalize_group == "reach2" and s["r1"].normalize_group is None
