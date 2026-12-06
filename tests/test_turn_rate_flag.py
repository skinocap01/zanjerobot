"""Per-window turn rate, recomputed at train time.

Sidescan returns are placed at a bearing derived from the heading. That heading is
course-over-ground, smoothed — and both of those lag hardest exactly when the boat is
turning. Measured on tile3, the two candidate headings disagree by a median 2.9 deg
below 2 deg/s but 13.0 deg (p95 93.8 deg) between 20 and 45 deg/s, which at the canal
half-width displaces a return by over a metre CROSS-track. 22.5% of the corpus's
feature rows span a ping turning faster than 10 deg/s.

So a window's centroid can be ~1 m out — on a 2 m window — and nothing downstream knew.

A FLAG, not a filter, exactly like ``attach_excluded_band``: no row is dropped and the
column is in no FEATURE_SET, so it can never reach the design matrix. It exists so an
experiment can filter or weight on it, and so the effect can be MEASURED before anyone
decides to throw a fifth of the corpus away.

Recomputed from run artifacts rather than carried as a CSV column, so the frozen
31-column feature schema is untouched and no re-extraction is needed.
"""
import numpy as np
import pandas as pd
import pytest

from zanjerobot.ml.dataset import FEATURE_SETS, attach_turn_rate


def _run(tmp_path, run="r1", *, headings, times=None):
    """A run directory carrying just the two artifacts the flag needs."""
    n = len(headings)
    d = tmp_path / run
    (d / "03_sidescan").mkdir(parents=True)
    (d / "01_ingest").mkdir(parents=True)
    np.savez(d / "03_sidescan" / "sidescan_pings.npz",
             lat=np.full(n, 33.6), lon=np.linspace(-112.18, -112.17, n),
             heading=np.asarray(headings, float), depth=np.full(n, 1.0),
             max_range=np.full(n, 15.0), max_ground_range=np.float64(14.9))
    t = np.arange(n, dtype=float) if times is None else np.asarray(times, float)
    pd.DataFrame({"datetime": pd.to_datetime(t, unit="s"),
                  "latitude": np.full(n, 33.6),
                  "longitude": np.linspace(-112.18, -112.17, n)}).to_csv(
        d / "01_ingest" / "sidescan.csv", index=False)
    return d


def _windows(run, spans):
    return pd.DataFrame({"run": [run] * len(spans),
                         "ping_start": [a for a, _ in spans],
                         "ping_end": [b for _, b in spans]})


def test_flag_reports_the_fastest_turn_the_window_spans(tmp_path):
    """Max, not mean: one badly-placed ping inside the window is enough to displace
    what the window describes."""
    # 1 deg/s for 10 pings, then a 20 deg/s burst, then flat again
    h = np.concatenate([np.arange(10) * 1.0, 10 + np.arange(5) * 20.0,
                        np.full(10, 90.0)])
    d = _run(tmp_path, headings=h)

    out = attach_turn_rate(_windows("r1", [(0, 5), (10, 14), (16, 20)]), d)

    assert out["max_turn_degs"][0] == pytest.approx(1.0, abs=0.2)
    assert out["max_turn_degs"][1] > 15.0, "the burst must show"
    assert out["max_turn_degs"][2] == pytest.approx(0.0, abs=0.2)


def test_flag_drops_no_rows(tmp_path):
    d = _run(tmp_path, headings=np.arange(20) * 1.0)
    df = _windows("r1", [(0, 2), (5, 7), (10, 12)])

    out = attach_turn_rate(df, d)

    assert len(out) == len(df)


def test_flag_is_in_no_feature_set(tmp_path):
    """It must never be able to reach the design matrix."""
    for name, cols in FEATURE_SETS.items():
        assert "max_turn_degs" not in cols, name


def test_rows_from_another_run_get_nan(tmp_path):
    """A ping index only means something inside its own run — the same scoping rule
    attach_excluded_band applies."""
    d = _run(tmp_path, headings=np.arange(20) * 1.0)
    df = pd.concat([_windows("r1", [(0, 2)]), _windows("other", [(0, 2)])],
                   ignore_index=True)

    out = attach_turn_rate(df, d, run_id="r1")

    assert np.isfinite(out["max_turn_degs"][0])
    assert np.isnan(out["max_turn_degs"][1])


def test_heading_wrap_is_not_read_as_a_full_circle_spike(tmp_path):
    """A track crossing 0/360 turns by 2 deg, not 358."""
    d = _run(tmp_path, headings=[358.0, 359.0, 0.0, 1.0, 2.0, 3.0])

    out = attach_turn_rate(_windows("r1", [(0, 5)]), d)

    assert out["max_turn_degs"][0] < 5.0


def test_missing_artifacts_warn_and_fill_nan_rather_than_raise(tmp_path, caplog):
    """An older run without the geometry sidecar must not break training."""
    import logging

    (tmp_path / "bare").mkdir()
    with caplog.at_level(logging.WARNING, logger="zanjerobot.ml.dataset"):
        out = attach_turn_rate(_windows("bare", [(0, 2)]), tmp_path / "bare")

    assert out["max_turn_degs"].isna().all()
    assert any("turn" in r.message.lower() for r in caplog.records)
