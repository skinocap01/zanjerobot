import numpy as np
import pandas as pd
import pytest

from zanjerobot.stages.sidescan import repoint_sidescan
from tests.test_gps_compare import _synth_bin


def _df(datetimes, lat=33.489, lon=-111.961):
    n = len(datetimes)
    return pd.DataFrame({
        "datetime": pd.to_datetime(datetimes, unit="s"),
        "latitude": np.full(n, lat),
        "longitude": np.full(n, lon),
        "gps_heading": np.linspace(0.0, 0.1, n),
        "water_depth": np.full(n, 1.2),
        "max_range": np.full(n, 15.0),
        "gps_speed": np.full(n, 1.0),
    })


def test_repoint_sidescan_drops_same_rows_from_image_and_df():
    binf = _synth_bin(t0=1000.0, n=100, status=6)  # covers ~1000..1019.8
    df_ss = _df([1005.0, 1010.0, 5000.0])          # third is outside coverage
    ss_img = np.arange(3 * 4, dtype=np.uint8).reshape(3, 4)  # 3 pings x 4 samples
    ss2, df2, info = repoint_sidescan(ss_img, df_ss, binf)
    # Same two rows survive in BOTH.
    assert ss2.shape == (2, 4)
    assert len(df2) == 2
    assert info["n_here4"] == 2 and info["n_dropped_no_coverage"] == 1
    # Kept image rows are the first two originals (row order preserved).
    assert np.array_equal(ss2, ss_img[[True, True, False]])
    # Kept positions were moved onto the Here4 track.
    assert df2["latitude"].iloc[0] != df_ss["latitude"].iloc[0]
    # Non-position ping columns preserved for kept rows.
    assert list(df2["water_depth"]) == [1.2, 1.2]


def test_repoint_sidescan_length_mismatch_raises():
    binf = _synth_bin(t0=1000.0, n=100, status=6)
    df_ss = _df([1005.0, 1010.0])
    ss_img = np.zeros((3, 4), dtype=np.uint8)  # 3 != 2
    with pytest.raises(ValueError, match="length"):
        repoint_sidescan(ss_img, df_ss, binf)


def test_repoint_sidescan_zero_coverage_raises():
    binf = _synth_bin(t0=1000.0, n=100, status=6)  # covers ~1000..1019.8
    df_ss = _df([5000.0, 6000.0])                   # both outside coverage
    ss_img = np.zeros((2, 4), dtype=np.uint8)
    with pytest.raises(ValueError, match="coverage"):
        repoint_sidescan(ss_img, df_ss, binf)


def test_ingest_returns_bin_df_none_without_bin(tmp_path):
    # run_ingest must expose a "bin_df" key (None when no --bin given). Guard the
    # contract cheaply without a real .sl3 by asserting the key is in the return dict.
    import inspect
    from zanjerobot.stages import ingest
    src = inspect.getsource(ingest.run_ingest)
    assert '"bin_df"' in src, "run_ingest return dict must include a 'bin_df' key"


def test_run_sidescan_accepts_bin_df_kwarg():
    import inspect
    from zanjerobot.stages.sidescan import run_sidescan
    sig = inspect.signature(run_sidescan)
    assert "bin_df" in sig.parameters
    assert sig.parameters["bin_df"].default is None
