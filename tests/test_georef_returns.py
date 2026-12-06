import numpy as np
from zanjerobot.core.georef import iter_sidescan_returns, pixel_to_latlon


def test_iter_returns_skips_zeros_and_georefs():
    # 1 ping, 4 samples: center=2. Put one non-zero starboard sample.
    ss = np.zeros((1, 4), dtype=np.float32)
    ss[0, 3] = 5.0                       # starboard, far bin
    lats, lons, vals = iter_sidescan_returns(
        ss, np.array([33.50]), np.array([-111.80]), np.array([90.0]),
        max_ground_range=10.0, step_ping=1, step_sample=1)
    # Only the one non-zero sample survives.
    assert len(vals) == 1 and vals[0] == 5.0
    # Heading 90° (east); starboard is due south → latitude decreases.
    assert lats[0] < 33.50


def test_iter_returns_all_zero_empty():
    ss = np.zeros((2, 6), dtype=np.float32)
    lats, lons, vals = iter_sidescan_returns(
        ss, np.array([33.5, 33.5]), np.array([-111.8, -111.8]),
        np.array([0.0, 0.0]), max_ground_range=10.0, step_ping=1, step_sample=1)
    assert len(vals) == 0
