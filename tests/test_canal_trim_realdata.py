"""Self-consistency for the canal trim: a point at the cutoff range projects to |n| = W.

A second, data-gated test lived here from 2026-08-14 to 2026-09-04 and NEVER RAN. It
required `tests/data/newsite_dirty_0707_centerline.geojson`, produced by a "MANUAL SETUP
(one time)" step that was never performed — `tests/data/` has never existed in this
repository's history — and it pointed at a run id the corpus rename retired. Removed
rather than left skipping: a test that cannot execute is not coverage, and reporting it as
"skipped" made the suite look like it had real-data canal-trim coverage that it did not.

Re-adding it needs three things the deleted version lacked: a centerline in the format
`centerlines/<run>.json` actually uses ({centerline_lat, centerline_lon, half_width_m,
run}, NOT GeoJSON — `load_centerline_geojson` cannot read it), the run's real half-width
(7.2-7.3 m, not the 6.0 that was hardcoded), and a run id discovered rather than named.
"""
from pathlib import Path
import numpy as np
import pandas as pd
import pytest

from zanjerobot.core.canal_frame import load_centerline_geojson, CenterlineFrame
from zanjerobot.core.georef import pixel_to_latlon
from zanjerobot.core.canal_trim import compute_canal_cutoff

W = 6.0

def test_cutoff_point_projects_to_W_synthetic():
    lat = np.linspace(33.40, 33.41, 40); lon = np.full(40, -111.9)
    frame = CenterlineFrame(lat, lon, float(lat.mean()), -111.9)
    cut = compute_canal_cutoff(np.array([33.405]), np.array([-111.9]), np.array([0.0]),
                               np.array([1.0]), 15.0, 200, frame, W, 0.25, step_m=0.05)
    # a point at the port cutoff range must sit at |n| ~ W
    la, lo = pixel_to_latlon(33.405, -111.9, 0.0, float(cut[0, 0]), "port")
    _, n = frame.project(np.array([la]), np.array([lo]))
    assert abs(abs(float(n[0])) - W) < 0.3
