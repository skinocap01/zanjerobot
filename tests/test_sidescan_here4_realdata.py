"""Gated real-data QC for the SideScan-honors-Here4 fix.

Asserts the sidescan arrays, the ingest CSV and the GPS provenance are all row-aligned on
the Here4 frame, on a REAL processed run.

**The run is DISCOVERED, never named.** This file previously hardcoded
`results/newsite_dirty_0707`, a run id that stopped existing when the corpus was renamed.
The gate then failed for the wrong reason and the file skipped silently from the day it was
added (2026-08-14) until 2026-09-04 — so the Here4 fix was never once verified by the test
written to verify it. A hardcoded run id is a tripwire that disarms itself; scanning for a
qualifying run cannot rot the same way.

Still gated, because the artifacts are not in git: it skips only if NO run in `results/`
reports `gps_provenance.json` source == "here4_bin" with its arrays present.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

# Every results* tree, not a hardcoded results/. The corpus moved to results_v1/ on
# 2026-09-09 and this test — which had ALREADY spent 2026-08-14..09-04 silently skipped
# for a similar reason — went straight back to skipping. One definition of "where the
# corpus is" now, shared with `zanjerobot rename-runs`.
from zanjerobot.stages.rename import discover_results_roots

PKG = Path(__file__).parent.parent
RESULTS = [r for r in discover_results_roots(PKG)]


def _npy_rows(path):
    """First-axis length of a .npy file without loading its data (mmap header read)."""
    return int(np.load(path, mmap_mode="r").shape[0])


def _qualifying_runs():
    """Every run whose artifacts are complete AND built on the Here4 frame."""
    out = []
    for root in RESULTS:
        for run in sorted(root.iterdir()):
            prov = run / "03_sidescan" / "gps_provenance.json"
            if not prov.exists():
                continue
            try:
                if json.loads(prov.read_text()).get("source") != "here4_bin":
                    continue
            except (OSError, json.JSONDecodeError):
                continue
            if all((run / rel).exists() for rel in (
                    "03_sidescan/sidescan_corrected.npy",
                    "03_sidescan/cutoff_range.npy",
                    "01_ingest/sidescan.csv")):
                out.append(run)
    return out


RUNS = _qualifying_runs()

pytestmark = pytest.mark.skipif(
    not RUNS,
    reason=f"no run under {[str(r) for r in RESULTS] or 'any results* tree'} has "
           "gps_provenance.json source == 'here4_bin' "
           "with sidescan_corrected.npy, cutoff_range.npy and 01_ingest/sidescan.csv",
)


@pytest.mark.parametrize("run", RUNS, ids=lambda r: r.name)
def test_sidescan_here4_rows_align(run):
    """Every qualifying run is checked, not just the first — a misalignment that only
    affects one reach is exactly the kind this is meant to catch."""
    ss = run / "03_sidescan"
    corrected_rows = _npy_rows(ss / "sidescan_corrected.npy")
    cutoff_rows = _npy_rows(ss / "cutoff_range.npy")
    csv_rows = len(pd.read_csv(run / "01_ingest" / "sidescan.csv"))
    prov = json.loads((ss / "gps_provenance.json").read_text())

    # The invariant: all three artifacts share the Here4 row count.
    assert corrected_rows == cutoff_rows == csv_rows, (
        f"{run.name}: row mismatch — corrected={corrected_rows}, "
        f"cutoff={cutoff_rows}, csv={csv_rows}")
    assert prov["source"] == "here4_bin"
    # Since 2026-11-04 the shared preprocessing (end trim + stationary filter) drops rows
    # AFTER repositioning, so the Here4 fix count = CSV rows + the rows it dropped. A run
    # built before that has no record and dropped nothing.
    meta = json.loads((run / "01_ingest" / "metadata.json").read_text())
    rec = meta.get("shared_preprocessing") or meta.get("end_trim") or {}
    dropped = int(rec.get("sidescan_dropped", 0))
    assert prov["n_here4"] == csv_rows + dropped, (
        f"{run.name}: provenance claims {prov['n_here4']} Here4 fixes but the ingest CSV "
        f"has {csv_rows} rows and shared preprocessing dropped {dropped}")
    assert prov["n_dropped_no_coverage"] >= 0
