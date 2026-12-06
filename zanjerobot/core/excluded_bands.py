"""Along-track excluded bands, carried from downscan onto the sidescan side.

The notebook CONTROL cell's ``EXCLUDE`` (and the CLI's ``--exclude-distance``) drops
those metre bands from *sediment detection*. The sidescan image is deliberately NOT
cut to match: the exclusion criterion is "the depth profile here is unusable", which
is not the same question as "the backscatter here is unusable", and cutting would
delete labelable bed, move the ``s`` origin the along-track CV blocks are defined on,
and make "no data" indistinguishable from "no object".

So the bands are recorded and FLAGGED instead — on the map (a shaded layer you can
see while drawing), on each stored label polygon, and recomputed per feature window
at consumption time. Nothing is dropped anywhere; every consumer decides for itself.

**Matching is by TIME, never by metre number.** Both axes are horizontal path lengths
now, but they are not the same axis: the downscan one is built over the post-speed-gate
subset (3,707 of 50,403 pings dropped mid-track on ``newsite_reach2_tile3_0707``) while every
sidescan-side axis spans all pings — 2,489 m against 2,508 m, and a metre on one is not
a metre on the other. Reusing the operator's metre numbers across the two would flag the
wrong ground. ``run_downscan`` therefore reports
the UTC interval it actually dropped, and ``run_sidescan`` maps that onto ping
timestamps.

(Before 2026-08-18 the downscan axis also summed ``gps_altitude`` into every step,
inflating it to 4180 m; bands typed against that axis predate the fix and must be
re-picked.)

The record stores the resolved PING INDEX ranges, which is what the consumption side
can match without a clock: ``features.csv`` rows already carry ``ping_start``/
``ping_end``. The per-window flag is recomputed rather than written into that table
because its 31-column schema is frozen (decision 9) — same reasoning as
``zanjerobot.ml.dataset.attach_label_ids``.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

#: Written next to ``canal_trim.json`` — every sidescan-side consumer (labels,
#: features, maps) already resolves ``<run_dir>/03_sidescan/``.
RECORD_NAME = "excluded_bands.json"


def _resolve_bound(value, max_distance):
    """Resolve a band bound; the string ``"end"`` means the far end of the survey.

    Shared with ``zanjerobot.stages.downscan``, which imports it — the stage that DROPS
    a band and the record that FLAGS it must read a spec identically.
    """
    if isinstance(value, str) and value.strip().lower() == "end":
        return float(max_distance)
    return float(value)


def as_band_list(spec):
    """Normalize a band spec into a list of ``(lo, hi)`` with bounds left unresolved.

    Accepts ``None`` (-> ``[]``), a single ``(lo, hi)``, or a list of ``(lo, hi)``.
    """
    if spec is None:
        return []
    if len(spec) == 0:
        return []
    first = spec[0]
    if isinstance(first, (list, tuple)):
        return [tuple(b) for b in spec]
    return [tuple(spec)]


def resolve_bands(spec, total_m):
    """``spec`` normalized and resolved against ``total_m`` (so ``"end"`` becomes a number)."""
    return [(_resolve_bound(lo, total_m), _resolve_bound(hi, total_m))
            for lo, hi in as_band_list(spec)]


def to_epoch_seconds(times):
    """UTC epoch seconds for anything pandas can read as a datetime (array or scalar)."""
    idx = pd.DatetimeIndex(pd.to_datetime(np.atleast_1d(times), utc=True))
    return idx.astype("int64").to_numpy() / 1e9


class ExcludedBands:
    """The excluded stretches of one run, resolved onto its ping track.

    Read-only: this class never drops a ping, a label, or a row. Build with
    :meth:`from_times` (a fresh run, from the intervals downscan dropped) or
    :meth:`from_run` (a saved record plus the run's ping track).
    """

    def __init__(self, mask, lat, lon, *, spec=None, bands_m=None, time_ranges=None):
        self._mask = np.asarray(mask, dtype=bool)
        self._lat = np.asarray(lat, float)
        self._lon = np.asarray(lon, float)
        self.spec = [tuple(b) for b in (spec or [])]
        self.bands_m = [tuple(b) for b in (bands_m or [])]
        self.time_ranges = [tuple(r) for r in (time_ranges or [])]

    # -- construction -------------------------------------------------------

    @classmethod
    def from_times(cls, ping_times, time_ranges, lat, lon, *, spec=None, bands_m=None):
        """Flag every ping whose timestamp falls in one of ``time_ranges``.

        ``ping_times`` is epoch seconds; ``time_ranges`` is ``[(start, end), ...]`` in
        anything pandas parses. Bounds are inclusive, and a range may run past either
        end of the track (the trailing ``"end"`` band routinely does).
        """
        lat = np.asarray(lat, float)
        lon = np.asarray(lon, float)
        t = np.asarray(ping_times, float)
        mask = np.zeros(t.size, dtype=bool)
        norm = []
        for start, end in (time_ranges or []):
            t0 = float(to_epoch_seconds(start)[0])
            t1 = float(to_epoch_seconds(end)[0])
            if t1 < t0:
                t0, t1 = t1, t0
            mask |= (t >= t0) & (t <= t1)
            norm.append((str(start), str(end)))
        return cls(mask, lat, lon, spec=spec, bands_m=bands_m, time_ranges=norm)

    @classmethod
    def from_run(cls, run_dir, lat, lon):
        """Rebuild from ``<run_dir>/03_sidescan/excluded_bands.json`` (no record -> nothing flagged).

        Uses the recorded ping-index ranges, so no timestamps are needed here — the
        run's own extraction already resolved which pings the bands covered.
        """
        lat = np.asarray(lat, float)
        lon = np.asarray(lon, float)
        rec = load_excluded_bands(run_dir)
        mask = np.zeros(lat.size, dtype=bool)
        if rec is None:
            return cls(mask, lat, lon)
        for lo, hi in rec.get("ping_ranges", []):
            mask[int(lo):int(hi)] = True
        return cls(mask, lat, lon, spec=rec.get("spec"), bands_m=rec.get("bands_m"),
                   time_ranges=rec.get("time_ranges"))

    # -- queries ------------------------------------------------------------

    def __bool__(self):
        return bool(self._mask.any())

    def ping_mask(self):
        """Boolean array over the track: True where the ping sits in an excluded band."""
        return self._mask.copy()

    def ping_ranges(self):
        """The mask as half-open ``[[lo, hi], ...]`` index intervals."""
        if not self._mask.any():
            return []
        idx = np.where(self._mask)[0]
        breaks = np.where(np.diff(idx) > 1)[0]
        return [[int(r[0]), int(r[-1]) + 1] for r in np.split(idx, breaks + 1)]

    def contains_ping_range(self, lo, hi):
        """True if any ping in the half-open index range ``[lo, hi)`` is excluded.

        Windows are 2 m; one straddling a band edge is flagged rather than silently
        kept, so the flag errs toward "look at this".
        """
        if not self._mask.any():
            return False
        return bool(self._mask[int(lo):int(hi)].any())

    def contains_latlon(self, lat, lon):
        """True if the ping nearest ``(lat, lon)`` is excluded.

        Geographic lookup, for label polygons — they carry neither a ping index nor a
        timestamp, only the outline someone drew on the map.
        """
        if not self._mask.any() or self._lat.size == 0:
            return False
        return bool(self._mask[self._nearest_ping(lat, lon)])

    def _nearest_ping(self, lat, lon):
        mlat = 111_320.0
        mlon = mlat * np.cos(np.radians(np.nanmean(self._lat)))
        d2 = ((self._lat - float(lat)) * mlat) ** 2 + ((self._lon - float(lon)) * mlon) ** 2
        return int(np.argmin(d2))

    def segments(self):
        """``[(lat, lon), ...]`` — one array pair per contiguous excluded run, for drawing."""
        return [(self._lat[lo:hi], self._lon[lo:hi])
                for lo, hi in self.ping_ranges() if hi - lo > 1]

    def summary(self):
        """One line for the notebook: how much of the track is flagged."""
        n = int(self._mask.sum())
        pct = 100.0 * n / max(self._mask.size, 1)
        return (f"{n}/{self._mask.size} pings ({pct:.1f}%) in "
                f"{len(self.ping_ranges())} excluded stretch(es)")


# ---------------------------------------------------------------------------
# Per-run provenance record
# ---------------------------------------------------------------------------

def save_excluded_bands(run_dir, bands):
    """Write the run's excluded-band record; returns the path.

    ``ping_ranges`` is the authoritative field — it is what a later consumer matches
    against. ``bands_m`` and ``spec`` are carried for a human reading the file, tagged
    with the axis they came from so nobody re-applies them to a 2D one.
    """
    out = Path(run_dir) / "03_sidescan"
    out.mkdir(parents=True, exist_ok=True)
    path = out / RECORD_NAME
    payload = {
        "ping_ranges": bands.ping_ranges(),
        "time_ranges": [list(r) for r in bands.time_ranges],
        "spec": [list(b) for b in bands.spec],
        "bands_m": [list(b) for b in bands.bands_m],
        "bands_m_axis": ("downscan path_distance over the post-speed-gate subset — "
                         "NOT the same axis as any sidescan-side one; matched by time"),
        "applies_to": "downscan sediment detection only; sidescan is flagged, not cut",
    }
    path.write_text(json.dumps(payload, indent=2))
    return path


def load_excluded_bands(run_dir):
    """The run's excluded-band record as a dict, or None if it was never written."""
    path = Path(run_dir) / "03_sidescan" / RECORD_NAME
    if not path.exists():
        return None
    return json.loads(path.read_text())
