"""Survey manifest and batch driver: many surveys, one master feature table.

`surveys.yaml` holds what the notebook's CONTROL cell used to hold per run — the
.sl3 sources, the .BIN logs, the canal half-width, the excluded bands — so a whole
corpus can be reprocessed without editing a notebook once per run.

Deliberately NOT `runs.yaml`: that manifest requires a ``clean``/``dirty`` label on
every entry (``tuning.validate_runs``) and feeds the superseded tuning framework.
Surveys carry neutral reach ids instead.

Paths resolve against the MANIFEST's own directory (``runs.yaml`` resolves against
the repo root instead). Manifest-relative keeps a manifest portable with its data
and makes the meaning of a path independent of where the package is installed; pass
``base_dir`` to override.
"""
import json
import logging
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import yaml

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class ConcatReport:
    """Result of :func:`concat_features`.

    ``overlaps`` is a list of run pairs found to cover the same ground; empty is the
    healthy case. It is reported rather than raised, so a notebook cell can show it
    and the operator can decide.
    """

    path: Path
    n_rows: int
    runs: list = field(default_factory=list)
    overlaps: list = field(default_factory=list)


@dataclass(frozen=True)
class Survey:
    """One reach, processed into one ``<output_root>/<id>/`` run directory."""

    id: str
    sources: list = field(default_factory=list)      # .sl3 files, merged if >1
    bins: list = field(default_factory=list)         # ArduPilot .BIN logs
    half_width_m: float | None = None                # canal W; None = use config
    exclude: list = field(default_factory=list)      # bands dropped from downscan
    keep_only: tuple | None = None                   # keep ONLY this stretch
    normalize_group: str | None = None               # recordings of ONE survey share a
                                                     # side-scan range normalizer (2026-11-05)

    @property
    def sl3_arg(self):
        """What to hand ``run_ingest``: a bare path for one source, else the list.

        One file stays unwrapped so ``metadata.source_file`` remains a string and
        every existing run artifact keeps the shape it has always had.
        """
        return self.sources[0] if len(self.sources) == 1 else list(self.sources)


def _as_list(value):
    if value is None:
        return []
    if isinstance(value, (str, Path)):
        return [value]
    return list(value)


def _as_band(value):
    """A YAML ``[lo, hi]`` pair as a tuple, preserving the ``"end"`` sentinel."""
    lo, hi = value
    return (lo, hi)


def load_surveys(path, base_dir=None):
    """Parse and validate ``surveys.yaml`` into a list of :class:`Survey`.

    Every check here runs BEFORE any processing starts, so a corpus-wide batch fails
    in the first second rather than hours in with half the runs written.
    """
    path = Path(path)
    base = Path(base_dir) if base_dir is not None else path.parent
    raw = yaml.safe_load(path.read_text()) or {}
    entries = list(raw.get("surveys", []))
    if not entries:
        raise ValueError(f"{path} lists no surveys")

    seen = set()
    surveys = []
    for entry in entries:
        sid = str(entry.get("id", "")).strip()
        if not sid or sid != Path(sid).name or sid in {".", ".."}:
            raise ValueError(
                f"survey id {entry.get('id')!r} is not a usable directory name — the "
                "id becomes a subdirectory of the output root, so it must be a single "
                "path component")
        if sid in seen:
            raise ValueError(
                f"duplicate survey id {sid!r} — both entries would write into the same "
                "run directory and the second would overwrite the first")
        seen.add(sid)

        sources = [_resolve(base, p, sid, "source") for p in _as_list(entry.get("sources"))]
        if not sources:
            raise ValueError(f"survey {sid!r} lists no sources")
        bins = [_resolve(base, p, sid, "bin") for p in _as_list(entry.get("bins"))]

        hw = entry.get("half_width_m")
        keep_only = entry.get("keep_only")
        ng = entry.get("normalize_group")
        surveys.append(Survey(
            id=sid,
            sources=sources,
            bins=bins,
            half_width_m=None if hw is None else float(hw),
            exclude=[_as_band(b) for b in _as_list(entry.get("exclude"))],
            keep_only=None if keep_only is None else _as_band(keep_only),
            normalize_group=None if ng in (None, "") else str(ng),
        ))
    return surveys


def sections_from_paths(sl3_paths, *, run_ids=None, bins=(), half_width_m=None,
                        default_half_width_m=None, exclude=None, keep_only=None):
    """One INDEPENDENT :class:`Survey` per .sl3 — the notebook's multi-run entry point.

    The scanning model is a canal system surveyed in stretches, portaging around
    obstacles: each stretch is its own run directory, centerline, half-width and CV
    group. **Nothing is merged here**, even when two files are contiguous. Merging is
    :func:`merge_sonars`, reached only through the CLI by someone who has decided that
    two files are one survey — an automatic merge would silently fuse two reaches into
    one `s_along` axis and one label group.

    ``run_ids`` names the reaches (default: each file's stem, which is usually long
    and unhelpful as a directory name). ``bins`` is a shared pool: Here4 fixes are
    matched to pings by TIME and ``run_ingest`` drops pings a log does not cover, so
    one pool serves every section without pairing logs to files by hand.

    ``half_width_m``, ``exclude`` and ``keep_only`` are dicts keyed by run id, each
    with a default, because those settings belong to the reach.
    """
    paths = [Path(p) for p in sl3_paths]
    if not paths:
        raise ValueError("no .sl3 files given")
    for p in paths:
        if not p.exists():
            raise FileNotFoundError(f"no such .sl3: {p}")

    if run_ids is None:
        ids = [p.stem for p in paths]
    else:
        ids = [str(r) for r in run_ids]
        if len(ids) != len(paths):
            raise ValueError(
                f"run_ids has {len(ids)} entries for {len(paths)} .sl3 file(s) — "
                "give one id per file, or none at all to use the file stems")

    seen = {}
    for i, sid in enumerate(ids):
        if not sid or sid != Path(sid).name or sid in {".", ".."}:
            raise ValueError(
                f"run id {sid!r} is not a usable directory name — it becomes a "
                "subdirectory of the results root")
        if sid in seen:
            raise ValueError(
                f"two .sl3 files both map to run id {sid!r} ({seen[sid]} and "
                f"{paths[i]}) — the second section would overwrite the first's "
                "results directory. Pass run_ids to name them apart.")
        seen[sid] = paths[i]

    bin_paths = [Path(b) for b in bins]
    for b in bin_paths:
        if not b.exists():
            raise FileNotFoundError(f"no such .BIN: {b}")

    half_width_m = dict(half_width_m or {})
    exclude = dict(exclude or {})
    keep_only = dict(keep_only or {})
    _check_keys_are_run_ids(ids, half_width_m=half_width_m, exclude=exclude,
                            keep_only=keep_only)

    return [Survey(id=sid,
                   sources=[p],
                   bins=list(bin_paths),
                   half_width_m=half_width_m.get(sid, default_half_width_m),
                   exclude=[_as_band(b) for b in exclude.get(sid, [])],
                   keep_only=(None if keep_only.get(sid) is None
                              else _as_band(keep_only[sid])))
            for sid, p in zip(ids, paths)]


def _check_keys_are_run_ids(ids, **mappings):
    """Refuse a per-run setting keyed by a run that does not exist.

    A typo in the half-width dict would otherwise leave that reach silently on the
    default W — visible only as a mis-drawn trim band much later.
    """
    known = set(ids)
    for name, mapping in mappings.items():
        unknown = sorted(set(mapping) - known)
        if unknown:
            raise ValueError(
                f"{name} names run id(s) that are not in this run list: {unknown}. "
                f"Known ids: {sorted(known)}")


def run_batch(surveys, output_root, config, *, no_sidescan=False, objects=True):
    """Process every survey into ``<output_root>/<survey.id>/``.

    One survey's failure is recorded and the rest continue: a corpus-wide reprocess
    must not lose nine runs because the third file is corrupt. Returns
    ``{"ok": [id, ...], "failed": {id: message}, "run_dirs": {id: Path}}``.

    ``objects`` (default True) additionally builds the scoring window table and
    embeds it (see ``zanjerobot.stages.objects.run_objects_step``) for every survey with
    sidescan AND a traced canal trim — surveys without one (every Mesa run) skip it.

    Stage imports are deferred to call time — the same shape ``cli.process`` uses —
    so the heavy scientific stack is not pulled in merely to parse a manifest.
    """
    output_root = Path(output_root)
    summary = {"ok": [], "failed": {}, "run_dirs": {}}
    profiles = {} if no_sidescan else _pooled_profiles(surveys, output_root, config)
    for i, survey in enumerate(surveys, 1):
        run_dir = output_root / survey.id
        summary["run_dirs"][survey.id] = run_dir
        logger.info("[%d/%d] %s -> %s", i, len(surveys), survey.id, run_dir)
        try:
            _run_one(survey, run_dir, config, no_sidescan=no_sidescan, objects=objects,
                     egn_profile=profiles.get(survey.normalize_group))
        except Exception as exc:                      # noqa: BLE001 — isolation is the point
            logger.exception("  %s FAILED: %s", survey.id, exc)
            summary["failed"][survey.id] = f"{type(exc).__name__}: {exc}"
        else:
            summary["ok"].append(survey.id)
    logger.info("batch complete: %d ok, %d failed",
                len(summary["ok"]), len(summary["failed"]))
    return summary


def _pooled_profiles(surveys, output_root, config):
    """``{group: pooled Eq-3 profile}`` for every ``normalize_group`` with >1 member.

    Several recordings of ONE survey (e.g. a reach split into files by portages) share
    one side-scan range normalizer: the plain per-column mean over every ping of every
    recording (``zanjerobot.stages.sidescan.pooled_egn_profile``). Normalizing each file by
    its own mean puts brightness steps at the file boundaries whenever the files' ping
    mixes differ (measured 2026-11-05: 3-17% between reach 2's files after stationary
    pings were removed). A group with ONE member, or none, keeps its own normalizer.
    A group only partly present in ``surveys`` is pooled over the members present and
    logged, since pooling over unseen files is impossible here.
    """
    from zanjerobot.stages.ingest import run_ingest
    from zanjerobot.stages.sidescan import egn_column_stats, pooled_egn_profile

    groups = {}
    for s in surveys:
        if s.normalize_group:
            groups.setdefault(s.normalize_group, []).append(s)
    profiles = {}
    for g, members in groups.items():
        if len(members) < 2:
            logger.warning("normalize_group %r has one member here (%s); it keeps its own "
                           "normalizer", g, members[0].id)
            continue
        stats = []
        for s in members:
            ing = run_ingest(s.sl3_arg, Path(output_root) / s.id, config,
                             bin_paths=list(s.bins) or None)
            if not ing["metadata"].get("has_sidescan"):
                continue
            stats.append(egn_column_stats(ing["sonar"], config, bin_df=ing.get("bin_df"),
                                          shared_preprocessing=ing["metadata"].get("shared_preprocessing")))
        if len(stats) >= 2:
            profiles[g] = pooled_egn_profile(stats)
            logger.info("normalize_group %r: one range normalizer pooled over %d recordings "
                        "(%d pings)", g, len(stats), sum(n for _, n in stats))
    return profiles


def _run_one(survey, run_dir, config, *, no_sidescan=False, objects=True, egn_profile=None):
    """One survey through ingest -> downscan -> sidescan -> integration -> objects
    (scoring windows + embeddings, only for a survey with sidescan AND a traced
    canal trim — see ``zanjerobot.stages.objects.run_objects_step``).

    Mirrors ``cli.process``; the difference is that every per-run setting comes from
    the manifest entry rather than from flags.
    """
    from zanjerobot.stages.ingest import run_ingest
    from zanjerobot.stages.downscan import run_downscan
    from zanjerobot.stages.sidescan import run_sidescan
    from zanjerobot.stages.integration import run_integration

    run_dir.mkdir(parents=True, exist_ok=True)
    ingest = run_ingest(survey.sl3_arg, run_dir, config,
                        bin_paths=list(survey.bins) or None)
    ds = run_downscan(ingest["downscan_csv"], run_dir, config, mode="single",
                      crop_distance=survey.keep_only,
                      exclude_distance=survey.exclude or None)

    ss = None
    if not no_sidescan and ingest["metadata"].get("has_sidescan"):
        ss = run_sidescan(ingest["sonar"], ds["obstruction_geojson"], run_dir, config,
                          bin_df=ingest.get("bin_df"),
                          half_width_m=survey.half_width_m,
                          exclude_time_ranges=ds.get("excluded_time_ranges"),
                          exclude_spec=survey.exclude or None,
                          shared_preprocessing=ingest["metadata"].get("shared_preprocessing"),
                          egn_profile=egn_profile,
                          egn_group=survey.normalize_group if egn_profile is not None else None)

    run_integration(ds, ss, run_dir, config)

    objects_result = None
    if objects and ss is not None:
        # run_objects_step checks the run's own trim FIRST and only then checks
        # objects.windows_labels -- a survey with no trim (e.g. every Mesa run)
        # must skip regardless of whether the label store exists, so that check is
        # not duplicated here (it would fail Mesa on a missing store it never uses).
        from zanjerobot.stages.objects import run_objects_step
        objects_result = run_objects_step(
            run_dir, config, labels_path=config.objects.windows_labels)

    return {"ingest": ingest, "downscan": ds, "sidescan": ss, "objects": objects_result}


def concat_features(inputs, out_csv, *, overlap_radius_m=2.0):
    """Stack per-run feature tables into the one master table the model trains on.

    This is where a corpus becomes "one large dataset" — at the FEATURE table, which
    is already run-tagged, and never at ingest, where merging surveys would pool
    per-file radiometry and destroy the per-run ``group`` the honest CV split needs.

    Refuses three ways a silently-wrong master table gets built:

    * different windowing geometry between inputs — 50%-stride rows and 1.0-stride
      rows describe different windows and nothing downstream could tell them apart;
    * a run appearing in two inputs — double-counting inflates N and puts identical
      rows on both sides of any split;
    * a differing column schema.

    It also REPORTS, without refusing, any pair of runs whose windows cover the same
    ground within ``overlap_radius_m`` — two sections that meet at a portage can
    re-scan the same metres, and those rows double-count in the master table and land
    on both sides of a spatial CV split. How much overlap is acceptable is the
    operator's call, not a threshold's, so this states the numbers and continues.

    Writes ``windows_meta.json`` beside ``out_csv``, because ``train-detector`` reads
    it from there to record the geometry in the model sidecar. Returns a
    :class:`ConcatReport`.
    """
    import pandas as pd

    inputs = [Path(p) for p in inputs]
    if not inputs:
        raise ValueError("no feature tables to concatenate")

    frames, metas, runs_seen = [], {}, {}
    columns = None
    for path in inputs:
        df = pd.read_csv(path)
        if columns is None:
            columns = list(df.columns)
        elif list(df.columns) != columns:
            missing = sorted(set(columns) ^ set(df.columns))
            raise ValueError(
                f"{path} has a different column schema from {inputs[0]} "
                f"(differing column(s): {missing}) — re-extract both with the same "
                "extract-features version before concatenating")
        for run in df["run"].astype(str).unique():
            if run in runs_seen:
                raise ValueError(
                    f"run {run!r} appears in both {runs_seen[run]} and {path} — "
                    "concatenating would double-count it, inflating N and putting "
                    "identical rows on both sides of every CV split")
            runs_seen[run] = path
        frames.append(df)
        metas[path] = _windowing_meta(path)

    _check_windowing_agrees(metas)

    master = pd.concat(frames, ignore_index=True)
    overlaps = cross_run_ground_overlap(master, overlap_radius_m)
    for ov in overlaps:
        logger.warning(
            "  %s and %s cover the same ground: %d/%d and %d/%d rows within %.1f m "
            "of the other run. Those metres are double-counted in the master table "
            "and will land on both sides of a spatial CV split.",
            ov["run_a"], ov["run_b"], ov["n_rows_a"], ov["n_total_a"],
            ov["n_rows_b"], ov["n_total_b"], overlap_radius_m)

    out_csv = Path(out_csv)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    master.to_csv(out_csv, index=False)

    shared = next((m for m in metas.values() if m is not None), None)
    if shared is not None:
        (out_csv.parent / "windows_meta.json").write_text(json.dumps(shared, indent=2))
    else:
        logger.warning("no windows_meta.json beside any input — the master table has "
                       "no windowing provenance, so train-detector cannot record the "
                       "geometry in the model sidecar")
    logger.info("master table: %d rows from %d run(s) -> %s",
                len(master), len(runs_seen), out_csv)
    return ConcatReport(path=out_csv, n_rows=len(master),
                        runs=sorted(runs_seen), overlaps=overlaps)


EARTH_RADIUS_M = 6_371_000.0


def cross_run_ground_overlap(master, radius_m=2.0):
    """Run pairs whose window centroids come within ``radius_m`` of each other.

    Within a run, overlapping windows are the striding grid and are expected. ACROSS
    runs they mean the same bed was surveyed twice, which is what double-counts.
    Skipped silently when the table carries no coordinates (older corpora).
    """
    if not {"centroid_lat", "centroid_lon"}.issubset(master.columns):
        logger.info("no centroid_lat/centroid_lon columns — skipping the cross-run "
                    "ground-overlap check")
        return []
    from sklearn.neighbors import BallTree

    runs = {}
    for run, part in master.groupby(master["run"].astype(str)):
        ll = part[["centroid_lat", "centroid_lon"]].to_numpy(float)
        ll = ll[np.isfinite(ll).all(axis=1)]
        if len(ll):
            runs[str(run)] = np.radians(ll)
    names = sorted(runs)
    r = float(radius_m) / EARTH_RADIUS_M

    out = []
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            tree = BallTree(runs[b], metric="haversine")
            near_a = tree.query_radius(runs[a], r=r, count_only=True) > 0
            if not near_a.any():
                continue
            tree_a = BallTree(runs[a], metric="haversine")
            near_b = tree_a.query_radius(runs[b], r=r, count_only=True) > 0
            out.append({"run_a": a, "run_b": b,
                        "n_rows_a": int(near_a.sum()), "n_total_a": int(len(runs[a])),
                        "n_rows_b": int(near_b.sum()), "n_total_b": int(len(runs[b])),
                        "radius_m": float(radius_m)})
    return out


def _windowing_meta(features_csv):
    """The ``windows_meta.json`` sitting beside a feature table, or None."""
    path = Path(features_csv).parent / "windows_meta.json"
    if not path.exists():
        return None
    return json.loads(path.read_text())


def _check_windowing_agrees(metas):
    known = {p: m for p, m in metas.items() if m is not None}
    if len(known) < 2:
        return
    paths = list(known)
    reference = known[paths[0]]
    for path in paths[1:]:
        other = known[path]
        differing = sorted(k for k in set(reference) | set(other)
                           if reference.get(k) != other.get(k))
        if differing:
            detail = "; ".join(
                f"{k}: {paths[0].name}={reference.get(k)!r} vs {path.name}={other.get(k)!r}"
                for k in differing)
            raise ValueError(
                f"feature tables were extracted at different windowing geometry "
                f"({detail}) — re-extract them with the same settings before "
                "concatenating")


def _resolve(base, rel, sid, kind):
    p = Path(rel)
    p = p if p.is_absolute() else (base / p)
    p = p.resolve()
    if not p.exists():
        raise FileNotFoundError(
            f"survey {sid!r} names a {kind} that does not exist: {rel} (resolved to {p})")
    return p
