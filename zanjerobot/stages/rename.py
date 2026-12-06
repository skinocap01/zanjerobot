"""Rename a run id everywhere it is used, atomically.

A run id is not merely a directory name. It is:

* the **CV group** stamped on every label polygon (``labels/by_annotator/*.geojson``),
* the ``run``/``group`` columns of every feature table AND of every per-run
  scoring table (``results/<run>/05_objects/windows*.csv``), which
  ``detect-objects`` copies straight into ``detections.csv``,
* the key ``ml.dataset.resolve_half_width`` looks up under ``results/<run>/``,
* the filename ``canal_trim.find_trim_spec`` resolves (``centerlines/<run>.json``),
* the ``id`` in ``surveys.yaml``.

Renaming one and not the others does not raise. The lookup simply misses and W falls
back to the config default — 8.5 m instead of the reach's 7.3 m — producing a wrong
trim band and a wrong artifact filter on every row, silently. So this does all of them
or none, and verifies afterwards.

Mapping-driven on purpose: settling on different names later is one more command, not
another hand migration. Every applied mapping is appended to ``run_renames.json`` so a
later reader can see what a run used to be called.
"""
import csv
import json
import logging
import shutil
from datetime import datetime, timezone
from pathlib import Path

logger = logging.getLogger(__name__)

#: Files under a run directory that name the run inside themselves.
_RUN_NAMED_JSON = ("03_sidescan/canal_trim.json",)
#: Keys in a label polygon's properties that carry the run id.
_LABEL_KEYS = ("run", "group")
#: Columns in a feature table that carry the run id.
_FEATURE_COLS = ("run", "group")
# The per-run SCORING tables. Missed by the first version of this tool and found
# 2026-09-04 after the real rename: results/<new>/05_objects/windows.csv still carried
# the dead id, and `detect-objects` copies that column straight into detections.csv, so
# every regenerated detection reproduced it. Globbed by name so a future table picked up
# by the same pattern is covered without another edit here.
_SCORING_GLOBS = ("05_objects/windows*.csv",)


def _rewrite_run_columns(csv_path, inverse):
    """Rewrite `run`/`group` cells in place. Returns cells touched, 0 if not applicable.

    `keep_default_na` is irrelevant here because csv gives strings, but blanks matter:
    an unlabelled scoring row has an EMPTY group, and it must stay empty rather than
    inherit the run id.
    """
    with open(csv_path, newline="") as fh:
        rd = csv.DictReader(fh)
        fields = rd.fieldnames or []
        if not set(_FEATURE_COLS) & set(fields):
            return 0
        rows = list(rd)
    touched = 0
    for row in rows:
        for k in _FEATURE_COLS:
            if k in row and row[k] in inverse:
                row[k] = inverse[row[k]]
                touched += 1
    if touched:
        with open(csv_path, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=fields)
            w.writeheader()
            w.writerows(rows)
    return touched


def _csv_hits(csv_path, old):
    """Rows whose `run`/`group` still equal ``old``. 0 if the file has neither column."""
    with open(csv_path, newline="") as fh:
        rd = csv.DictReader(fh)
        if not rd.fieldnames or not set(_FEATURE_COLS) & set(rd.fieldnames):
            return 0
        return sum(1 for row in rd if any(row.get(k) == old for k in _FEATURE_COLS))


def _scoring_tables(root, run):
    for pat in _SCORING_GLOBS:
        yield from sorted((Path(root) / run).glob(pat))

RENAME_RECORD = "run_renames.json"


class RenameError(RuntimeError):
    """The mapping cannot be applied safely; nothing has been changed."""


def _check_mapping(mapping, pkg_dir, results_roots):
    """Validate before touching anything. Raises RenameError, else returns the roots."""
    roots = [Path(r) for r in results_roots]
    for old, new in mapping.items():
        if not new or new != Path(new).name or new in {".", ".."}:
            raise RenameError(
                f"{new!r} is not a usable directory name — a run id becomes a "
                "subdirectory of the results root, so it must be a single path "
                "component")
        if old == new:
            raise RenameError(f"{old!r} maps to itself")
        for root in roots:
            if (root / new).exists():
                raise RenameError(
                    f"cannot rename {old!r} to {new!r}: {root / new} already exists. "
                    "Renaming onto an existing run would merge two corpora silently.")
    return roots


def _seen_anywhere(old, pkg_dir, roots):
    """Does this run id appear in ANY of the places a rename would touch?"""
    if any((r / old).exists() for r in roots):
        return True
    if (pkg_dir / "centerlines" / f"{old}.json").exists():
        return True
    for store in sorted((pkg_dir / "labels" / "by_annotator").glob("*.geojson")):
        gj = json.loads(store.read_text())
        for f in gj.get("features", []):
            if any(f.get("properties", {}).get(k) == old for k in _LABEL_KEYS):
                return True
    for csv_path in sorted((pkg_dir / "features").glob("*.csv")):
        with open(csv_path, newline="") as fh:
            rd = csv.DictReader(fh)
            if not rd.fieldnames or not set(_FEATURE_COLS) & set(rd.fieldnames):
                continue
            for row in rd:
                if any(row.get(k) == old for k in _FEATURE_COLS):
                    return True
    manifest = pkg_dir / "surveys.yaml"
    if manifest.exists() and f"id: {old}" in manifest.read_text():
        return True
    return False


def plan_rename(mapping, *, pkg_dir, results_roots):
    """What ``rename_runs`` would change, without changing it.

    Returns ``{"dirs": [...], "centerlines": [...], "label_polygons": {old: n},
    "feature_rows": {old: n}, "manifest": [...]}``.
    """
    pkg_dir = Path(pkg_dir)
    roots = _check_mapping(mapping, pkg_dir, results_roots)
    for old in mapping:
        if not _seen_anywhere(old, pkg_dir, roots):
            raise RenameError(
                f"run id {old!r} appears nowhere — no results directory, centerline, "
                "label polygon, feature row or manifest entry uses it. Check the "
                "spelling; a typo would otherwise report a silent no-op success.")

    plan = {"dirs": [], "centerlines": [], "label_polygons": {}, "feature_rows": {},
            "manifest": []}
    for old, new in mapping.items():
        for root in roots:
            if (root / old).is_dir():
                plan["dirs"].append((root / old, root / new))
        if (pkg_dir / "centerlines" / f"{old}.json").exists():
            plan["centerlines"].append((pkg_dir / "centerlines" / f"{old}.json",
                                        pkg_dir / "centerlines" / f"{new}.json"))
        n = 0
        for store in sorted((pkg_dir / "labels" / "by_annotator").glob("*.geojson")):
            gj = json.loads(store.read_text())
            n += sum(1 for f in gj.get("features", [])
                     if any(f.get("properties", {}).get(k) == old for k in _LABEL_KEYS))
        plan["label_polygons"][old] = n
        rows = 0
        for csv_path in sorted((pkg_dir / "features").glob("*.csv")):
            with open(csv_path, newline="") as fh:
                rd = csv.DictReader(fh)
                if not rd.fieldnames or not set(_FEATURE_COLS) & set(rd.fieldnames):
                    continue
                rows += sum(1 for row in rd
                            if any(row.get(k) == old for k in _FEATURE_COLS))
        plan["feature_rows"][old] = rows
        manifest = pkg_dir / "surveys.yaml"
        if manifest.exists() and f"id: {old}" in manifest.read_text():
            plan["manifest"].append(manifest)
    return plan


def rename_runs(mapping, *, pkg_dir, results_roots):
    """Apply ``mapping`` (``{old_id: new_id}``) everywhere. Returns the plan applied.

    Validation runs first and raises before anything is touched. The moves themselves
    are ordinary filesystem renames and text rewrites — if one fails midway the
    ``run_renames.json`` record is not written, so a partial state is detectable.
    """
    pkg_dir = Path(pkg_dir)
    plan = plan_rename(mapping, pkg_dir=pkg_dir, results_roots=results_roots)

    for src, dst in plan["dirs"]:
        shutil.move(str(src), str(dst))
        logger.info("  moved %s -> %s", src, dst)
    for src, dst in plan["centerlines"]:
        shutil.move(str(src), str(dst))
        logger.info("  moved %s -> %s", src, dst)

    inverse = {old: new for old, new in mapping.items()}

    # run-naming JSON inside each (now renamed) run directory, plus the centerlines
    for old, new in inverse.items():
        targets = [Path(r) / new / rel for r in results_roots for rel in _RUN_NAMED_JSON]
        targets.append(pkg_dir / "centerlines" / f"{new}.json")
        for t in targets:
            if not t.exists():
                continue
            d = json.loads(t.read_text())
            if d.get("run") == old:
                d["run"] = new
                t.write_text(json.dumps(d, indent=2))
                logger.info("  restamped run field in %s", t)

    # every annotator's label store
    for store in sorted((pkg_dir / "labels" / "by_annotator").glob("*.geojson")):
        gj = json.loads(store.read_text())
        touched = 0
        for f in gj.get("features", []):
            props = f.get("properties") or {}
            for k in _LABEL_KEYS:
                if props.get(k) in inverse:
                    props[k] = inverse[props[k]]
                    touched += 1
        if touched:
            store.write_text(json.dumps(gj, indent=2))
            logger.info("  restamped %d label propert(ies) in %s", touched, store.name)

    # every feature table
    for csv_path in sorted((pkg_dir / "features").glob("*.csv")):
        touched = _rewrite_run_columns(csv_path, inverse)
        if touched:
            logger.info("  rewrote %d cell(s) in %s", touched, csv_path.name)

    # the per-run scoring tables, at their NEW paths (the dirs moved above)
    for _old, new in inverse.items():
        for root in results_roots:
            for csv_path in _scoring_tables(root, new):
                touched = _rewrite_run_columns(csv_path, inverse)
                if touched:
                    logger.info("  rewrote %d cell(s) in %s", touched,
                                csv_path.relative_to(root))

    # the survey manifest — line-oriented so comments and anchors survive
    manifest = pkg_dir / "surveys.yaml"
    if manifest.exists():
        text = manifest.read_text()
        for old, new in inverse.items():
            text = text.replace(f"id: {old}\n", f"id: {new}\n")
        manifest.write_text(text)

    _append_record(pkg_dir, mapping)
    return plan


def _append_record(pkg_dir, mapping):
    path = Path(pkg_dir) / RENAME_RECORD
    history = json.loads(path.read_text()) if path.exists() else []
    history.append({
        "renamed_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "mapping": dict(mapping),
    })
    path.write_text(json.dumps(history, indent=2))


def verify_renamed(new_ids, *, pkg_dir, results_roots, config=None):
    """Post-migration check on each renamed run.

    The failure a partial rename produces is silent: ``resolve_half_width`` misses and
    falls back to the config default with no error. But "fell back to config" is NOT
    by itself a failure — a reach that never had a traced centerline (every Mesa run)
    legitimately has no ``canal_trim.json`` and correctly uses the config W. The real
    signature is a run whose directory is gone, or whose ``canal_trim.json`` is present
    yet no longer resolves.

    Returns ``{new_id: {"ok": bool, "W": float, "source": str}}`` where ``source`` is
    ``"canal_trim.json"``, ``"config"``, ``"no-centerline"`` or ``"missing-dir"``.
    """
    from zanjerobot.ml.dataset import resolve_half_width

    out = {}
    for new in new_ids:
        run_dir = next((Path(r) / new for r in results_roots if (Path(r) / new).is_dir()),
                       None)
        if run_dir is None:
            out[new] = {"ok": False, "W": float("nan"), "source": "missing-dir"}
            continue
        has_meta = (run_dir / "03_sidescan" / "canal_trim.json").exists()
        W, src = resolve_half_width(run_dir, config)
        if not has_meta:
            # Never had a centerline; config W is the correct answer for this run.
            out[new] = {"ok": True, "W": W, "source": "no-centerline"}
        else:
            out[new] = {"ok": src == "canal_trim.json", "W": W, "source": src}
    return out


def discover_results_roots(pkg_dir):
    """Every ``results*`` directory under ``pkg_dir`` that looks like a results root.

    The caller must not have to remember which trees exist. A root passed and a root
    forgotten fail differently: the forgotten one keeps the OLD directory names while
    the manifest, labels and feature tables carry the new ones, so
    ``resolve_half_width`` misses there and silently returns the config default
    instead of the reach's traced W. Worse, ``find_stale_ids`` only scans the roots it
    is given, so a partial rename that skips a root also verifies CLEAN — the check
    that exists to catch this cannot see the tree it was not told about.

    "Looks like a root" = a directory holding at least one subdirectory. That admits a
    backup or an archived tree, which is harmless: renaming only touches directories
    whose name is one of the old ids.
    """
    pkg_dir = Path(pkg_dir)
    return sorted((p for p in pkg_dir.glob("results*")
                   if p.is_dir() and any(c.is_dir() for c in p.iterdir())),
                  key=lambda p: p.name)


def find_stale_ids(old_ids, *, pkg_dir, results_roots):
    """Old ids still present anywhere — the real corruption signature after a rename.

    Returns ``{old_id: [where, ...]}``, empty when the migration was complete.
    """
    pkg_dir = Path(pkg_dir)
    roots = [Path(r) for r in results_roots]
    stale = {}
    for old in old_ids:
        where = []
        where += [str(r / old) for r in roots if (r / old).exists()]
        if (pkg_dir / "centerlines" / f"{old}.json").exists():
            where.append(str(pkg_dir / "centerlines" / f"{old}.json"))
        for store in sorted((pkg_dir / "labels" / "by_annotator").glob("*.geojson")):
            gj = json.loads(store.read_text())
            n = sum(1 for f in gj.get("features", [])
                    if any((f.get("properties") or {}).get(k) == old for k in _LABEL_KEYS))
            if n:
                where.append(f"{store} ({n} polygon(s))")
        for csv_path in sorted((pkg_dir / "features").glob("*.csv")):
            n = _csv_hits(csv_path, old)
            if n:
                where.append(f"{csv_path} ({n} row(s))")
        # Scoring tables are scanned under EVERY run dir, not just `old`: after a rename
        # the directory carries the new id while a missed table inside still holds the
        # dead one, which is precisely the state this check exists to catch.
        for root in results_roots:
            rp = Path(root)
            if not rp.is_dir():
                continue
            for run_dir in sorted(p for p in rp.iterdir() if p.is_dir()):
                for csv_path in _scoring_tables(rp, run_dir.name):
                    n = _csv_hits(csv_path, old)
                    if n:
                        where.append(f"{csv_path} ({n} row(s))")
        manifest = pkg_dir / "surveys.yaml"
        if manifest.exists() and f"id: {old}" in manifest.read_text():
            where.append(str(manifest))
        if where:
            stale[old] = where
    return stale
