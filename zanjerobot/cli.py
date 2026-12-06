import json
import logging
from pathlib import Path

import click
from zanjerobot.config import load_config
# Just a module constant (zanjerobot/stages/objects.py defers its heavy imports to call
# time), so importing it here does not pull in the scientific stack. `batch`'s
# objects step builds its scoring windows at this SAME geometry -- reading the
# option defaults from here rather than duplicating the numbers is what keeps the
# two from drifting apart.
from zanjerobot.stages.objects import DEFAULT_WINDOWING

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

#: The labeled training corpus. Protected: `extract-features` refuses to write rows
#: here that subsystem 4 cannot use (see the centerline guard in extract_features_cmd).
DEFAULT_FEATURES_CSV = "features/features.csv"


def _holds_framed_rows(csv_path):
    """True when ``csv_path`` already holds feature rows with a resolved centerline
    frame (any finite ``n_signed``) — i.e. it IS a feature table someone built with
    a frame, wherever it lives.

    This is the CONTENT key of the corpus guard. The path key alone is
    CWD-dependent (both sides of the comparison resolve against the working
    directory), so from any other CWD an ``--out`` naming the real corpus slips
    past it. Content alone is not enough either: a fresh or empty corpus has no
    rows to key on, and the first write is exactly when a frameless table is most
    likely to be created and then built upon — so the guard uses path OR content.
    A file that cannot be read as a feature table is simply not a framed corpus.
    """
    p = Path(csv_path)
    if not p.exists():
        return False
    try:
        import numpy as np
        import pandas as pd
        n = pd.read_csv(p, usecols=["n_signed"])["n_signed"].to_numpy(float)
    except Exception:                # missing column / empty / not a CSV at all
        return False
    return bool(np.isfinite(n).any())


@click.group()
@click.version_option(version="0.1.0")
def main():
    """Zanjerobot canal inspection pipeline."""
    pass


@main.command()
@click.argument("sl3_files", nargs=-1, required=True, type=click.Path(exists=True))
@click.option("--output", "-o", default="results", help="Output directory")
@click.option("--config", "-c", default=None, help="Path to zanjerobot_config.yaml")
@click.option("--row-start", type=int, default=None)
@click.option("--row-end", type=int, default=None)
@click.option("--no-sidescan", is_flag=True,
              help="Skip the sidescan stage (faster; sidescan does not drive the sediment result)")
@click.option("--no-pdf", is_flag=True,
              help="Write only PNG figures, no PDF companions (avoids stalls on cloud-synced folders)")
@click.option("--crop-distance", nargs=2, type=float, default=None,
              metavar="LO HI",
              help="Keep only pings within [LO, HI] metres on the 0-based distance axis "
                   "(e.g. to drop a launch/recovery excursion at an end)")
@click.option("--exclude-distance", nargs=2, type=float, default=None,
              metavar="LO HI",
              help="Drop pings in [LO, HI] metres (a MIDDLE band) and keep the rest "
                   "(e.g. an on-land portage partway through the survey)")
@click.option("--bin", "bin_files", multiple=True, type=click.Path(exists=True),
              help="ArduPilot .BIN log(s) covering this survey. When given, ping "
                   "positions come from the Here4 (RTK-capable) GPS in the log for "
                   "downscan AND sidescan; pings the log does not cover are dropped "
                   "(no Lowrance fallback). Repeat for a split log (part_1/part_2).")
def process(sl3_files, output, config, row_start, row_end, no_sidescan, no_pdf,
            crop_distance, exclude_distance, bin_files):
    """Process one survey into one run directory.

    Several .sl3 files may be given when they are ONE continuous survey that a
    recorder rollover split across files; they are merged in time order. Files from
    different surveys must be processed separately — run_ingest refuses to merge
    sources that overlap in time or disagree on max_range.
    """
    from zanjerobot.stages.ingest import run_ingest
    from zanjerobot.stages.downscan import run_downscan
    from zanjerobot.stages.sidescan import run_sidescan
    from zanjerobot.stages.integration import run_integration
    from zanjerobot.core import plotting

    cfg    = load_config(config)
    if no_pdf:
        plotting.SAVE_PDF = False
    # Unwrapped when there is one file, so metadata.source_file stays a string and
    # every existing run artifact keeps the shape it has always had.
    sl3_arg = sl3_files[0] if len(sl3_files) == 1 else list(sl3_files)
    ingest = run_ingest(sl3_arg, output, cfg, row_start=row_start, row_end=row_end,
                        bin_paths=list(bin_files) or None)
    ds     = run_downscan(ingest["downscan_csv"], output, cfg, mode="single",
                          crop_distance=crop_distance or None,
                          exclude_distance=exclude_distance or None)

    ss = None
    if not no_sidescan and ingest["metadata"].get("has_sidescan"):
        # The stretch downscan just dropped, as the UTC intervals it reports —
        # run_sidescan RECORDS them (and flags labels/windows later), it does not cut
        # the imagery. The metre spec is passed for the record's human-readable half
        # only: it lives on downscan's 3D path axis and must not be re-resolved here.
        ss = run_sidescan(ingest["sonar"], ds["obstruction_geojson"], output, cfg,
                          bin_df=ingest.get("bin_df"),
                          exclude_time_ranges=ds.get("excluded_time_ranges"),
                          exclude_spec=exclude_distance or None,
                          shared_preprocessing=ingest["metadata"].get("shared_preprocessing"))

    run_integration(ds, ss, output, cfg)

    sv = ds.get("section_summary")
    if sv:
        click.echo(
            f"SECTION: "
            f"{sv['flagged_fraction']*100:.0f}% of {sv['window_m']:.0f} m windows flagged "
            f"({len(ds['obstruction_zones'])} candidate locations); "
            f"zones/100m={sv['zones_per_100m']:.2f}"
        )
        click.echo(
            "  No clean/dirty verdict is produced. The corpus labels are ADMINISTRATIVE "
            "— a survey is called dirty because it is scheduled for cleaning, not "
            "because sediment was measured — so no cutoff fitted to them means "
            "anything. Triage on the percentage above. Detections scale with ping "
            "density, so survey at a consistent speed."
        )

    click.echo(f"Detected {len(ds['obstruction_zones'])} obstruction zone(s)")
    for z in ds["obstruction_zones"]:
        click.echo(
            f"  {z['start_distance_m']:.0f}–{z['end_distance_m']:.0f} m  "
            f"{z['mean_offset_m']*100:.1f} cm  {z['severity']}"
        )


@main.command()
@click.argument("sl3_files", nargs=-1, type=click.Path(exists=True))
@click.option("--output", "-o", default="comparison", help="Output directory")
@click.option("--config", "-c", default=None, help="Path to zanjerobot_config.yaml")
def compare(sl3_files, output, config):
    """Compare multiple .sl3 files of the same canal segment."""
    if len(sl3_files) < 2:
        raise click.UsageError("compare requires at least 2 .sl3 files")
    from zanjerobot.stages.ingest import run_ingest
    from zanjerobot.stages.downscan import run_downscan
    from zanjerobot.stages.integration import run_integration

    cfg     = load_config(config)
    ingest_a = run_ingest(sl3_files[0], output, cfg)
    ingest_b = run_ingest(sl3_files[1], f"{output}_b", cfg)
    ds = run_downscan(
        ingest_a["downscan_csv"], output, cfg,
        mode="compare",
        comparison_csv=ingest_b["downscan_csv"],
    )
    run_integration(ds, None, output, cfg)

    click.echo(f"Comparison detected {len(ds['obstruction_zones'])} obstruction zone(s)")
    for z in ds["obstruction_zones"]:
        click.echo(
            f"  {z['start_distance_m']:.0f}–{z['end_distance_m']:.0f} m  "
            f"{z['mean_offset_m']*100:.1f} cm  {z['direction']}"
        )


@main.command("gps-timeseries")
@click.option("--bin", "bin_files", required=True, multiple=True,
              type=click.Path(exists=True),
              help="ArduPilot .BIN log (Here4 GPS). Repeat for a split log "
                   "(part_1/part_2), concatenated by time.")
@click.option("--sl3", "sl3_file", required=True, type=click.Path(exists=True),
              help="Lowrance .sl3 sonar file whose GPS track to overlay.")
@click.option("--output", "-o", default="results/gps_timeseries",
              help="Output directory for the figure")
@click.option("--label", default=None,
              help="Name for the figure file / title (default: the .sl3 stem)")
@click.option("--instance", type=int, default=0,
              help="GPS unit (I field) to read from the .BIN for multi-GPS logs")
@click.option("--channel", default="primary",
              help="sonarlight survey channel to pull the sl3 GPS from")
def gps_timeseries(bin_files, sl3_file, output, label, instance, channel):
    """Plot both GPS tracks (.BIN and .sl3) as longitude-vs-time and
    latitude-vs-time, on a shared UTC axis, to check the two receivers' clocks
    agree. Swap files freely with --bin / --sl3 to graph a new pair.
    """
    from pathlib import Path
    from zanjerobot.analysis import gps_compare as gc

    label = label or Path(sl3_file).stem
    out_dir = Path(output)
    out_path = out_dir / f"{label}_gps_timeseries.png"
    saved = gc.plot_gps_time_series_files(
        list(bin_files), sl3_file, out_path, label=label,
        instance=instance, channel=channel)
    click.echo(f"GPS time-series figure: {saved}")


@main.command()
@click.argument("results_dir", type=click.Path(exists=True))
@click.option("--format", "fmt", type=click.Choice(["html", "pdf"]), default="html")
def report(results_dir, fmt):
    """Generate a report from a results directory."""
    from zanjerobot.stages.report import run_report
    cfg = load_config()
    html_path = run_report(results_dir, fmt=fmt, config=cfg)
    click.echo(f"Report: {html_path}")


@main.command()
@click.option("--config", "-c", default=None, help="Path to zanjerobot_config.yaml")
@click.option("--runs", "runs_yaml", default="runs.yaml", help="Path to runs.yaml")
@click.option("--output", "-o", default="tuning", help="Output directory")
@click.option("--reingest", is_flag=True, help="Force re-parsing every .sl3")
@click.option("--edge-trim", "edge_trim_m", type=float, default=None)
@click.option("--population-k", "population_k", type=float, default=None)
@click.option("--comparability-tau", "comparability_tau", type=float, default=None)
@click.option("--sensitivity-factor", "sensitivity_factor", type=float, default=None)
@click.option("--min-separation-k", "min_separation_k", type=float, default=None)
@click.option("--min-separation-pp", "min_separation_pp", type=float, default=None)
@click.option("--unlock-holdout", is_flag=True)
@click.option("--allow-missing", is_flag=True, help="Skip missing .sl3 instead of raising (R6)")
@click.option("--reference-min-offset", "reference_min_offset_m", type=float, default=None)
def tune(config, runs_yaml, output, reingest, edge_trim_m, population_k, comparability_tau,
         sensitivity_factor, min_separation_k, min_separation_pp, unlock_holdout,
         allow_missing, reference_min_offset_m):
    """Tune downscan parameters across all registered runs (clean reference model)."""
    from zanjerobot.stages.tuning import run_tuning_comparison
    cfg = load_config(config)
    res = run_tuning_comparison(
        cfg, runs_yaml, output_dir=output, reingest=reingest,
        reference_min_offset_m=reference_min_offset_m, unlock_holdout=unlock_holdout,
        edge_trim_m=edge_trim_m, population_k=population_k,
        comparability_tau=comparability_tau, sensitivity_factor=sensitivity_factor,
        min_separation_k=min_separation_k, min_separation_pp=min_separation_pp,
        allow_missing=allow_missing,
    )
    m = res["metrics"]
    click.echo(f"used {len(m)} runs; separates_overall={res['separates_overall']} "
               f"(assessable={res['separates_assessable']}, pooled={res['pooled']}, "
               f"not_assessable={res['n_not_assessable']})")
    for _, row in m.iterrows():
        click.echo(f"  {row['run_id']:<16} {row['label']:<6} anomaly_fraction={row['anomaly_fraction']:.1f}%")


@main.command("validate-detector")
@click.option("--config", "-c", default=None, help="Path to zanjerobot_config.yaml")
@click.option("--runs", "runs_yaml", default="runs.yaml", help="Path to runs.yaml")
@click.option("--output", "-o", default="detector_validation", help="Output directory")
@click.option("--cache-dir", default="tuning", help="Where to look for cached ingest CSVs")
@click.option("--reingest", is_flag=True, help="Force re-parsing every .sl3")
@click.option("--edge-trim", "edge_trim_m", type=float, default=None,
              help="Override edge_trim_m (metres trimmed off each survey end)")
def validate_detector(config, runs_yaml, output, cache_dir, reingest, edge_trim_m):
    """Run the localized-shallowing detector across all labeled runs and report separation."""
    from zanjerobot.stages.detector_validation import run_detector_validation
    cfg = load_config(config)
    res = run_detector_validation(cfg, runs_yaml, output_dir=output,
                                  cache_dir=cache_dir, reingest=reingest,
                                  edge_trim_m=edge_trim_m)
    for _, row in res["table"].iterrows():
        click.echo(
            f"  {row['run_id']:<16} {row['label']:<6} "
            f"dirty_windows={row['dirty_window_pct']:5.1f}%  "
            f"zones/100m={row['zones_per_100m']:.2f}"
        )
    s = res["separation"]
    click.echo(
        f"clean_max={s['clean_max_pct']:.1f}%  dirty_min={s['dirty_min_pct']:.1f}%  "
        f"margin={s['margin_pp']:+.1f}pp  separates={s['separates']}"
    )


@main.command()
@click.option("--surveys", "surveys_yaml", default="surveys.yaml",
              type=click.Path(exists=True),
              help="Survey manifest (see zanjerobot/stages/batch.py).")
@click.option("--output", "-o", default="results", help="Output root; one dir per survey")
@click.option("--config", "-c", default=None, help="Path to zanjerobot_config.yaml")
@click.option("--no-sidescan", is_flag=True, help="Downscan only")
@click.option("--no-pdf", is_flag=True,
              help="PNG figures only, no PDF companions. The PDF of a large sidescan "
                   "waterfall embeds a multi-megapixel raster and STALLS with Errno 60 "
                   "on cloud-synced folders — it killed 2 of 11 surveys in a real batch. "
                   "Use this whenever the output root is on iCloud/Dropbox/OneDrive.")
@click.option("--only", multiple=True,
              help="Process only these survey ids (repeatable).")
@click.option("--no-objects", is_flag=True,
              help="Skip the scoring-window + embedding step (05_objects/windows.csv "
                   "and embeddings_vgg19.*) that feeds the optional linear-probe "
                   "detector. That step never runs detect-objects and never changes "
                   "the deployed detector's defaults.")
def batch(surveys_yaml, output, config, no_sidescan, no_pdf, only, no_objects):
    """Process every survey in a manifest into its own run directory.

    ingest -> downscan -> sidescan -> integration -> objects (scoring windows +
    embeddings, for every survey with sidescan AND a traced canal trim; surveys
    without one, e.g. every Mesa run, skip it — pass --no-objects to skip it for all).

    One survey's failure is reported and the rest continue; the command exits
    non-zero if any failed, so a shell loop or CI job cannot mistake a partial
    corpus for a complete one.
    """
    from zanjerobot.stages.batch import load_surveys, run_batch
    from zanjerobot.core import plotting

    cfg = load_config(config)
    if no_pdf:
        plotting.SAVE_PDF = False
    surveys = load_surveys(surveys_yaml)
    if only:
        wanted = set(only)
        unknown = wanted - {s.id for s in surveys}
        if unknown:
            raise click.ClickException(
                f"--only names survey id(s) not in the manifest: {sorted(unknown)}")
        surveys = [s for s in surveys if s.id in wanted]

    summary = run_batch(surveys, output, cfg, no_sidescan=no_sidescan,
                        objects=not no_objects)

    click.echo(f"\n{len(summary['ok'])} ok, {len(summary['failed'])} failed")
    for sid in summary["ok"]:
        click.echo(f"  ok      {sid}")
    for sid, msg in summary["failed"].items():
        click.echo(f"  FAILED  {sid}: {msg}")
    if summary["failed"]:
        raise SystemExit(1)


@main.command("concat-features")
@click.argument("features_csvs", nargs=-1, required=True, type=click.Path(exists=True))
@click.option("--out", default="features/features.csv",
              help="Master table the model trains on.")
def concat_features_cmd(features_csvs, out):
    """Stack per-run feature tables into one master table.

    Refuses inputs extracted at different windowing geometry, inputs sharing a run
    id, and a differing column schema — each of which produces a table that is
    silently wrong rather than obviously broken.
    """
    from zanjerobot.stages.batch import concat_features

    report = concat_features(list(features_csvs), out)
    click.echo(f"{report.n_rows} rows from {len(report.runs)} run(s) -> {report.path}")
    for ov in report.overlaps:
        click.echo(
            f"  OVERLAP  {ov['run_a']} and {ov['run_b']} cover the same ground: "
            f"{ov['n_rows_a']}/{ov['n_total_a']} and {ov['n_rows_b']}/{ov['n_total_b']} "
            f"rows within {ov['radius_m']:.1f} m of the other run")
    if report.overlaps:
        click.echo("  Those metres are double-counted and will land on both sides of a "
                   "spatial CV split. Re-cut the sections, or accept it knowingly.")


@main.command("rename-runs")
@click.option("--map", "pairs", multiple=True, required=True, metavar="OLD=NEW",
              help="Rename OLD run id to NEW. Repeatable.")
@click.option("--results-root", "roots", multiple=True, default=(),
              type=click.Path(), help="Results root(s) to move directories in. "
                                      "Default: every results* tree under --pkg-dir. "
                                      "Pass explicitly only to narrow that, and it "
                                      "refuses to skip a tree it can see.")
@click.option("--pkg-dir", default=".", type=click.Path(exists=True),
              help="Where centerlines/, labels/, features/ and surveys.yaml live.")
@click.option("--dry-run", is_flag=True, help="Report what would change; change nothing.")
def rename_runs_cmd(pairs, roots, pkg_dir, dry_run):
    """Rename run ids everywhere they are used, atomically.

    A run id is the CV group on every label polygon, the key resolve_half_width looks
    up, a feature-table column and a manifest id — not just a directory. Renaming one
    place and not the others does not raise: the lookup misses and W falls back to the
    config default, silently producing a wrong trim band. This does all of them.
    """
    from pathlib import Path as _P
    from zanjerobot.stages.rename import (RenameError, discover_results_roots,
                                  find_stale_ids, plan_rename, rename_runs,
                                  verify_renamed)

    mapping = {}
    for pair in pairs:
        if "=" not in pair:
            raise click.ClickException(f"--map expects OLD=NEW, got {pair!r}")
        old, new = pair.split("=", 1)
        mapping[old.strip()] = new.strip()

    # A results tree left out of the rename keeps the OLD directory names while every
    # other consumer moves to the new ones, so resolve_half_width misses there and
    # falls back to the config W — and find_stale_ids, which only scans the roots it is
    # handed, then reports the migration CLEAN. So the default is every tree present,
    # and an explicit list that omits one is refused rather than trusted.
    present = discover_results_roots(pkg_dir)
    if roots:
        roots = [_P(r) for r in roots if _P(r).exists()]
        if not roots:
            raise click.ClickException("no existing --results-root given")
        given = {p.resolve() for p in roots}
        skipped = [p for p in present if p.resolve() not in given]
        if skipped:
            raise click.ClickException(
                "these results trees exist but were not passed: "
                + ", ".join(str(p) for p in skipped)
                + ". A rename that skips one leaves it holding the old ids while "
                  "labels, features and the manifest hold the new ones — and the "
                  "verify pass cannot see a tree it was not given, so it would report "
                  "the migration clean. Add them to --results-root, or move them aside.")
    else:
        roots = present
        if not roots:
            raise click.ClickException(
                f"no results* tree found under {pkg_dir} — pass --results-root")
        click.echo("results trees: " + ", ".join(str(p) for p in roots))

    try:
        fn = plan_rename if dry_run else rename_runs
        plan = fn(mapping, pkg_dir=pkg_dir, results_roots=roots)
    except RenameError as exc:
        raise click.ClickException(str(exc))

    click.echo(("WOULD RENAME" if dry_run else "RENAMED") + f" {len(mapping)} run(s):")
    for old, new in mapping.items():
        click.echo(f"  {old}  ->  {new}")
        click.echo(f"      {plan['label_polygons'].get(old, 0)} label polygon(s), "
                   f"{plan['feature_rows'].get(old, 0)} feature row(s)")
    for src, dst in plan["dirs"] + plan["centerlines"]:
        click.echo(f"      {src}  ->  {dst}")

    if dry_run:
        click.echo("")
        click.echo("(dry run - nothing changed)")
        return

    cfg = load_config(None)
    click.echo("")
    click.echo("VERIFY - half-width still resolves per run:")
    bad = []
    for new_id, r in verify_renamed(mapping.values(), pkg_dir=pkg_dir,
                                    results_roots=roots, config=cfg).items():
        note = {"no-centerline": "  (no traced centerline - config W is correct here)",
                "missing-dir": "  <- RESULTS DIRECTORY MISSING"}.get(r["source"], "")
        click.echo(f"  {new_id:32s} W = {r['W']} m  (from {r['source']}){note}")
        if not r["ok"]:
            bad.append(new_id)
    stale = find_stale_ids(mapping.keys(), pkg_dir=pkg_dir, results_roots=roots)
    for old_id, where in stale.items():
        click.echo(f"  STALE {old_id!r} still present in:")
        for w in where:
            click.echo(f"      {w}")
    if bad or stale:
        raise click.ClickException(
            "the rename left something inconsistent - see above. A half-resolved run "
            "id does not raise later; it silently falls back to the config half-width "
            "and mis-filters every row.")
    click.echo("  consistent - no old id remains anywhere")


@main.command("label-ingest")
@click.argument("export_geojson", type=click.Path(exists=True))
@click.option("--class", "label_class", required=True,
              type=click.Choice(["object", "background"]),
              help="Class stamped on every polygon in this export.")
@click.option("--group", default=None,
              help="CV group id (highest priority). Use for a finer reach.")
@click.option("--run-dir", default=None,
              help="results/<run> dir; its basename becomes the group when "
                   "--group is absent.")
@click.option("--annotator", required=True,
              help="Who drew these polygons (e.g. 'mz', 'prof', 'undergrad'). "
                   "Stamped on every feature and, unless --store overrides it, "
                   "selects that person's own store file. Required: an "
                   "unattributed label cannot be attributed afterwards.")
@click.option("--store", default=None, type=click.Path(),
              help="Accumulating label store (created if absent). Defaults to "
                   "labels/by_annotator/<annotator>.geojson — one file per person, "
                   "so two annotators never append to the same JSON blob.")
@click.option("--config", "-c", default=None, help="Path to zanjerobot_config.yaml. "
              "FALLBACK source for the non-blocking outside-canal warning; the run's "
              "03_sidescan/canal_trim.json wins when --run-dir has one, so a notebook "
              "CANAL_HALF_WIDTH_M is honoured over the yaml.")
def label_ingest(export_geojson, label_class, group, run_dir, annotator, store, config):
    """Ingest exported label polygons into an annotator's label store."""
    import numpy as np
    from zanjerobot.core.labels import (ingest_labels, normalise_annotator,
                                    store_path_for_annotator)

    grp = group or (Path(run_dir).name if run_dir else None)
    if not grp:
        raise click.UsageError(
            "group is required: pass --group NAME or --run-dir results/<run>")

    try:
        annotator = normalise_annotator(annotator)
    except ValueError as exc:
        raise click.UsageError(str(exc))
    store = store or str(store_path_for_annotator(annotator))

    # Canal frame for the outside-canal warning. Precedence matches every other
    # consumer (integration's map band, ml.dataset.resolve_half_width): the RUN's
    # 03_sidescan/canal_trim.json first — it records the exact centerline and W the
    # trim used, including a notebook CANAL_HALF_WIDTH_M that intentionally differs
    # from the yaml — and only then the configured centerline + canal_trim_half_width_m.
    # Resolving from config alone filtered labels at the yaml's W even when the run
    # was trimmed at another (2026-08-16).
    from zanjerobot.core.canal_frame import CenterlineFrame, load_centerline_geojson
    from zanjerobot.core.canal_trim import load_canal_trim_meta

    frame = half = None
    w_source = None
    meta = load_canal_trim_meta(run_dir) if run_dir else None
    if meta is not None and meta.get("half_width_m") is not None:
        poly_lat = np.asarray(meta["centerline_lat"], float)
        poly_lon = np.asarray(meta["centerline_lon"], float)
        if poly_lat.size >= 2:
            frame = CenterlineFrame(poly_lat, poly_lon,
                                    float(np.mean(poly_lat)), float(np.mean(poly_lon)))
            half = float(meta["half_width_m"])
            w_source = "canal_trim.json"
    if frame is None and config:
        sc = load_config(config).sidescan
        poly = (load_centerline_geojson(sc.canal_centerline_geojson)
                if sc.canal_centerline_geojson else None)
        if poly is not None:
            poly_lat, poly_lon = poly
            frame = CenterlineFrame(poly_lat, poly_lon,
                                    float(np.mean(poly_lat)), float(np.mean(poly_lon)))
            half = sc.canal_trim_half_width_m
            w_source = "config"
    if frame is not None:
        click.echo(f"Canal frame: half_width_m={half:g} (from {w_source})")

    try:
        rep = ingest_labels(export_geojson, label_class, grp, store,
                            annotator=annotator,
                            source_file=Path(export_geojson).name,
                            frame=frame, half_width_m=half)
    except (json.JSONDecodeError, OSError) as exc:
        raise click.ClickException(f"could not read label export {export_geojson}: {exc}")
    click.echo(f"Annotator: {annotator} → {store}")
    click.echo(
        f"Ingested {rep.added} label(s) into group '{grp}' "
        f"(skipped {rep.skipped_non_polygon} non-polygon, "
        f"{rep.skipped_duplicate} duplicate, "
        f"{rep.conflicting_class_skipped} class-conflict; "
        f"{rep.outside_canal_warned} outside-canal warned)")
    if rep.conflicting_class_skipped:
        click.echo(
            f"  ⚠ {rep.conflicting_class_skipped} polygon(s) already stored under a different "
            "class were skipped (contradictory labels — delete the existing ones to reclassify)")
    if len(rep.group_classes) < 2:
        have = sorted(rep.group_classes) or ["none"]
        click.echo(
            f"⚠ group '{grp}' has only class(es) {have} — add the other class "
            f"for supervised classification")


@main.command("extract-features")
@click.option("--run-dir", required=True, type=click.Path(exists=True))
@click.option("--labels", required=True, type=click.Path(exists=True))
@click.option("--config", type=click.Path(exists=True), default=None)
@click.option("--out", default=None,
              help="Output CSV. Defaults to features/features.csv (the labeled "
                   "training corpus) — but that default is refused when --all-windows "
                   "is set, since --all-windows produces a much larger SCORING table "
                   "that would silently overwrite the corpus. Pass --out explicitly "
                   "with --all-windows, e.g. <run-dir>/05_objects/windows.csv.")
@click.option("--window-m", default=DEFAULT_WINDOWING["window_m"], type=float)
@click.option("--range-m", default=DEFAULT_WINDOWING["range_m"], type=float)
@click.option("--stride-frac", default=DEFAULT_WINDOWING["stride_frac"], type=float)
@click.option("--k-shadow", default=DEFAULT_WINDOWING["k_shadow"], type=float)
@click.option("--glcm-levels", default=DEFAULT_WINDOWING["glcm_levels"], type=int)
@click.option("--glcm-distance", default=DEFAULT_WINDOWING["glcm_distance"], type=int)
@click.option("--all-windows", is_flag=True,
              help="Also emit windows outside every label polygon (class/group blank) — "
                   "the scoring table for `zanjerobot detect-objects`. Requires --out.")
def extract_features_cmd(run_dir, labels, config, out, window_m, range_m, stride_frac,
                         k_shadow, glcm_levels, glcm_distance, all_windows):
    """Extract per-window object features from a run into an accumulating CSV."""
    from pathlib import Path as _P
    from zanjerobot.core.object_features import (extract_features, write_feature_rows,
                                             write_windowing_meta)
    from zanjerobot.core.canal_frame import CenterlineFrame, load_centerline_geojson
    if out is None:
        if all_windows:
            raise click.ClickException(
                "--out is required when --all-windows is set: the default "
                "features/features.csv is the LABELED TRAINING CORPUS, and "
                "--all-windows writes a much larger SCORING table that would "
                "silently overwrite it. Pass --out explicitly, e.g. "
                "--out <run-dir>/05_objects/windows.csv")
        out = DEFAULT_FEATURES_CSV
    import numpy as _np
    from zanjerobot.core.canal_trim import find_trim_spec

    frame = None
    nadir_blank_m = 0.3
    # The RUN's own trim wins over config: canal_centerline_geojson is ONE global
    # path applied to every run, so framing a run against another reach's centerline
    # produces garbage n_signed/s_along with no error at all. Same precedence as
    # label-ingest and integration's ±W band.
    spec, spec_source = find_trim_spec(run_dir)
    if spec is not None:
        plat = _np.asarray(spec["centerline_lat"], float)
        plon = _np.asarray(spec["centerline_lon"], float)
        frame = CenterlineFrame(plat, plon, float(_np.mean(plat)), float(_np.mean(plon)))
        click.echo(f"Canal frame: {spec_source} centerline "
                   f"({len(plat)} pts, W={spec['half_width_m']:g})")
    if config:
        cfg = load_config(config)
        nadir_blank_m = float(cfg.sidescan.nadir_blank_m)
        if frame is None:
            trace = load_centerline_geojson(
                getattr(cfg.sidescan, "canal_centerline_geojson", None))
            if trace is not None:
                plat, plon = trace
                frame = CenterlineFrame(plat, plon,
                                        float(_np.mean(plat)), float(_np.mean(plon)))
                click.echo("Canal frame: config canal_centerline_geojson — WARNING: this "
                           "is a global path, confirm it is THIS run's reach")
    if frame is None:
        # Frameless rows carry NaN n_signed/s_along, so they can be neither
        # artifact-filtered (|n_signed| <= W - margin) nor spatially blocked
        # (cv splits on s_along) -- and they land in the corpus under their own
        # `group`, flipping make_splitter to leave-one-group-out, which then dies
        # on the all-NaN group. Protect the corpus by DESTINATION, so naming it
        # explicitly is not an escape hatch; writing elsewhere still is. Keyed on
        # path OR content: the path key covers a fresh/empty corpus at the default
        # location, the content key covers the corpus reached from any other CWD
        # (the path comparison is CWD-relative on both sides).
        if (_P(out).resolve() == _P(DEFAULT_FEATURES_CSV).resolve()
                or _holds_framed_rows(out)):
            raise click.ClickException(
                f"no centerline resolved, so n_signed/s_along would be NaN -- refusing "
                f"to write those rows into {out}: it is the LABELED TRAINING CORPUS "
                f"(the default corpus path, or a table already holding framed rows, "
                f"which this write would REPLACE for this run). Pass --config with a "
                f"valid sidescan.canal_centerline_geojson, or send this extraction "
                f"somewhere else with --out.")
        click.echo("note: no centerline configured -> n_signed/s_along will be NaN")
    try:
        rows = extract_features(run_dir, labels, frame=frame, window_m=window_m,
                                range_m=range_m, stride_frac=stride_frac, k_shadow=k_shadow,
                                glcm_levels=glcm_levels, glcm_distance=glcm_distance,
                                nadir_blank_m=nadir_blank_m, all_windows=all_windows)
    except FileNotFoundError as exc:
        raise click.ClickException(str(exc))
    n = write_feature_rows(rows, out, _P(run_dir).name)
    meta_path = write_windowing_meta(out, window_m=window_m, range_m=range_m,
                                     stride_frac=stride_frac, nadir_blank_m=nadir_blank_m,
                                     k_shadow=k_shadow, glcm_levels=glcm_levels,
                                     glcm_distance=glcm_distance)
    by_class = {}
    for r in rows:
        by_class[r["class"] or "(unlabeled)"] = by_class.get(r["class"] or "(unlabeled)", 0) + 1
    click.echo(f"wrote {n} feature row(s) to {out}  (by class: {by_class or 'none'})")
    click.echo(f"windowing provenance -> {meta_path}")


def _fmt_window(m):
    return (f"PR-AUC {m['pr_auc']:.3f}  ROC-AUC {m['roc_auc']:.3f}  "
            f"P {m['precision']:.3f}  R {m['recall']:.3f}  F1 {m['f1']:.3f}  "
            f"@thr {m['threshold']:.3f}  (n={m['n']}, prevalence {m['prevalence']:.3f})")


def _fmt_object(m):
    return (f"hit rate {m['hit_rate']:.3f} ({m['n_hit']}/{m['n_object_polys']} polygons)  "
            f"reachable hit rate {m['hit_rate_reachable']:.3f} ({m['n_hit_reachable']}/"
            f"{m['n_object_polys_reachable']} polygons with >= {m['min_windows']} windows)  "
            f"{m['n_detections']} detection(s), {m['n_fp_clusters']} FP cluster(s)  "
            f"{m['fp_per_100m']:.2f} FP/100 m over {m['labeled_extent_m']:.0f} m "
            f"of LABELED extent  (min_windows={m['min_windows']})")


#: The three HAND feature sets, always reported in train-detector's ablation.
_HAND_FEATURE_SETS = ("full", "acoustic", "context")


def _ablation_sets(feature_set):
    """The feature_sets to pass to ``evaluate.ablation_table``: the three hand sets,
    plus the model's own ``feature_set`` appended once when it is not already one of
    them (e.g. "vgg19" -> a fourth row). A hand-feature model (full/acoustic/context)
    gets exactly the three, in the same order as today, so its ablation output is
    byte-identical to before this helper existed."""
    if feature_set in _HAND_FEATURE_SETS:
        return _HAND_FEATURE_SETS
    return _HAND_FEATURE_SETS + (feature_set,)


#: --cv-mode choices; objects.cv_mode is validated against the same list.
CV_MODES = ("chain", "group", "block", "auto", "both")


@main.command("embed-windows")
@click.option("--run-dir", "run_dirs", multiple=True, required=True,
              type=click.Path(exists=True),
              help="A run with 05_objects/windows.csv. Repeatable.")
@click.option("--weights", default=None, type=click.Path(),
              help="VGG19 ImageNet weights (.pth). Default: the torchvision cache path. "
                   "Never downloaded.")
@click.option("--device", default=None, help="mps | cpu | cuda (default: mps if available).")
@click.option("--batch", default=128, type=int, show_default=True)
def embed_windows_cmd(run_dirs, weights, device, batch):
    """Frozen VGG19 (relu4_4, GAP -> 512) embedding of every window in each run's
    windows.csv, written to 05_objects/embeddings_vgg19.* for the linear_probe model.
    Needs PyTorch: pip install 'zanjerobot[cnn]'."""
    from pathlib import Path as _P
    weights_path = _P(weights) if weights else None
    try:
        from zanjerobot.ml import cnn
        weights_path = weights_path or cnn.WEIGHTS_PATH
        for rd in run_dirs:
            n = cnn.embed_run(rd, weights_path=weights_path,
                              device=device, batch=batch, log=click.echo)
            click.echo(f"{rd}: {n} window embedding(s) -> {_P(rd) / '05_objects' / 'embeddings_vgg19.npy'}")
    except (ImportError, FileNotFoundError) as exc:
        raise click.ClickException(str(exc))
    except ValueError as exc:
        # load_extractor's sha256 check (zanjerobot/ml/cnn.py) raises ValueError when the
        # weights file is present and loadable but is not the expected ImageNet VGG19
        # file -- named here so the operator sees which file to fix instead of a bare
        # traceback, and fails fast before load_state_dict / any embedding work.
        raise click.ClickException(str(exc))
    except RuntimeError as exc:
        # load_state_dict raises RuntimeError for a wrong-architecture or corrupt
        # .pth (missing/unexpected keys, shape mismatch) -- named here so the operator
        # sees which file to fix instead of a bare torch traceback.
        raise click.ClickException(f"failed to load VGG19 weights from {weights_path}: {exc}")


@main.command("train-detector")
# No defaults, deliberately. The old ones (features/features.csv, labels/labels.geojson)
# have not existed since labels moved to per-annotator stores, so the bare command failed
# on a path the user never typed. More importantly there is no canonical store to default
# to: measured 2026-09-03, the SAME model scores 0.162 on one annotator's polygons and
# 0.581 on another's, and the model ranking inverts between them. A default would pick one
# of those answers silently.
@click.option("--features", required=True, type=click.Path(exists=True),
              help="The labeled feature table for ONE annotator, e.g. "
                   "features/features_zw.csv. Built by `extract-features`.")
@click.option("--labels", required=True, type=click.Path(exists=True),
              help="That annotator's label store, e.g. "
                   "labels/by_annotator/zw.geojson. Must be the SAME annotator as "
                   "--features, or the label ids will not match the rows.")
@click.option("--config", type=click.Path(exists=True), default=None)
@click.option("--results-dir", default="results", type=click.Path(),
              help="Where per-run 03_sidescan/canal_trim.json lives (for W).")
# Default moved results -> results_v1 on 2026-09-09 with the tree rename, and back to
# results/ on 2026-09-23 once `zanjerobot batch` regenerated it (its canal_trim.json files are
# identical to results_v1's for all four traced reaches). This is NOT cosmetic: a
# --results-dir that does not hold the run gives resolve_half_width no canal_trim.json,
# and a MISSING file falls back to the config W (8.5) without warning — the traced
# reaches are 7.2-7.3, so every row would be artifact-filtered against a wall 1.2 m too
# far out.
@click.option("--kind", type=click.Choice(["lda", "logreg", "rf", "linear_probe"]),
              default=None, help="Overrides objects.model_kind. 'linear_probe' = the v3 "
              "candidate (use with --feature-set vgg19).")
@click.option("--feature-set", "feature_set",
              type=click.Choice(["full", "acoustic", "context", "vgg19"]), default=None,
              help="Overrides objects.feature_set. 'acoustic' drops depth/"
                   "ground_range/n_signed, which generalize badly across runs. 'vgg19' = "
                   "the 512-number VGG19 embedding (needs zanjerobot embed-windows first).")
@click.option("--cv-mode", "cv_mode",
              type=click.Choice(CV_MODES),
              default=None,
              help="How folds are built. Overrides objects.cv_mode (default 'chain'). "
                   "'auto': leave-one-run-out when the "
                   "corpus has >=2 runs, else spatial blocks within the one run. "
                   "'group': force leave-one-run-out (the strongest claim). 'block': "
                   "pooled spatial k-fold — fold k holds out contiguous block k of "
                   "EVERY run, i.e. 80/20 rotated on GROUND. 'chain': chained spatial "
                   "k-fold — every run laid end to end in canal order and the chain cut "
                   "into --cv-blocks equal lengths, each held out once (one long "
                   "stretch per fold, which may cross a run boundary). 'both': leave-one-run-out "
                   "AS the reported result, with the spatial fold scored beside it in "
                   "the same run — the two are meant to be quoted together, each with "
                   "its scope, and running them separately is how they drift apart. "
                   "There is no random-split "
                   "option: overlapping windows put the same object on both sides of a "
                   "random fold.")
@click.option("--cv-blocks", "cv_blocks", type=int, default=None,
              help="Contiguous along-track blocks PER RUN; with --cv-mode block this "
                   "is the number of folds (5 = 80/20 rotated five times); with "
                   "--cv-mode chain it is the number of equal lengths the chain is cut "
                   "into. Overrides objects.cv_blocks.")
@click.option("--chain-order", "chain_order", default=None,
              help="--cv-mode chain only: comma-separated run ids in canal order, e.g. "
                   "newsite_reach1_0707,newsite_reach2_tile1_0707,... Every labelled "
                   "run exactly once. Default: inferred from the window coordinates.")
@click.option("--half-width-m", "half_width_m", type=float, default=None,
              help="Overrides the resolved canal half-width W for every group.")
@click.option("--eval-labels", "eval_labels", default=None, type=click.Path(exists=True),
              help="A SECOND annotator's label store. Object-level metrics are also "
                   "reported against it — trained on one annotator, evaluated against "
                   "another, a stronger generalization claim than same-annotator CV.")
@click.option("--no-consensus", "no_consensus", is_flag=True,
              help="Disable consensus training for this run even though "
                   "objects.consensus_with is set. Train on --labels alone.")
@click.option("--consensus-with", "consensus_with", default=None,
              type=click.Path(exists=True),
              help="Overrides objects.consensus_with. A SECOND annotator's label store. "
                   "TRAIN only on windows both stores "
                   "label the same class; drop every disagreement, and every window the "
                   "second store never covered. Measured 2026-09-03: this beat training "
                   "on one full store by +0.208 (lda) / +0.225 (logreg) on a consensus "
                   "test set, and still tied or beat it on the OTHER store — the test "
                   "biased against it. It ABSTAINS on conflicts rather than resolving "
                   "them; picking a winner is `adjudicate-grid`'s job. Nothing is "
                   "deleted: the label stores are untouched.")
@click.option("--out", default="models/object_detector.joblib")
def train_detector_cmd(features, labels, config, results_dir, kind, feature_set,
                       cv_mode, cv_blocks, chain_order, half_width_m, eval_labels,
                       consensus_with, no_consensus, out):
    """Train the calibrated object-vs-background detector on the labeled feature table."""
    import json as _json
    from pathlib import Path as _P
    import numpy as np
    import pandas as pd
    from zanjerobot.core.object_features import load_label_polys
    from zanjerobot.ml import cv, dataset as ds, evaluate as ev, model as ml
    from zanjerobot.ml.report_panel import SCOPE_QUALIFIER

    cfg = load_config(config)
    o = cfg.objects
    cv_mode_source = "override" if cv_mode else "config"
    cv_mode = cv_mode or o.cv_mode
    if cv_mode not in CV_MODES:
        raise click.ClickException(
            f"cv_mode must be one of {list(CV_MODES)}, got {cv_mode!r} "
            f"(from {cv_mode_source})")
    click.echo(f"cv mode: {cv_mode} (from {cv_mode_source})")
    # Check the threshold policy now, not after minutes of ablation fits.
    try:
        ev.choose_threshold([0, 1], [0.0, 1.0], o.threshold_policy,
                            recall_at_least=o.threshold_recall, fixed=o.threshold_fixed)
    except ValueError as exc:
        raise click.ClickException(str(exc))
    if o.threshold_policy == "fixed":
        click.echo(f"threshold: fixed at {float(o.threshold_fixed):g} (objects.threshold_fixed)")
    if chain_order is not None and cv_mode != "chain":
        raise click.ClickException(
            f"--chain-order only applies to --cv-mode chain (got --cv-mode {cv_mode}); "
            "it would otherwise be silently ignored.")
    chain_order = ([r.strip() for r in chain_order.split(",") if r.strip()]
                   if chain_order is not None else None)
    kind_source = "override" if kind else "config"
    kind = kind or o.model_kind
    click.echo(f"model kind: {kind} (from {kind_source})")
    fset_source = "override" if feature_set else "config"
    feature_set = feature_set or o.feature_set
    if feature_set not in ds.FEATURE_SETS:
        raise click.ClickException(
            f"feature_set must be one of {sorted(ds.FEATURE_SETS)}, got "
            f"{feature_set!r} (from {fset_source})")
    cols = ds.FEATURE_SETS[feature_set]
    click.echo(f"feature set: {feature_set} (from {fset_source}) — {len(cols)} feature(s)")
    df = pd.read_csv(features)
    rows_in = len(df)

    # I1: a blank-class row carries no ground truth -- it is either an
    # --all-windows SCORING table (class/group deliberately blank) or a labeled
    # corpus --out accidentally overwrote with one. feature_matrix()/artifact_filter
    # both treat y as truth unconditionally, so a blank class silently encodes as
    # y=0 (background) rather than "unlabeled" -- refuse outright instead of
    # training on a corpus that is secretly half pseudo-background.
    blank_class = df["class"].isna() | (df["class"].astype(str).str.strip() == "")
    n_blank = int(blank_class.sum())
    if n_blank:
        raise click.ClickException(
            f"{n_blank} of {rows_in} row(s) in {features} have a blank 'class' — this "
            "looks like an --all-windows SCORING table, not a labeled training corpus "
            "(or --out was pointed at the corpus while running --all-windows). "
            "train-detector requires every row to carry a ground-truth class. "
            "Re-run extract-features WITHOUT --all-windows to build the training "
            "corpus, or point --features at the correct file.")

    # I2: windowing provenance -- extract-features writes windows_meta.json next to
    # its --out. Recording it here lets score_run catch a geometry mismatch later.
    windowing_path = _P(features).parent / "windows_meta.json"
    windowing_meta = None
    if windowing_path.exists():
        windowing_meta = _json.loads(windowing_path.read_text())
    else:
        click.echo(f"note: no windowing provenance at {windowing_path} — the model "
                   "sidecar will have no 'windowing' record, so score_run cannot check "
                   "for a geometry mismatch against this model. Re-extract with the "
                   "current extract-features to add it.")
    window_m_for_metrics = (float(windowing_meta["window_m"])
                            if windowing_meta and "window_m" in windowing_meta else 2.0)

    df = ds.attach_label_ids(df, labels)
    # Normalize before grouping: an all-missing group column reads back from CSV as
    # NaN, and pandas groupby drops NaN keys by default — that would silently skip
    # every row instead of surfacing the "no labeled group" error downstream.
    df["group"] = df["group"].fillna("").astype(str)

    # Consensus training-set filter. Applied BEFORE the artifact filter and the split so
    # every count, fold and metric downstream describes the corpus actually trained on.
    consensus_stats = None
    # Precedence: --no-consensus  >  --consensus-with  >  objects.consensus_with.
    # A CONFIGURED path that does not exist is a hard error, never a silent fallback to
    # full training: a default that quietly does not happen is exactly the confusion this
    # setting was added to end.
    consensus_source = "override" if consensus_with else "config"
    if no_consensus:
        consensus_with, consensus_source = None, "disabled"
        click.echo("consensus: DISABLED for this run (--no-consensus)")
    elif not consensus_with and o.consensus_with:
        cw = _P(o.consensus_with)
        if not cw.exists():
            raise click.ClickException(
                f"objects.consensus_with points at {o.consensus_with!r}, which does not "
                "exist. Consensus training is ON by default and must not silently not "
                "happen — fix the path, or pass --no-consensus to train on --labels "
                "alone for this run.")
        consensus_with = str(cw)
    if consensus_with:
        if str(consensus_with) == str(labels):
            raise click.ClickException(
                "--consensus-with must be a DIFFERENT label store than --labels; "
                "agreeing with itself would keep every row and mean nothing.")
        df, consensus_stats = ds.consensus_filter(df, consensus_with)
        click.echo(f"consensus with {consensus_with} (from {consensus_source}): "
                   f"{consensus_stats['rows_in']} -> {consensus_stats['rows_out']} row(s) "
                   f"({consensus_stats['agreed_object']} object, "
                   f"{consensus_stats['agreed_background']} background)")
        click.echo(f"  dropped {consensus_stats['disputed']} disputed (the two stores "
                   f"name different classes — left to adjudication) and "
                   f"{consensus_stats['uncovered']} uncovered (the second store drew "
                   f"nothing there — unadjudicated, NOT confirmed background).")
        if consensus_stats["rows_out"] == 0:
            raise click.ClickException(
                "consensus filter kept 0 rows — the two stores share no labelled ground. "
                "Check that both cover the same runs.")
        if consensus_stats["agreed_object"] == 0:
            raise click.ClickException(
                "consensus filter kept 0 OBJECT rows — nothing to learn from. The two "
                "stores agree on background only.")
        click.echo("  OBJECT metrics below are still scored against every polygon in "
                   "--labels, including the ones this filter removed from TRAINING. A "
                   "dropped polygon has no rows left to score, so it counts as a MISS: "
                   "the object hit rate is deliberately not flattered by the filter.")

    # W is resolved PER GROUP: each run's own trim recorded the half-width it used.
    kept, w_meta = [], {}
    for g, part in df.groupby("group", sort=True):
        run_dir = _P(results_dir) / str(g)
        W, src = ds.resolve_half_width(run_dir if run_dir.exists() else None, cfg,
                                       override=half_width_m)
        w_meta[str(g)] = {"value": None if not np.isfinite(W) else float(W), "source": src}
        click.echo(f"group {g!r}: W = {W:.3f} m (from {src})")
        kept.append(ds.artifact_filter(part, min_ground_range_m=o.min_ground_range_m,
                                       wall_margin_m=o.wall_margin_m, half_width_m=W))
    df = pd.concat(kept, ignore_index=True)

    # VGG19 features live in each run's own embedding file (spec 2026-09-29), joined by
    # window key. Strict: a training row without its embedding is refused, never dropped.
    from zanjerobot.ml import embeddings as _emb
    emb_record = None
    if _emb.needs_embeddings(cols):
        try:
            df = _emb.with_model_features(df, cols, lambda r: _P(results_dir) / str(r),
                                          strict=True)
        except _emb.EmbeddingError as exc:
            raise click.ClickException(str(exc))
        emb_record = {str(r): _emb.sha256_file(_P(results_dir) / str(r) / "05_objects" / _emb.META)
                      for r in sorted(df["run"].astype(str).unique())}
        click.echo(f"joined VGG19 embeddings for {len(emb_record)} run(s)")

    # Score-side parity: score_run marks windows whose features are not all finite
    # 'undecidable' (p = NaN) and never scores them, and fit_calibrated refuses
    # non-finite X by name — so the same rows are dropped here BEFORE the split is
    # built, loudly: the terminal gets the count and per-column breakdown, and the
    # sidecar records it. Degenerate features (sliver-window GLCM, flat-window
    # moments, unresolved n_signed) are a corpus fact worth seeing, not hiding.
    bad = ~np.isfinite(df[cols].to_numpy(float))
    n_nonfinite = int(bad.any(axis=1).sum())
    if n_nonfinite:
        per_col = {c: int(n) for c, n in zip(cols, bad.sum(axis=0)) if n}
        click.echo(f"dropped {n_nonfinite} row(s) with non-finite feature value(s) — "
                   f"score_run would mark these 'undecidable' too. By column: {per_col}")
        df = df.loc[~bad.any(axis=1)].reset_index(drop=True)

    y_all = (df["class"].astype(str).to_numpy() == "object")
    click.echo(f"rows: {rows_in} in -> {len(df)} after artifact filter "
               f"(ground_range >= {o.min_ground_range_m} m, |n| <= W - {o.wall_margin_m} m); "
               f"{int(y_all.sum())} object ({y_all.mean():.3f} prevalence)")

    try:
        n_blocks = o.cv_blocks if cv_blocks is None else int(cv_blocks)
        # 'both' = the across-run claim reported, the pooled-spatial diagnostic scored
        # beside it. The primary is 'group' so the headline never quietly becomes the
        # weaker number.
        split = cv.make_splitter(df, buffer_m=o.cv_buffer_m, n_blocks=n_blocks,
                                 mode=("group" if cv_mode == "both" else cv_mode),
                                 chain_order=chain_order)
    except (cv.DegenerateSplitError, ValueError) as exc:
        raise click.ClickException(str(exc))
    click.echo(f"CV: {split.mode}, {len(split.folds)} fold(s), scope={split.scope}")
    chain_meta = {}
    if cv_mode == "chain":
        chain_S, used_order = cv.chain_positions(df, chain_order)
        chain_meta = {"chain_order": used_order,
                      "chain_order_source": ("override" if chain_order is not None
                                             else "geography"),
                      # layout + fold->block map: lets score-grid (and any later
                      # scorer) find the fold that held out ANY window's stretch.
                      "chain": split.meta}
        click.echo(f"  chain ({chain_meta['chain_order_source']}): "
                   + " -> ".join(used_order)
                   + f"  ({np.nanmax(chain_S):.0f} m surveyed)")
        _runs = df["group"].astype(str).to_numpy()
        _obj = df["class"].astype(str).to_numpy() == "object"
        for k, (_tr, _te) in enumerate(split.folds):
            _parts = ", ".join(f"{g} {int((_runs[_te] == g).sum())}"
                               for g in used_order if (_runs[_te] == g).any())
            click.echo(f"  fold {k}: chain {np.nanmin(chain_S[_te]):.0f}-"
                       f"{np.nanmax(chain_S[_te]):.0f} m, test {len(_te)} rows "
                       f"({int(_obj[_te].sum())} object), train {len(_tr)}  [{_parts}]")
    click.echo(f"  {SCOPE_QUALIFIER.get(split.scope, '')}")

    ablation_sets = _ablation_sets(feature_set)
    click.echo("\nABLATION (out-of-fold, the three hand-feature sets — always "
               "reported together):")
    if len(ablation_sets) > len(_HAND_FEATURE_SETS):
        click.echo(f"  plus {feature_set!r} — this model's own feature set.")
    abl = ev.ablation_table(df, split, kinds=(kind,), feature_sets=ablation_sets,
                            policy=o.threshold_policy,
                            recall_at_least=o.threshold_recall,
                            balanced_weights=o.balanced_weights,
                            fixed=o.threshold_fixed)
    for _, r in abl.iterrows():
        dropped = r.get("n_dropped_nonfinite", 0)
        suffix = f"  ({dropped} row(s) dropped, non-finite)" if dropped else ""
        click.echo(f"  {r['feature_set']:<9}({r['n_features']:2d} feat)  "
                   f"PR-AUC {r['pr_auc']:.3f}  ROC-AUC {r['roc_auc']:.3f}  F1 {r['f1']:.3f}"
                   f"{suffix}")
    click.echo("  A `context` score near `full` would mean the headline reflects WHERE the "
               "operator drew, not what the sonar saw.")

    X, y, _, _ = ds.feature_matrix(df, feature_set)
    det = ml.fit_calibrated(X, y, split, kind=kind, balanced_weights=o.balanced_weights,
                            rf_min_samples_leaf=o.rf_min_samples_leaf,
                            feature_names=cols,
                            groups=df["group"].to_numpy(dtype=object),
                            threshold_policy=o.threshold_policy,
                            threshold_recall=o.threshold_recall,
                            threshold_fixed=o.threshold_fixed)
    m = det.oof_mask
    polys = load_label_polys(labels)
    thr = ev.choose_threshold(y[m], det.oof_p[m], o.threshold_policy,
                              recall_at_least=o.threshold_recall, fixed=o.threshold_fixed)
    thr_recall = ev.choose_threshold(y[m], det.oof_p[m], "recall_at_least",
                                     recall_at_least=o.threshold_recall)
    metrics = {}
    for tag, t in (("", thr), ("_recall_floor", thr_recall)):
        metrics["window" + tag] = ev.window_metrics(y[m], det.oof_p[m], t)
        metrics["window" + tag]["scope"] = split.scope
        # det.oof_p is already full-length (NaN at unmasked positions) — no need to
        # rebuild it from the masked slice.
        metrics["object" + tag] = ev.object_metrics(df, det.oof_p, t, label_polys=polys,
                                                    min_windows=o.min_windows,
                                                    window_m=window_m_for_metrics)
        metrics["object" + tag]["scope"] = split.scope

    # The REPORTED window metrics come from the nested per-fold operating points;
    # `thr` is retained only as the deployment threshold for scoring new runs.
    # metrics["window"] is what report_panel.detections_panel_html publishes, so the
    # nested block has to own that key and the pooled one is demoted beside it.
    metrics["window_pooled"] = metrics.pop("window")
    metrics["window"] = ev.nested_window_metrics(y, det.oof_p_nested, det.folds)
    metrics["window"]["scope"] = split.scope

    w = metrics["window"]
    click.echo(f"\nWINDOW  [nested-per-fold]  PR-AUC {w['pr_auc']:.3f}  "
               f"ROC-AUC {w['roc_auc']:.3f}  P {w['precision']:.3f}  "
               f"R {w['recall']:.3f}  F1 {w['f1']:.3f}  "
               f"(n={w['n']}, prevalence {w['prevalence']:.3f}, {w['n_folds']} folds)")
    click.echo("  Per-fold thresholds: "
               + ", ".join(f"{f.held_out_group}={f.threshold:.3f}" for f in det.folds))
    # The pooled figure above can sit below EVERY fold's own when folds differ in
    # prevalence (per-fold calibrations do not pool cleanly) — measured on the real
    # chain split: pooled 0.445, folds 0.56-0.91. Shown and kept so that is visible.
    from sklearn.metrics import average_precision_score as _ap
    fold_metrics = []
    click.echo("  PER FOLD (each fold's own held-out rows):")
    for k, f in enumerate(det.folds):
        te = f.test_idx[np.isfinite(det.oof_p_nested[f.test_idx])]
        n_obj = int(y[te].sum())
        pr = (float(_ap(y[te], det.oof_p_nested[te]))
              if 0 < n_obj < len(te) else None)
        fold_metrics.append({"fold": k, "held_out_group": f.held_out_group,
                             "n_test": int(len(te)), "n_object": n_obj, "pr_auc": pr})
        click.echo(f"    fold {k}: n={len(te)}  objects={n_obj}  PR-AUC "
                   + (f"{pr:.3f}" if pr is not None else "n/a (one class)"))

    # Cluster-bootstrap interval on the headline PR-AUC. Resampling ROWS would be wrong:
    # windows overlap 50% in both axes, so one object contributes ~7 near-identical rows
    # and a row bootstrap treats them as 7 observations — measured 5.2x too narrow. The
    # per-object interval is the working one; the per-run interval is what leave-one-run-
    # out's claim strictly implies but is far too wide to use at 4 runs, so it is printed
    # as the honest limit rather than quoted.
    _cl = ev.cluster_ids(df["label_id"].to_numpy(int))
    metrics["window"]["pr_auc_ci_object"] = ev.bootstrap_metric(
        y, det.oof_p_nested, _cl)
    metrics["window"]["pr_auc_ci_run"] = ev.bootstrap_metric(
        y, det.oof_p_nested, df["group"].astype(str).to_numpy())
    _co = metrics["window"]["pr_auc_ci_object"]
    _cr = metrics["window"]["pr_auc_ci_run"]
    click.echo(f"  PR-AUC 95% CI  [by object, n={_co['n_clusters']}]  "
               f"{_co['lo']:.3f} - {_co['hi']:.3f}   <- quote this one")
    click.echo(f"  PR-AUC 95% CI  [by run,    n={_cr['n_clusters']}]  "
               f"{_cr['lo']:.3f} - {_cr['hi']:.3f}   (what across-run generalization "
               "implies; too wide to be useful at this corpus size)")
    click.echo("  A difference smaller than the object interval is not a result. "
               "The effective sample size is the object count, not the row count.")
    click.echo(f"  Deployment threshold {thr:.3f} — for scoring NEW runs only, never "
               "for a reported number.")
    pooled_note = ("threshold set outside training (objects.threshold_fixed), not fit "
                   "on these rows" if o.threshold_policy == "fixed" else
                   "threshold fit on the rows it scores, BIASED, shown for comparison only")
    click.echo(f"WINDOW  [{o.threshold_policy}, pooled — {pooled_note}]\n      "
               f"{_fmt_window(metrics['window_pooled'])}")
    click.echo(f"OBJECT  [{o.threshold_policy}]      {_fmt_object(metrics['object'])}")
    click.echo(f"WINDOW  [recall >= {o.threshold_recall}]  "
               f"{_fmt_window(metrics['window_recall_floor'])}")
    click.echo(f"OBJECT  [recall >= {o.threshold_recall}]  "
               f"{_fmt_object(metrics['object_recall_floor'])}")
    secondary_meta = None
    if cv_mode == "both":
        # The two splits answer different questions and the weaker one always scores
        # higher, so quoting either alone invites quoting the flattering one. Scoring
        # them in ONE run means they cannot drift apart across sessions, and the
        # sidecar carries the pair with a scope on each.
        try:
            split_b = cv.make_splitter(df, buffer_m=o.cv_buffer_m, n_blocks=n_blocks,
                                       mode="block")
        except cv.DegenerateSplitError as exc:
            click.echo(f"\n(no pooled-spatial companion: {exc})")
        else:
            det_b = ml.fit_calibrated(X, y, split_b, kind=kind,
                                      balanced_weights=o.balanced_weights,
                                      rf_min_samples_leaf=o.rf_min_samples_leaf,
                                      feature_names=cols,
                                      groups=df["group"].to_numpy(dtype=object),
                                      threshold_policy=o.threshold_policy,
                                      threshold_recall=o.threshold_recall,
                                      threshold_fixed=o.threshold_fixed)
            wb = ev.nested_window_metrics(y, det_b.oof_p_nested, det_b.folds)
            wb["scope"] = split_b.scope
            wb["pr_auc_ci_object"] = ev.bootstrap_metric(y, det_b.oof_p_nested, _cl)
            metrics["window_secondary"] = wb
            secondary_meta = {"mode": split_b.mode, "scope": split_b.scope,
                              "n_folds": len(split_b.folds),
                              "buffer_m": float(o.cv_buffer_m),
                              "n_blocks": int(n_blocks)}
            _cb = wb["pr_auc_ci_object"]
            click.echo(f"\nWINDOW  [nested-per-fold, {split_b.mode}]  "
                       f"PR-AUC {wb['pr_auc']:.3f}  ROC-AUC {wb['roc_auc']:.3f}  "
                       f"F1 {wb['f1']:.3f}  ({len(split_b.folds)} folds)")
            click.echo(f"  PR-AUC 95% CI  [by object]  {_cb['lo']:.3f} - {_cb['hi']:.3f}")
            click.echo(f"  {SCOPE_QUALIFIER.get(split_b.scope, '')}")
            click.echo(f"  Quote as a PAIR: {w['pr_auc']:.3f} ({split.scope}) is the "
                       f"claim; {wb['pr_auc']:.3f} ({split_b.scope}) is the same "
                       "detector given an easier question. The gap is the amount of "
                       "help the weaker split leaves on the table, not an improvement.")

    if eval_labels:
        # Trained on one annotator's polygons, scored against another's. Nothing else
        # in the pipeline measures whether the detector found OBJECTS or found one
        # person's drawing habits.
        cross = ev.object_metrics(df, det.oof_p_nested, thr,
                                  label_polys=load_label_polys(eval_labels),
                                  min_windows=o.min_windows,
                                  window_m=window_m_for_metrics)
        cross["scope"] = "cross-annotator"
        cross["eval_labels"] = str(eval_labels)
        metrics["object_cross_annotator"] = cross
        click.echo(f"\nOBJECT  [vs {eval_labels}]  {_fmt_object(cross)}")
        click.echo("  Cross-annotator: trained on one person's labels, evaluated "
                   "against another's.")
    click.echo(f"  (scope: {split.scope} — every number above)")

    sidecar = ml.save(det, out, sidecar_extra={
        "feature_set": feature_set, "feature_set_source": fset_source,
        "kind_source": kind_source,
        "filters": {"min_ground_range_m": float(o.min_ground_range_m),
                    "wall_margin_m": float(o.wall_margin_m)},
        "half_width_m": w_meta,
        "cv": {"mode": split.mode, "scope": split.scope, "n_folds": len(split.folds),
               "buffer_m": float(o.cv_buffer_m), "n_blocks": int(n_blocks),
               "mode_source": cv_mode_source, **chain_meta},
        # Present only for --cv-mode both. metrics["window_secondary"] is scored under
        # THIS split, not the one in "cv" above.
        "cv_secondary": secondary_meta,
        "fold_metrics": fold_metrics,
        "threshold": float(thr), "threshold_scope": "deployment",
        "threshold_policy": o.threshold_policy,
        "threshold_fixed": (float(o.threshold_fixed) if o.threshold_policy == "fixed"
                            else None),
        "threshold_recall_floor": float(thr_recall),
        "min_windows": int(o.min_windows),
        "balanced_weights": bool(o.balanced_weights),
        "consensus_with": (str(consensus_with) if consensus_with else None),
        "consensus_source": consensus_source,
        "consensus": consensus_stats,
        "embeddings": emb_record,
        "rf_min_samples_leaf": int(o.rf_min_samples_leaf),
        "rows_in": int(rows_in), "rows_after_filter": int(len(df)),
        "n_nonfinite_dropped": int(n_nonfinite),
        "n_object_rows": int(y_all.sum()), "prevalence": float(y_all.mean()),
        "windowing": windowing_meta,
        "metrics": metrics,
        "ablation": abl.to_dict(orient="records"),
    })
    click.echo(f"\nmodel -> {out}\nsidecar -> {sidecar}")


@main.command("adjudicate-subset")
@click.option("--run-dir", "run_dirs", required=True, multiple=True,
              type=click.Path(exists=True),
              help="An ALREADY-ADJUDICATED run. Repeat for more than one; --n is "
                   "split across them in proportion to their eligible cell counts.")
@click.option("--out-dir", required=True, type=click.Path(),
              help="A NEW folder for the second adjudicator. One subfolder per run.")
@click.option("--n", "n_total", required=True, type=int,
              help="Total cells to sample across every --run-dir.")
@click.option("--seed", default=0, type=int)
@click.option("--stratum", type=click.Choice(["mid-canal", "near-wall", "all"]),
              default="mid-canal",
              help="near-wall runs ~90%% unassessable, so including it buys agreement "
                   "for free and flatters kappa. Override deliberately.")
@click.option("--per-page", default=24, type=int)
def adjudicate_subset_cmd(run_dirs, out_dir, n_total, seed, stratum, per_page):
    """Sample an adjudicated grid into a blinded worksheet for a SECOND adjudicator.

    Produces the second read that `confusion --kappa-cells` needs. `truth` and `notes`
    are blanked, `cell_id` and geometry are carried through untouched, and the source
    grid is never written to.
    """
    import json as _json
    from pathlib import Path as _P
    import pandas as pd
    from zanjerobot.ml import adjudication as adjm

    out = _P(out_dir).resolve()
    runs = [_P(r).resolve() for r in run_dirs]
    for r in runs:
        if out == r or r in out.parents:
            raise click.ClickException(
                f"--out-dir {out} is INSIDE the source run {r}. The second adjudication "
                "must live in its own folder, or it risks overwriting the original grid.")

    # Read and validate EVERY run before writing anything, so a refusal late in the
    # list cannot leave a half-written worksheet behind.
    pools = []
    for r in runs:
        src = r / "05_objects" / "adjudication_cells.csv"
        if not src.exists():
            raise click.ClickException(
                f"{src} not found — {r.name} has no adjudication grid to sample. "
                "Build and adjudicate one first with `zanjerobot adjudicate-grid`.")
        cells = pd.read_csv(src)
        elig = cells.loc[cells["truth"].map(adjm.normalise_truth).notna()]
        if stratum != "all":
            elig = elig.loc[elig["stratum"] == stratum]
        if elig.empty:
            raise click.ClickException(
                f"{r.name} has no adjudicated {stratum!r} cells — nothing to pair for "
                "kappa. Has the first adjudication been completed?")
        dest = out / r.name / "adjudication_cells.csv"
        if dest.exists():
            raise click.ClickException(
                f"{dest} already exists. Refusing to overwrite — a second adjudication "
                "already in progress there would be blanked. Delete it deliberately, or "
                "pass a different --out-dir.")
        pools.append((r, cells, len(elig)))

    # Proportional split, largest-remainder, capped by what each run actually has.
    total_elig = sum(e for _, _, e in pools)
    want = min(int(n_total), total_elig)
    raw = [want * e / total_elig for _, _, e in pools]
    take = [min(int(x), e) for x, (_, _, e) in zip(raw, pools)]
    for i in sorted(range(len(pools)), key=lambda i: -(raw[i] - int(raw[i]))):
        if sum(take) >= want:
            break
        if take[i] < pools[i][2]:
            take[i] += 1

    out.mkdir(parents=True, exist_ok=True)
    manifest = []
    for (r, cells, elig_n), k in zip(pools, take):
        if k <= 0:
            continue
        sub = adjm.subset_for_second_adjudicator(cells, n=k, seed=seed, stratum=stratum)
        d = out / r.name
        d.mkdir(parents=True, exist_ok=True)
        sub.to_csv(d / "adjudication_cells.csv", index=False)
        sheets = adjm.build_sheets(r, sub, d, per_page=per_page, seed=seed)
        manifest.append({"run_id": r.name, "source": str(r), "n_cells": int(len(sub)),
                         "n_eligible": int(elig_n), "n_sheets": len(sheets)})
        click.echo(f"{r.name}: {len(sub)} of {elig_n} eligible {stratum} cell(s), "
                   f"{len(sheets)} sheet(s) -> {d}")

    (out / "subset_meta.json").write_text(_json.dumps(
        {"seed": int(seed), "stratum": stratum, "per_page": int(per_page),
         "n_requested": int(n_total), "n_written": int(sum(m["n_cells"] for m in manifest)),
         "runs": manifest}, indent=2))
    (out / "README.md").write_text(
        "# Second adjudication (for Cohen's kappa)\n\n"
        "These are the SAME cells a first adjudicator already judged, with the verdicts\n"
        "blanked. Judging them independently is the whole point — do not look up the\n"
        "first read, and do not compare notes until both files are complete.\n\n"
        "One folder per run. In each, open `adjudication_sheet_p01.png` onward and fill\n"
        "the `truth` column of `adjudication_cells.csv` in the SAME ORDER the panels\n"
        "appear. Accepted verdicts:\n\n"
        "| type | meaning |\n|---|---|\n"
        "| `o` | object |\n| `b` | background |\n"
        "| `x` | unassessable — the wall return, a dropout, nothing could be seen |\n\n"
        "`x` is a real answer, not a skip. Forcing a verdict where nothing is visible is\n"
        "what makes ground truth untrustworthy.\n\n"
        "Note `straddle` in `notes` if the verdict turned on an object lying ACROSS the\n"
        "cell boundary.\n\nWhen a run is finished:\n\n"
        "```\nzanjerobot confusion --run-dir <original run> \\\n"
        "    --kappa-cells <this folder>/<run_id>/adjudication_cells.csv\n```\n")
    click.echo(f"\nwrote {sum(m['n_cells'] for m in manifest)} cell(s) to {out}")
    click.echo(f"  provenance -> {out / 'subset_meta.json'}")
    click.echo(f"  instructions -> {out / 'README.md'}")


@main.command("score-grid")
@click.option("--model", "model_path", default="models/object_detector.joblib",
              type=click.Path(exists=True))
@click.option("--run-dir", "run_dirs", multiple=True, required=True,
              type=click.Path(exists=True),
              help="A run with an adjudicated grid (05_objects/adjudication_cells.csv). "
                   "Repeatable.")
@click.option("--out", "out_dir", required=True, type=click.Path(),
              help="Where grid_cells_scored.csv and grid_eval.json go. Nothing is "
                   "written into the run directories.")
def score_grid_cmd(model_path, run_dirs, out_dir):
    """Score a detector against the blinded adjudication grid, OUT-OF-FOLD.

    Each window is scored by a fold that never trained on its ground: the fold that
    held its run out (leave-one-run-out models) or the fold whose held-out stretch
    contains it (chain models). Mid-canal cells, object/background verdicts, cell
    score = max window calibrated LOG-ODDS (p reported alongside) — the 2026-09-03
    grid method. This removes the raw-score-clip ties that measurement had (for LDA
    and LogisticRegression, which now read ``decision_function`` instead) and the
    separate ceiling a saturated calibrated probability can reintroduce even without
    that clip — but NOT the raw-clip ties of an estimator with only ``predict_proba``
    (RandomForest, the deployed model, still ties 1 cell — see ``n_tied_at_max``).
    """
    import json as _json
    from pathlib import Path as _P
    from zanjerobot.ml import grid_eval

    try:
        cells, summary = grid_eval.score_grid(model_path, run_dirs)
    except ValueError as exc:
        raise click.ClickException(str(exc))
    out = _P(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    cells.to_csv(out / "grid_cells_scored.csv", index=False)
    (out / "grid_eval.json").write_text(_json.dumps(summary, indent=2))

    def _f(v):
        return "n/a" if v is None else f"{v:.3f}"
    click.echo(f"model {model_path}  (cv: {summary['cv_mode']}, scope {summary['cv_scope']})")
    click.echo(f"GRID  cells {summary['n_cells']}  objects {summary['n_object']}  "
               f"PR-AUC {_f(summary['pr_auc'])}  ROC-AUC {_f(summary['roc_auc'])}  "
               "(out-of-fold)")
    click.echo(f"  rank-norm PR-AUC {_f(summary['pr_auc_rank_norm'])}  "
               "(cells replaced by within-fold average rank / fold cell count)  "
               f"tied-at-max {summary['n_tied_at_max']}")
    for run, m in summary["per_run"].items():
        click.echo(f"  {run:32s} cells {m['n_cells']:5d}  objects {m['n_object']:4d}  "
                   f"PR-AUC {_f(m['pr_auc'])}  tied-at-max {m['n_tied_at_max']}")
    click.echo(f"  windows scored {summary['windows_scored']}, left unscored "
               f"{summary['windows_unscored']} (artifact filter, missing features, or "
               "inside the CV buffer of a chain cut)")
    for run, why in summary["skipped"].items():
        click.echo(f"  skipped {run}: {why}")
    for run, msg in summary.get("embedding_warnings", {}).items():
        click.echo(f"  ⚠ {run}: {msg}")
    click.echo(f"-> {out / 'grid_eval.json'}")


@main.command("cv-split-figure")
@click.option("--model", "model_path", default="models/object_detector.joblib",
              help="A chain-trained model; only its JSON sidecar is read.")
@click.option("--out", required=True, type=click.Path(), help="Output PNG.")
@click.option("--dpi", default=160, type=int)
def cv_split_figure_cmd(model_path, out, dpi):
    """Methods figure: pooled spatial block folds vs chain folds on the same runs."""
    import json as _json
    from pathlib import Path as _P
    from zanjerobot.analysis.cv_split_figure import cv_split_figure

    sidecar = _P(model_path).with_suffix(".json")
    if not sidecar.exists():
        raise click.ClickException(f"{sidecar} not found — pass a trained model's path")
    short = {g: g.replace("newsite_", "").replace("reach2_", "").replace("_0707", "")
             for g in _json.loads(sidecar.read_text()).get("half_width_m", {})}
    try:
        info = cv_split_figure(_json.loads(sidecar.read_text()), out, dpi=dpi,
                               short_names=short)
    except ValueError as exc:
        raise click.ClickException(str(exc))
    click.echo(f"{info['n_blocks']} folds over {info['total_m']:.0f} m of chain "
               f"({' -> '.join(info['runs'])}) -> {info['path']}")


@main.command("confusion")
@click.option("--run-dir", required=True, type=click.Path(exists=True))
@click.option("--config", type=click.Path(exists=True), default=None)
@click.option("--cells", "cells_path", default=None, type=click.Path(exists=True))
@click.option("--kappa-cells", "kappa_path", default=None, type=click.Path(exists=True),
              help="A second adjudicator's verdicts over a subset, for Cohen's kappa.")
@click.option("--detections-dir", "detections_dir", default=None,
              type=click.Path(exists=True),
              help="Score THIS run tree's detections (e.g. results/<run>) against the "
                   "grid in --run-dir (another tree holding the grid and canal frame, "
                   "e.g. archive/results_v1/<run>). The matrices are written beside "
                   "the detections; "
                   "nothing is written into --run-dir.")
def confusion_cmd(run_dir, config, cells_path, kappa_path, detections_dir):
    """Score a completed adjudication into a per-stratum and pooled confusion matrix."""
    import json as _json
    from pathlib import Path as _P
    import pandas as pd
    from zanjerobot.ml import adjudication as adj
    from zanjerobot.ml import confusion as cf
    grid = _P(run_dir) / "05_objects"
    out = _P(detections_dir or run_dir) / "05_objects"
    cells = pd.read_csv(cells_path or (grid / "adjudication_cells.csv"),
                        keep_default_na=False, na_values=[])
    # Recompute against the CURRENT detections rather than trusting the snapshot
    # build-grid wrote: re-scoring a run with a different model leaves that file stale,
    # and a stale one silently reproduces the previous model's matrix exactly.
    preds = adj.predictions_for_cells(run_dir, cells, detections_dir=detections_dir)
    snap_path = grid / "adjudication_predictions.csv"
    if snap_path.exists():
        snap = pd.read_csv(snap_path)
        a = snap.set_index("cell_id")["n_det"]
        b = preds.set_index("cell_id")["n_det"]
        common = a.index.intersection(b.index)   # the cells file is shuffled
        changed = int((a.loc[common] != b.loc[common]).sum())
        if changed:
            click.echo(f"note: detections have changed since the grid was built — "
                       f"{changed} cell(s) differ. Scoring against the CURRENT "
                       f"detections.csv, not the stored snapshot.")
    meta = _json.loads((grid / "adjudication_meta.json").read_text())
    try:
        r = cf.score_cells(cells, preds, cell_m=meta["cell_m"])
    except ValueError as exc:
        raise click.ClickException(str(exc))
    if kappa_path:
        other = pd.read_csv(kappa_path, keep_default_na=False, na_values=[])
        shared = cells.merge(other[["cell_id", "truth"]], on="cell_id",
                             suffixes=("_a", "_b"))
        a = [adj.normalise_truth(v) for v in shared["truth_a"]]
        b = [adj.normalise_truth(v) for v in shared["truth_b"]]
        keep = [i for i, (x, y) in enumerate(zip(a, b)) if x and y]
        r["kappa"] = {"n": len(keep),
                      "value": cf.cohens_kappa([a[i] for i in keep],
                                               [b[i] for i in keep])}
    (out / "confusion_matrix.json").write_text(_json.dumps(r, indent=2, default=float))
    rows = [dict(scope=k, **{c: v for c, v in b.items() if c != "ci"})
            for k, b in [("pooled", r["pooled"])] + sorted(r["by_stratum"].items())]
    pd.DataFrame(rows).to_csv(out / "confusion_matrix.csv", index=False)
    cf.render_matrix_png(r, out / "confusion_matrix.png", title=_P(run_dir).name)

    for x in rows:
        click.echo(f"{x['scope']:<12} TP {x['tp']:4d}  FP {x['fp']:4d}  TN {x['tn']:4d}  "
                   f"FN {x['fn']:4d}   P {x['precision']:.3f}  R {x['recall']:.3f}  "
                   f"Sp {x['specificity']:.3f}   ({x['n_unassessable']} unassessable "
                   f"excluded of {x['n_cells'] + x['n_unassessable']})")
    ex = r["excluding_straddle"]["pooled"]
    click.echo(f"\nexcluding {r['n_straddle']} straddle cell(s): "
               f"P {ex['precision']:.3f}  R {ex['recall']:.3f}  Sp {ex['specificity']:.3f}")
    if r["n_straddle_on_unassessable"]:
        click.echo(f"  ({r['n_straddle_on_unassessable']} straddle flag(s) sat on an "
                   "unassessable cell and had no effect either way)")
    click.echo(f"\n{r['n_unassessable_adjacent_to_object']} of "
               f"{r['n_unassessable']} unassessable cell(s) "
               f"({r['unassessable_adjacent_rate']:.0%}) touch a confirmed object — "
               "the excluded band abuts the object population, so 'unassessable' must "
               "not be read as 'empty'.")
    if "kappa" in r:
        click.echo(f"inter-annotator kappa {r['kappa']['value']:.3f} over "
                   f"{r['kappa']['n']} double-adjudicated cell(s)")
    click.echo(f"\ncell size {r['cell_m']:g} m — the matrix counts CELLS, not objects. "
               "Adjacent cells are not independent, so the Wilson intervals in "
               "confusion_matrix.json read slightly tight.")


@main.command("label-agreement")
@click.option("--a", "store_a", required=True, type=click.Path(exists=True))
@click.option("--b", "store_b", required=True, type=click.Path(exists=True))
@click.option("--results-dir", default="results", type=click.Path(exists=True))
# It reads <run>/canal_frame_meta.json, the frame the label polygons were drawn on.
# `zanjerobot batch` does not write that file; the four traced runs' copies were carried
# into results/ byte-identical from results_v1/ on 2026-09-23. Never regenerate them.
@click.option("--groups", default=None,
              help="Comma-separated group names; defaults to every group in store A.")
@click.option("--out", default=None, type=click.Path())
def label_agreement_cmd(store_a, store_b, results_dir, groups, out):
    """Inter-annotator nesting table plus the A-only audit list."""
    import json as _json
    from pathlib import Path as _P
    from zanjerobot.ml import agreement as ag
    if groups:
        names = [g.strip() for g in groups.split(",") if g.strip()]
    else:
        fc = _json.loads(_P(store_a).read_text())
        names = sorted({(f.get("properties") or {}).get("group")
                        for f in fc.get("features", [])} - {None})
    try:
        t = ag.nesting_table(store_a, store_b, names, results_dir)
    except FileNotFoundError as exc:
        raise click.ClickException(str(exc))
    click.echo(t.to_string(index=False))
    tot = t[[c for c in t.columns if c != "group"]].sum()
    click.echo(f"TOTAL  a={tot['n_a']} b={tot['n_b']} agreed={tot['agreed']} "
               f"a-only={tot['a_only']} b-only={tot['b_only']}")
    click.echo(f"  {tot['b_only_in_a_background']} of B's objects sit inside an A "
               f"BACKGROUND polygon (known-wrong negatives if A trains); "
               f"{tot['a_only_in_b_background']} the other way.")
    audit = [r for g in names for r in ag.only_in_a(store_a, store_b, g, results_dir)]
    click.echo(f"  {len(audit)} A-only object polygon(s) — the audit list.")
    if out:
        t.to_csv(out, index=False)
        _P(out).with_suffix(".audit.json").write_text(_json.dumps(audit, indent=2))
        click.echo(f"wrote {out} and {_P(out).with_suffix('.audit.json')}")


@main.command("adjudicate-grid")
@click.option("--run-dir", required=True, type=click.Path(exists=True))
@click.option("--config", type=click.Path(exists=True), default=None)
@click.option("--cell-m", default=5.0, type=float,
              help="Along-track cell length. Printed on every derived output — the "
                   "confusion matrix counts CELLS, so this number is part of the result.")
@click.option("--s-range", "s_range", nargs=2, type=float, default=None,
              help="Restrict to a CONTIGUOUS stretch, e.g. --s-range 300 700. "
                   "Contiguous rather than sampled, so FP per 100 m stays meaningful.")
@click.option("--per-page", default=24, type=int)
@click.option("--seed", default=0, type=int)
@click.option("--mid-first", is_flag=True,
              help="Order all mid-canal cells before all near-wall ones (shuffled "
                   "within each). On a long reach this makes stopping early useful: "
                   "the stratum that measures the detector finishes first.")
@click.option("--half-width-m", "half_width_m", type=float, default=None)
def adjudicate_grid_cmd(run_dir, config, cell_m, s_range, per_page, seed, mid_first,
                        half_width_m):
    """Write the blinded adjudication grid and its contact sheets."""
    import json as _json
    from pathlib import Path as _P
    from zanjerobot.ml import adjudication as adj
    cfg = load_config(config)
    o = cfg.objects
    out = _P(run_dir) / "05_objects"
    try:
        cells, preds = adj.build_grid(
            run_dir, cell_m=cell_m,
            s_range=(tuple(s_range) if s_range else None),
            wall_margin_m=o.wall_margin_m,
            min_ground_range_m=o.min_ground_range_m, half_width_m=half_width_m)
    except (FileNotFoundError, ValueError) as exc:
        raise click.ClickException(str(exc))
    order = adj.shuffled(cells, seed=seed, block_by_stratum=mid_first)
    order.to_csv(out / "adjudication_cells.csv", index=False)
    preds.to_csv(out / "adjudication_predictions.csv", index=False)
    (out / "adjudication_meta.json").write_text(_json.dumps(
        {"cell_m": float(cell_m), "seed": int(seed),
         "wall_margin_m": float(o.wall_margin_m),
         "min_ground_range_m": float(o.min_ground_range_m),
         "s_range": (list(s_range) if s_range else None),
         "order": ("mid-first" if mid_first else "shuffled")}, indent=2))
    sheets = adj.build_sheets(run_dir, order, out, per_page=per_page, seed=seed)
    by_stratum = cells.groupby("stratum").size().to_dict()
    click.echo(f"{len(cells)} cell(s) of {cell_m:g} m: {by_stratum}")
    click.echo(f"cells   -> {out / 'adjudication_cells.csv'}")
    click.echo("  truth: O = object, B = background, X = not assessable "
               "(wall return, dropout — leaves the 2x2 rather than counting as a "
               "true negative)")
    click.echo("  MAJORITY rule: mark O only if most of the object sits inside the "
               "cell. notes: S = straddle, only when the verdict would flip if the "
               "cell moved half a metre. Wall cells need no note — [wall] records it.")
    click.echo(f"sheets  -> {len(sheets)} page(s) in {out}")
    click.echo("The cells file deliberately contains NO model output. Do not open "
               "adjudication_predictions.csv until the truth column is complete — "
               "seeing the model's answer first turns this into a measurement of "
               "agreement with the model rather than of truth.")


@main.command("overlay-figure")
@click.option("--run-dir", required=True, type=click.Path(exists=True))
@click.option("--config", type=click.Path(exists=True), default=None)
@click.option("--store", "stores", multiple=True,
              default=("labels/by_annotator/zw.geojson",),
              help="Label store(s) to draw. Repeat for more than one annotator; the "
                   "colour keys off the store's filename stem.")
@click.option("--s-range", "s_range", nargs=2, type=float, default=None,
              help="Restrict to an along-canal window, e.g. --s-range 340 420.")
@click.option("--seg-m", default=150.0, type=float,
              help="Metres of reach per stacked row. A 1100 m x 30 m reach drawn as "
                   "one strip is unreadable at report scale.")
@click.option("--no-detections", is_flag=True,
              help="Draw only the labels, with no RF layer.")
@click.option("--out", default=None, type=click.Path())
def overlay_figure_cmd(run_dir, config, stores, s_range, seg_m, no_detections, out):
    """Draw label polygons and RF output on a run's canal-frame mosaic."""
    from pathlib import Path as _P
    from zanjerobot.analysis import overlay_figure as ovf
    cfg = load_config(config)
    o = cfg.objects
    store_map = {_P(s).stem: s for s in stores}
    tag = "labels" if no_detections else "overlay"
    if out is None:
        suffix = (f"_s{int(s_range[0])}-{int(s_range[1])}" if s_range else "_full")
        out = _P(run_dir) / "05_objects" / f"{tag}{suffix}.png"
    fn = ovf.label_overlay if no_detections else ovf.detection_overlay
    try:
        summary = fn(run_dir, store_map, out,
                     s_range=(tuple(s_range) if s_range else None), seg_m=seg_m,
                     min_ground_range_m=o.min_ground_range_m,
                     wall_margin_m=o.wall_margin_m, return_summary=True)
    except FileNotFoundError as exc:
        raise click.ClickException(str(exc))
    click.echo(f"wrote {out}")
    for a, c in sorted(summary["counts"].items()):
        f = summary["artifact_flags"][a]
        click.echo(f"  {a}: {c['object']} object, {c['background']} background  "
                   f"(objects by zone — clean {f['clean']}, nadir {f['nadir']}, "
                   f"wall {f['wall']})")
    if not no_detections:
        click.echo(f"  {summary['n_detections']} detection(s) @ thr "
                   f"{summary['threshold']:.3f} ({summary['threshold_source']}), "
                   f"scored by {summary['scored_by']}, scope {summary['scope']}")
        click.echo(f"  {summary['scope_qualifier']}")


@main.command("detect-objects")
@click.option("--run-dir", required=True, type=click.Path(exists=True))
@click.option("--model", "model_path", default="models/object_detector.joblib",
              type=click.Path(exists=True))
@click.option("--config", type=click.Path(exists=True), default=None)
@click.option("--threshold", type=float, default=None,
              help="Overrides the sidecar's threshold for this invocation.")
@click.option("--half-width-m", "half_width_m", type=float, default=None,
              help="Overrides the resolved canal half-width W.")
@click.option("--use-base-model", is_flag=True,
              help="Score with the all-data base model even when a fold held this run "
                   "out. IN-SAMPLE for a run that was in the training corpus — use "
                   "only when you know why.")
def detect_objects_cmd(run_dir, model_path, config, threshold, half_width_m,
                       use_base_model):
    """Score a run's window table and write clustered object detections.

    Reads ``<run-dir>/05_objects/windows.csv`` — the scoring table written by
    ``zanjerobot extract-features --all-windows`` — and writes
    ``05_objects/{windows_scored.csv, detections.csv, detections.geojson,
    detections_meta.json}``. ``windows.csv`` itself is READ-ONLY: it is the
    extraction artifact, and a later re-run at a wider ``--half-width-m`` needs the
    rows a narrower run's artifact filter excluded still sitting there unmodified.
    Pure table -> detections: no sidescan geometry, no feature extraction, no training.
    """
    import json as _json
    from pathlib import Path as _P
    from zanjerobot.ml import detect
    from zanjerobot.ml.report_panel import SCOPE_QUALIFIER

    cfg = load_config(config)
    # Same "effective value AND its source" pattern train-detector uses for --kind
    # (decision: the operator must be able to tell an override from an inherited
    # default at a glance, in the terminal, not just in the sidecar).
    # The group is the run directory NAME — the same key extract-features stamps into
    # the corpus — so the honest fold is selected without the operator having to know
    # the fold structure. Opting out is explicit.
    fold_group = None if use_base_model else _P(run_dir).name
    try:
        windows, dets, info = detect.score_run(run_dir, model_path, config=cfg,
                                               threshold=threshold,
                                               half_width_m=half_width_m,
                                               fold_group=fold_group)
    except (FileNotFoundError, ValueError) as exc:
        raise click.ClickException(str(exc))

    threshold_source = info.get("threshold_source") or (
        "override" if threshold is not None
        else ("fold" if info["scored_by"].startswith("fold:") else "sidecar"))

    # Read the plain-JSON sidecar directly rather than zanjerobot.ml.model.load() again:
    # score_run already unpickled the joblib pipeline once, and the pipeline itself
    # is not needed here — only the metadata fields that make detections_meta.json
    # self-contained (decision: tasks 10/11 read run-local files only).
    meta = _json.loads(_P(model_path).with_suffix(".json").read_text())

    out = _P(run_dir) / "05_objects"
    out.mkdir(parents=True, exist_ok=True)
    windows.to_csv(out / "windows_scored.csv", index=False)
    dets.to_csv(out / "detections.csv", index=False)
    (out / "detections.geojson").write_text(
        _json.dumps(detect.detections_geojson(dets), indent=2))

    # Everything under "model" is TRAINING-time information carried over verbatim
    # from the model sidecar — e.g. metrics.window.f1 is the model's out-of-fold
    # cross-validation score at training time, quite possibly from a different
    # survey, NOT a measurement of this run. Nesting it under one key keeps that
    # distinction visible to an operator (and to the report panel) instead of
    # sitting flush against genuinely run-specific fields like n_detections.
    model_meta = {k: meta[k] for k in ("kind", "kind_source", "features", "feature_set",
                                       "cv", "filters", "metrics", "ablation",
                                       "threshold_policy", "threshold_fixed",
                                       "balanced_weights") if k in meta}
    model_meta["model_path"] = str(model_path)
    run_meta = {
        "model": model_meta,
        # threshold is the value THIS run actually used — it can come from the
        # sidecar or from --threshold, and threshold_source records which.
        "threshold": info["threshold"], "threshold_source": threshold_source,
        "min_windows": info["min_windows"],
        "half_width_m": info["half_width_m"], "half_width_source": info["half_width_source"],
        "n_windows": info["n_windows"], "n_scored": info["n_scored"],
        "n_undecidable": info["n_undecidable"], "n_detections": int(len(dets)),
        "scored_by": info["scored_by"],
        # score_run's re-embedding check (zanjerobot.ml.embeddings.reembedded_since_training):
        # None when the run's embeddings are unchanged since training, else a one-line
        # warning naming 'retrain' -- echoed to the terminal above and persisted here so
        # it survives past the one invocation that produced this file.
        "embedding_warning": info.get("embedding_warning"),
    }
    if "fold_thresholds" in info:
        # chain model: each window was judged against its own fold's threshold;
        # `threshold` above is the most-used fold's, kept for display and colour scaling.
        run_meta["fold_thresholds"] = info["fold_thresholds"]
        run_meta["n_withheld_near_cut"] = info["n_withheld_near_cut"]
    (out / "detections_meta.json").write_text(_json.dumps(run_meta, indent=2))

    filt = meta.get("filters", {})
    n_after_filter = info["n_scored"] + info["n_undecidable"]
    scope = (meta.get("cv") or {}).get("scope", "?")
    w_str = (f"{info['half_width_m']:.3f}" if info["half_width_m"] is not None
             else "unresolved")

    click.echo(f"scored by: {info['scored_by']}")
    if info["scored_by"] == "base-model":
        click.echo("  ⚠ base model saw every training row — IN-SAMPLE for any run that "
                   "was in the corpus.")
    if info.get("embedding_warning"):
        click.echo(f"  ⚠ {info['embedding_warning']}")
    click.echo(f"W = {w_str} m (from {info['half_width_source']})")
    click.echo(f"threshold: {info['threshold']:.3f} (from {threshold_source})")
    if "fold_thresholds" in info:
        click.echo("  per fold: " + ", ".join(
            f"F{k + 1} {v:.3f}" for k, v in sorted(info["fold_thresholds"].items()))
            + f"; {info['n_withheld_near_cut']} window(s) withheld inside the CV "
            "buffer of a fold cut (not scored, rather than scored in-sample)")
    click.echo(f"windows: {info['n_windows']} read, {n_after_filter} after artifact filter "
               f"(ground_range >= {filt.get('min_ground_range_m', '?')} m, "
               f"|n| <= W - {filt.get('wall_margin_m', '?')} m); "
               f"{info['n_scored']} scored, {info['n_undecidable']} undecidable "
               f"(degenerate features -> p = NaN)")
    click.echo(f"detections: {len(dets)} cluster(s) at threshold {info['threshold']:.3f}, "
               f"min_windows={info['min_windows']}")
    click.echo(f"model CV scope: {scope} — {SCOPE_QUALIFIER.get(scope, '')}")
    click.echo(f"  -> {out / 'windows_scored.csv'}\n  -> {out / 'detections.csv'}\n"
               f"  -> {out / 'detections.geojson'}\n  -> {out / 'detections_meta.json'}")


@main.command("tree-figure")
@click.option("--model", "model_path", default="models/object_detector.joblib",
              type=click.Path(exists=True))
@click.option("--max-depth", "max_depth", default=3, type=int,
              help="Levels to draw. 3 is ~15 nodes and readable; the real trees are "
                   "~200 nodes, so anything deeper becomes a wall.")
@click.option("--tree-index", "tree_index", default=None, type=int,
              help="Which estimator. Default: the tree whose depth is the forest "
                   "median — representative rather than cherry-picked.")
@click.option("--example-window", "example_window", default=None,
              type=click.Path(exists=True),
              help="A run's 05_objects/windows_scored.csv. The highest-scoring window "
                   "in it is traced through the tree and its path highlighted.")
@click.option("--near-s", "near_s", default=None, type=float,
              help="Restrict the example to windows within 2 m of this along-canal s, "
                   "so the traced window can be the same object another figure shows. "
                   "Without it the globally highest-scoring window is used, which is "
                   "usually somewhere else entirely.")
@click.option("--dpi", default=200, type=int)
@click.option("--out", default="docs/zanjerobot-rf-single-tree.png", type=click.Path())
def tree_figure_cmd(model_path, max_depth, tree_index, example_window, near_s, dpi, out):
    """Draw one tree of the random forest, with thresholds in real units.

    The detector averages 300 trees, so a single tree is NOT the model and is much
    weaker than the forest; the figure says so. Thresholds are inverted out of the
    StandardScaler's z-score space, and truncated branches are marked with how many
    leaves they hide rather than being drawn as leaves.
    """
    import numpy as np
    import pandas as pd
    from zanjerobot.ml import model as ml
    from zanjerobot.analysis.tree_figure import tree_figure

    det, meta = ml.load(model_path)
    feats = list(meta["features"])
    sample, subject = None, None
    if example_window:
        w = pd.read_csv(example_window, low_memory=False)
        w["_p"] = pd.to_numeric(w.get("p_object"), errors="coerce")
        w = w.dropna(subset=["_p"])
        if near_s is not None:
            w = w[(w["s_along"] - near_s).abs() <= 2.0]
            if w.empty:
                raise click.ClickException(
                    f"no scored window within 2 m of s={near_s} in {example_window}.")
        if w.empty:
            raise click.ClickException(
                f"{example_window} has no finite p_object — score the run with "
                "`zanjerobot detect-objects` first.")
        row = w.loc[w["_p"].idxmax()]
        sample = row[feats].to_numpy(float).reshape(1, -1)
        subject = (f"a real window at s={row['s_along']:.0f} m, ground range "
                   f"{row['ground_range']:.1f} m (p_object {row['_p']:.2f})")
    info = tree_figure(det.pipeline, feats, out, max_depth=max_depth, sample=sample,
                       tree_index=tree_index, dpi=dpi, subject=subject)
    click.echo(f"wrote {info['out']}")
    click.echo(f"  tree #{info['tree_index']} of {info['n_trees']}: depth "
               f"{info['tree_depth']}, {info['n_nodes']} nodes; drew the top "
               f"{info['max_depth_drawn']} levels ({info['n_drawn']} nodes)")
    if subject:
        click.echo(f"  traced {subject}; path is {len(info['path'])} node(s) deep")


@main.command("windowing-figure")
@click.option("--run-dir", required=True, type=click.Path(exists=True))
@click.option("--s-center", "s_center", required=True, type=float,
              help="Along-track centre of the patch, in metres.")
@click.option("--side", type=click.Choice(["port", "starboard"]), default="port")
@click.option("--half-span-m", "half_span_m", default=4.0, type=float,
              help="Half the along-track width of the patch. 4 m shows ~8 window "
                   "columns, which is enough to read the stride without clutter.")
@click.option("--gr-range", "gr_range", nargs=2, type=float, default=(1.0, 7.0),
              help="Ground-range extent to draw, e.g. --gr-range 3.5 7.5.")
@click.option("--dpi", default=200, type=int)
@click.option("--out", default=None, type=click.Path())
def windowing_figure_cmd(run_dir, s_center, side, half_span_m, gr_range, dpi, out):
    """Draw the feature windows on a patch of raw sidescan — the methods figure.

    Two panels of the same patch, bare and gridded, showing the 2 m x 2 m windows at
    1 m stride and the resulting overlap. The rectangles are read from the run's
    ``05_objects/windows.csv``, so the figure reports the tiling the pipeline
    actually cut rather than a regenerated one.
    """
    from pathlib import Path as _P
    from zanjerobot.analysis.windowing_figure import windowing_figure

    if out is None:
        out = _P(run_dir) / "05_objects" / f"fig_windowing_s{int(s_center)}_{side}.png"
    try:
        info = windowing_figure(run_dir, out, s_center=s_center, side=side,
                                half_span_m=half_span_m, gr_range=tuple(gr_range),
                                dpi=dpi)
    except (FileNotFoundError, ValueError) as exc:
        raise click.ClickException(str(exc))
    click.echo(f"wrote {info['out']}")
    click.echo(f"  patch: s {info['s_range'][0]:.1f}-{info['s_range'][1]:.1f} m "
               f"({info['n_pings']} pings), ground range "
               f"{info['gr_range'][0]:.1f}-{info['gr_range'][1]:.1f} m, {info['side']}")
    click.echo(f"  {info['n_windows_drawn']} window(s) drawn; the marked point at "
               f"s={info['probe'][0]:.1f} m, ground range {info['probe'][1]:.1f} m "
               f"is covered by {info['coverage_at_probe']} of them")


@main.command("render-map")
@click.option("--run-dir", required=True, multiple=True, type=click.Path(exists=True),
              help="Run directory to re-render. Repeatable.")
@click.option("--config", type=click.Path(exists=True), default=None)
def render_map_cmd(run_dir, config):
    """Rebuild a finished run's ``04_integration/canal_map.html`` from disk.

    Reads only the artifacts the run already left behind — no .sl3 re-parse, no
    sidescan re-run. Use it to pick up a layer that appeared after the map was
    rendered, in particular "Detected objects" once `detect-objects` has written
    ``05_objects/detections.geojson``.

    Writes canal_map.html and nothing else: summary.json, summary.csv and
    cross_sensor_plot.png are left alone, because the reconstruction covers what the
    MAP reads, not the full analysis state (see zanjerobot.stages.map_render).
    """
    from pathlib import Path as _P
    from zanjerobot.stages.map_render import render_map, results_from_run_dir

    cfg = load_config(config)
    for rd in run_dir:
        try:
            _, _, _bands = results_from_run_dir(rd)
        except (FileNotFoundError, KeyError) as exc:
            raise click.ClickException(f"{rd}: {exc}")
        path = render_map(rd, cfg)
        dets = _P(rd) / "05_objects" / "detections.geojson"
        if dets.exists():
            n = len(json.loads(dets.read_text()).get("features", []))
            note = f"{n} detected object(s)"
        else:
            note = ("no 05_objects/detections.geojson — run `zanjerobot detect-objects` "
                    "to get the 'Detected objects' layer")
        click.echo(f"{_P(rd).name}: {note}\n  -> {path}")


if __name__ == "__main__":
    main()
