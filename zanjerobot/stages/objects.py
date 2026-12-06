"""The OBJECTS step inside `zanjerobot batch`: build the scoring window table
(``05_objects/windows.csv``, what ``extract-features --all-windows`` writes) and embed
it (``05_objects/embeddings_vgg19.*``, what ``embed-windows`` writes), for every survey
that has sidescan AND a traced canal trim.

This does NOT run `detect-objects` and does NOT change the deployed detector's
defaults (model_kind: rf, feature_set: acoustic) — it only makes sure the optional
linear-probe detector's inputs exist, so a later `zanjerobot detect-objects --kind
linear_probe` has something to read. Surveys without a trim spec (every Mesa run —
no traced centerline) skip the step with a log line: Mesa is never used for sidescan
detection (decision: docs/... 2026-08-07 SRP review).

Stage imports (object_features, canal_frame, canal_trim, embeddings, cnn) are deferred
to call time, matching every other `zanjerobot.stages` module — the heavy scientific stack
(and torch, for `cnn`) is not pulled in merely to import this module.
"""
import logging
from pathlib import Path

logger = logging.getLogger(__name__)

#: The `extract-features` CLI's option defaults, defined ONCE here so the CLI and this
#: batch step can never drift apart — `cli.extract_features_cmd`'s `@click.option`
#: defaults read from this same dict.
DEFAULT_WINDOWING = {
    "window_m": 2.0,
    "range_m": 2.0,
    "stride_frac": 0.5,
    "k_shadow": 0.5,
    "glcm_levels": 64,
    "glcm_distance": 5,
}


def build_scoring_windows(run_dir, labels_path, config, *, log=logger.info):
    """Build ``<run_dir>/05_objects/windows.csv`` (+ ``windows_meta.json``) — exactly
    what ``zanjerobot extract-features --run-dir <run_dir> --labels <labels_path> --config
    <cfg> --all-windows --out <run_dir>/05_objects/windows.csv`` would write, using
    the run's OWN traced trim and the CLI's default windowing geometry.

    Frames ONLY from the run's own trim (never the config's global centerline, which
    would frame this reach against another reach's trace — see
    ``canal_trim.find_trim_spec``). Raises a clear error when the run has no trim
    spec; callers (``run_objects_step``) check first and skip instead of calling this.
    """
    import numpy as np
    from zanjerobot.core import object_features
    from zanjerobot.core.canal_frame import CenterlineFrame
    from zanjerobot.core.canal_trim import find_trim_spec

    run_dir = Path(run_dir)
    spec, source = find_trim_spec(run_dir)
    if spec is None:
        raise ValueError(
            f"{run_dir} has no traced canal trim (no 03_sidescan/canal_trim.json and "
            "no shared centerlines/<run>.json) — cannot build scoring windows without "
            "a frame. Callers should check canal_trim.find_trim_spec first and skip.")
    plat = np.asarray(spec["centerline_lat"], float)
    plon = np.asarray(spec["centerline_lon"], float)
    frame = CenterlineFrame(plat, plon, float(np.mean(plat)), float(np.mean(plon)))
    nadir_blank_m = float(config.sidescan.nadir_blank_m)

    out = run_dir / "05_objects" / "windows.csv"
    log(f"{run_dir.name}: building scoring windows ({source} centerline, "
        f"{len(plat)} pts, W={spec['half_width_m']:g}) -> {out}")
    rows = object_features.extract_features(
        run_dir, labels_path, frame=frame, nadir_blank_m=nadir_blank_m,
        all_windows=True, **DEFAULT_WINDOWING)
    n = object_features.write_feature_rows(rows, out, run_dir.name)
    object_features.write_windowing_meta(out, nadir_blank_m=nadir_blank_m,
                                         **DEFAULT_WINDOWING)
    log(f"{run_dir.name}: wrote {n} scoring window(s) -> {out}")
    return out


def ensure_embeddings(run_dir, *, log=logger.info):
    """Make sure ``<run_dir>/05_objects/embeddings_vgg19.*`` exist and are current for
    the run's ``windows.csv`` — what ``zanjerobot embed-windows --run-dir <run_dir>``
    would do. Returns one of:

    - ``"up-to-date"``: ``embeddings.load_run_embeddings`` already succeeds (its own
      sha256 check covers "windows.csv unchanged since the last embed"). No work done.
    - ``"skipped-no-torch"``: torch/torchvision are not importable. Logged as a
      WARNING naming ``pip install 'zanjerobot[cnn]'`` — rf (the deployed default) does
      not need embeddings, so a torch-less batch must still succeed.
    - ``"embedded"``: ``cnn.embed_run`` ran and wrote a fresh file set.

    Any other error (corrupt weights file, wrong weights, etc.) propagates, so
    ``run_batch``'s per-survey isolation marks the survey failed rather than silently
    producing a run with no embeddings.
    """
    from zanjerobot.ml import embeddings

    run_dir = Path(run_dir)
    try:
        embeddings.load_run_embeddings(run_dir)
    except embeddings.EmbeddingError:
        pass
    else:
        log(f"{run_dir.name}: embeddings up to date")
        return "up-to-date"

    from zanjerobot.ml import cnn
    try:
        cnn._torch()
    except ImportError as exc:
        # A real WARNING-level record (not logger.info text that merely SAYS
        # "WARNING") -- anything filtering/alerting on log level must be able to see
        # this. `log` is also called, unconditionally, because callers (and the
        # existing test) read the message back through the injected callable, not
        # through the logger.
        msg = (f"{run_dir.name}: {exc} — skipping the embedding step for this "
               "survey (the deployed detector is rf/acoustic and does not need it)")
        logger.warning(msg)
        log(msg)
        return "skipped-no-torch"

    log(f"{run_dir.name}: embedding windows (VGG19)...")
    cnn.embed_run(run_dir, log=log)
    return "embedded"


def run_objects_step(run_dir, config, *, labels_path, log=logger.info):
    """Build the scoring windows and embed them for one run, if it has a traced trim.

    Returns ``{"status": "skipped-no-trim"}`` for a survey with no trim spec (e.g.
    every Mesa run) — checked FIRST, before ``labels_path`` is even looked at. Mesa
    is never used for sidescan detection, so a missing or misconfigured label store
    must not fail a Mesa survey that was always going to skip this step regardless.

    Only once a trim spec is found is ``labels_path`` checked: a missing file raises
    ``FileNotFoundError`` naming ``objects.windows_labels`` (the config key that
    supplies it), because a trimmed survey genuinely needs it to stamp
    ``windows.csv``'s class/group columns.

    Otherwise returns ``{"status": "ok", "windows": <path>, "embeddings": <status>}``,
    where ``embeddings`` is whatever :func:`ensure_embeddings` returned.
    """
    from zanjerobot.core.canal_trim import find_trim_spec

    run_dir = Path(run_dir)
    spec, source = find_trim_spec(run_dir)
    if spec is None:
        log(f"{run_dir.name}: no traced canal trim — skipping the objects step "
            "(scoring windows + embeddings)")
        return {"status": "skipped-no-trim"}

    labels_path = Path(labels_path)
    if not labels_path.exists():
        raise FileNotFoundError(
            f"objects.windows_labels names a label store that does not exist: "
            f"{labels_path} — the objects step (scoring windows + embeddings) "
            "stamps it onto windows.csv's class/group columns. Fix "
            "objects.windows_labels in the config, or run `zanjerobot batch "
            "--no-objects` to skip the step entirely.")

    windows = build_scoring_windows(run_dir, labels_path, config, log=log)
    emb_status = ensure_embeddings(run_dir, log=log)
    return {"status": "ok", "windows": windows, "embeddings": emb_status}
