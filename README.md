# Zanjerobot: autonomous canal-bed inspection from recreational-grade sonar

A *zanjero* is the ditch rider who patrols Arizona's irrigation canals and manages their water.
Zanjerobot does part of that job robotically: it processes sonar surveys of canals collected by a
low-cost uncrewed surface vessel carrying a Lowrance sonar (down-scan + side-scan) and, optionally, an
ArduPilot autopilot with a Here4 RTK GPS.

The Python package and the command are both `zanjerobot` (`import zanjerobot`, `zanjerobot process ...`).

It produces two independent results from one pass over a survey:

| Result | Sensor | What you get |
| --- | --- | --- |
| **Sediment** | down-scan (depth under the boat) | the bed profile, sediment zones, and the **percent of the canal sedimented** |
| **Objects** | side-scan (image of the bed to both sides) | detected objects on the bed, from the shipped detector (VGG19 image features + weighted logistic regression) |

## Install

Python 3.11 or newer (tested on 3.13 and 3.14). Two dependencies are pinned on purpose:
`sonarlight==0.1.7` (0.1.8 decodes side-scan 12 samples narrower, which changes detections) and
`scikit-learn~=1.8.0` (the version the shipped detector was saved with).

```bash
python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -e ".[notebook,cnn]"     # notebook = interactive maps; cnn = PyTorch for the object detector
pip install -e ".[dev]" && pytest -q # optional: ~1,050 tests, about 4 minutes
```

The object detector needs the ImageNet VGG19 weights from torchvision (548 MB). The notebook
downloads them on first use; from the command line:

```bash
python -c "import torchvision; torchvision.models.vgg19(weights='IMAGENET1K_V1')"
```

## Your data

Raw files are not in this repository; bring your own:

- **`.sl3`**: the Lowrance sonar recording (required),
- **`.BIN`**: the ArduPilot log from the same trip (optional; positions then come from the Here4 GPS,
  which is far more accurate than the sonar's own GPS).

Put them anywhere; `data/` is the suggested place (it is git-ignored). See [`data/README.md`](data/README.md).

**Keep the repository in a local folder**, not one synced by iCloud, OneDrive, or Dropbox: large
figure writes can stall there.

**Keep results in the repo's `results/` folder** (the default). The CLI finds each section's traced
centerline in the `centerlines/` folder *next to* `results/`; with `-o` pointing somewhere else, the
side-scan is not trimmed and no objects are detected, with only a log line saying so. To write
elsewhere, copy `centerlines/` next to that output folder.

## Quick start: the notebook

Open [`notebooks/reprocess.ipynb`](notebooks/reprocess.ipynb), list your files in the **CONTROL** cell,
and Run All. Each cell has a short description of what it does. For each section it writes
`results/<section id>/` with the sediment result, the trimmed side-scan, the object detections, and a
self-contained `report_bundle.html`.

The one manual step is tracing the canal centerline on the side-scan map (section 4b) the first time a
stretch of canal is processed. The trace is saved to `centerlines/<section id>.json` and reused after
that.

## Command line

Every notebook step is also a CLI command (`zanjerobot --help`, `zanjerobot COMMAND --help`).

**One survey, sediment and side-scan:**

```bash
zanjerobot process data/my_survey.sl3 --bin data/my_log.BIN -o results/my_section --no-pdf
```

Several `.sl3` files may be given together only when they are one continuous stretch that a recorder
rollover split across files; they are concatenated in time order. Ingest refuses files that overlap in
time, disagree on sonar range, or sit more than 1 km / 2 h apart. Repeat `--bin` for a log split into
parts.

**Many surveys at once** from a manifest ([`surveys.yaml`](surveys.yaml) is the lab's own corpus and
serves as the example):

```bash
zanjerobot batch --surveys surveys.yaml -o results
zanjerobot batch --surveys surveys.yaml -o results --only my_section
```

`batch` also builds the detector inputs (window table and VGG19 features) for every survey that has a
centerline in `centerlines/`. Recordings of one survey that are separate sections (e.g. split by
portages) can share one side-scan brightness normalizer with the same `normalize_group:` value.

**Object detection** on a processed section (after its centerline is traced):

```bash
zanjerobot extract-features --run-dir results/my_section --labels labels/by_annotator/zw.geojson \
    --config zanjerobot_config.yaml --all-windows --out results/my_section/05_objects/windows.csv
zanjerobot embed-windows --run-dir results/my_section
zanjerobot detect-objects --run-dir results/my_section --config zanjerobot_config.yaml
```

(`batch` does the first two automatically.) Output: `results/my_section/05_objects/detections.csv`
and `detections.geojson`.

### All commands

| Command | Purpose |
| --- | --- |
| `process` | One survey: ingest, down-scan sediment, side-scan, map. `--bin` for Here4 positions; `--no-sidescan` for sediment only. |
| `batch` | Every survey in a manifest, each into `results/<id>/`; one failure does not stop the rest. |
| `report` | HTML (or PDF) report for a processed run. |
| `render-map` | Rebuild a run's interactive map. |
| `extract-features` | Per-window feature table from a run: labeled windows (training) or `--all-windows` (scoring). |
| `embed-windows` | VGG19 features for every window in a run's `windows.csv`. |
| `detect-objects` | Score a run with the detector and write clustered detections. |
| `label-ingest` | Add object/background shapes drawn on the side-scan map to a per-annotator label store. |
| `concat-features` | Stack per-run feature tables into one training table, refusing mismatched geometry or schemas. |
| `train-detector` | Train a detector from a feature table and a label store (chained spatial cross-validation by default). |
| `adjudicate-grid`, `adjudicate-subset`, `score-grid`, `confusion`, `label-agreement` | Blinded ground-truth grid, second-annotator subset, and scoring against them. |
| `compare` | Difference two down-scan surveys of the same stretch. |
| `gps-timeseries` | Overlay the Here4 and Lowrance GPS tracks against time (clock-agreement check). |
| `rename-runs` | Rename a run id everywhere it is used. |
| `tune`, `validate-detector` | Earlier down-scan tuning framework over [`runs.yaml`](runs.yaml); superseded, kept working. |
| `overlay-figure`, `tree-figure`, `windowing-figure`, `cv-split-figure` | Figures used in the papers. |

## Repository layout

| Path | Contents |
| --- | --- |
| `zanjerobot/` | the package: `stages/` (ingest, downscan, sidescan, integration, objects, batch), `core/` (geometry, signal, trimming, features), `ml/` (detector, cross-validation, evaluation), `analysis/` (figures, GPS comparison, centerline picker) |
| `zanjerobot_config.yaml` | all pipeline settings, with the reason for each value |
| `models/object_detector.joblib` + `.json` | the shipped object detector and its sidecar (features, cross-validation folds, threshold) |
| `centerlines/` | traced canal centerlines and half-widths for the lab's surveyed sections |
| `labels/by_annotator/` | object/background label stores, one per annotator |
| `surveys.yaml`, `runs.yaml` | the lab's survey manifest (for `batch`) and the older tuning registry; paths point into `data/` |
| `notebooks/reprocess.ipynb` | the interactive pipeline |
| `tests/` | unit and integration tests (`pytest`) |
| `data/` | your raw files (git-ignored) |
| `results/` | pipeline output (git-ignored) |

## Provenance

Extracted from the development repository at commit `1e82ea7` (2026-12-04). The lab's original
survey data are on the lab's Teams site.
