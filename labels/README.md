# Label stores

| Path | What it is |
| --- | --- |
| `by_annotator/<name>.geojson` | One store per annotator: object and background polygons drawn on the trimmed side-scan map. |
| `../centerlines/<run>.json` | The shared canal centerline and half-width W for a run. |

Each polygon carries `class` (`object` or `background`), `group` (the run it was drawn on, used as the
cross-validation group), `annotator`, `source_file`, and `ingested_at`.

## Adding labels

In the notebook, set `TRAINING_DATA = True` and `ANNOTATOR` in the CONTROL cell and use the optional
labeling section. From the command line:

```bash
zanjerobot label-ingest export.geojson --class object --run-dir results/<run id> --annotator <you>
```

The store accumulates and never overwrites. When a reach is re-surveyed under a new run id, delete the
old run's polygons from every store, or the same objects end up on both sides of a cross-validation split.

## Why one file per annotator

- Separate files never conflict when several people label on different machines.
- Who drew what survives. Pooling two people's polygons duplicates the same ground rather than adding
  evidence, so the model would see an inflated sample size.

`train-detector` requires `--features` and `--labels` to name the same annotator, and has no default,
because the choice of store changes the result.

## Why the centerline is shared

The trim decides which part of the side-scan can be labeled at all. Two people tracing slightly different
centerlines, or using a different W, get different trimmed bands, and the difference looks like annotator
disagreement when it is only geometry. So each run has one centerline in `centerlines/<run>.json`; when it
exists, the notebook skips the picker and uses it.

## Consensus training

By default, `train-detector` trains on the windows where two stores agree: `objects.consensus_with` in
`zanjerobot_config.yaml` names the second store. Disagreements are dropped, not resolved, in two separately
counted cases:

| Case | Meaning |
| --- | --- |
| `disputed` | the two stores give different classes |
| `uncovered` | the second store has nothing there (not looked at, so not treated as background) |

Opt out with `--no-consensus`. A `consensus_with` path that does not exist is an error, never a silent
fallback to one store.
