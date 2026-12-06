"""Honest cross-validation splits for the sidescan object detector. Pure numpy.

There is NO code path in this module that produces a random k-fold. Windows overlap
50% in both axes, so one object lights up ~4 correlated rows; a random split puts the
same object in train and test and returns a number a later honest fold will contradict.
When neither an across-run nor a spatial split is available this raises instead
(decision 4).
"""
import logging
from dataclasses import dataclass

import numpy as np

logger = logging.getLogger(__name__)

GROUP_MODE = "leave-one-group-out"
BLOCK_MODE = "s_along-blocks"
POOLED_BLOCK_MODE = "pooled-s_along-blocks"
CHAIN_MODE = "chained-s_along-blocks"
MODES = ("auto", "group", "block", "chain")


class DegenerateSplitError(RuntimeError):
    """Neither a group split nor a spatial-block split is available for this table."""


@dataclass(frozen=True)
class Split:
    """``folds`` = [(train_idx, test_idx), ...]; ``mode`` = how they were built;
    ``scope`` = what generalization the resulting metric actually claims.

    ``scope`` travels into every metrics dict, printed line, model sidecar and report
    panel. ``"within-survey-spatial"`` means same water, same day, same sonar settings,
    same sediment state — strictly weaker than leave-one-stretch-out.
    """
    folds: list
    mode: str
    scope: str
    #: Mode-specific, JSON-able facts a later scorer needs. chain: ``chain_layout``,
    #: ``n_blocks`` and ``fold_blocks`` (the block each fold holds out) — enough to map
    #: any window of a corpus run to the fold that held its stretch out.
    meta: dict | None = None


def make_splitter(df, *, buffer_m=7.5, n_blocks=4, mode="auto", chain_order=None):
    """Build a fold set, or refuse. There is still NO random-split path.

    ``mode``:

    * ``"auto"`` (default, unchanged) — >= 2 groups gives leave-one-group-out
      ("across-run"); exactly 1 group gives contiguous ``s_along`` blocks
      ("within-survey-spatial").
    * ``"group"`` — force leave-one-group-out; refuse with fewer than 2 groups rather
      than quietly answering a different question.
    * ``"block"`` — pooled spatial k-fold: cut EVERY run into ``n_blocks`` contiguous
      along-track blocks and let fold *k* hold out block *k* of every run. This is the
      honest form of "80/20, rotate which 20" — the 20% is contiguous ground instead
      of scattered rows, so the overlapping windows that make a random split leak
      cannot straddle the boundary. Scope ``"pooled-spatial"``: the same runs appear
      on both sides, so it claims "a new stretch of water we have already surveyed",
      NOT "a new reach". Strictly weaker than ``"group"``; report both.
    * ``"chain"`` — chained spatial k-fold: lay every run end to end in canal order
      (``chain_order``, or inferred from geography when None) and cut that one chain
      into ``n_blocks`` equal lengths. Fold *k* holds out one continuous stretch, which
      may cross a run boundary or sit inside one run. Scope ``"chained-spatial"``: no
      fold holds out a whole run, so like ``"block"`` it claims "a new stretch of water
      we have already surveyed", NOT "a new reach"; its held-out stretches are just
      longer and fewer. ``group`` is not touched — see :func:`chain_positions`.
    """
    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}, got {mode!r}")
    groups = df["group"].astype(str).to_numpy()
    uniq = sorted({g for g in groups.tolist() if g and g.lower() != "nan"})
    if not uniq:
        raise DegenerateSplitError(
            "no labeled group in the table — cannot build an honest split. "
            "Label at least one run (subsystem 2) before training.")
    if mode == "group":
        if len(uniq) < 2:
            raise DegenerateSplitError(
                f"mode='group' needs at least 2 labeled groups, found {len(uniq)} "
                f"({uniq[0]!r}). Across-run generalization is a question one run "
                "cannot answer — label a second reach, or use mode='block'.")
        return _group_folds(df, buffer_m)
    if mode == "block":
        return _pooled_block_folds(df, n_blocks, buffer_m)
    if mode == "chain":
        return _chain_folds(df, n_blocks, buffer_m, chain_order)
    if len(uniq) >= 2:
        return _group_folds(df, buffer_m)
    return _block_folds(df, n_blocks, buffer_m)


def _pooled_block_folds(df, n_blocks, buffer_m):
    """Fold *k* holds out block *k* of every run (see :func:`make_splitter`).

    The seam buffer is GEOGRAPHIC, not on ``s_along``. Each run's ``s`` restarts at 0,
    so an s-buffer is blind to the fact that the last block of one tile can be metres
    from the first block of the next — the three dirty tiles abut at 1 m and 28 m.
    Ground distance is what "too close to train on" always meant.
    """
    s = df["s_along"].to_numpy(float)
    groups = df["group"].astype(str).to_numpy()
    finite = np.isfinite(s)
    if not finite.any():
        raise DegenerateSplitError(
            "s_along is entirely NaN — no centerline was configured, so there is no "
            "spatial axis to block on. Trace the centerlines and re-extract.")

    n_blocks = int(n_blocks)
    block = np.full(len(df), -1, dtype=int)
    for g in sorted({x for x in groups.tolist() if x and x.lower() != "nan"}):
        m = (groups == g) & finite
        if not m.any():
            logger.warning("group %r has no finite s_along — its rows join no fold", g)
            continue
        lo, hi = float(s[m].min()), float(s[m].max())
        edges = np.linspace(lo, hi, n_blocks + 1)
        edges[-1] = np.nextafter(hi, np.inf)
        block[m] = np.clip(np.searchsorted(edges, s[m], side="right") - 1,
                           0, n_blocks - 1)

    has_geo = {"centroid_lat", "centroid_lon"}.issubset(df.columns)
    if has_geo:
        lat = df["centroid_lat"].to_numpy(float)
        lon = df["centroid_lon"].to_numpy(float)
    elif buffer_m > 0:
        logger.warning(
            "no centroid_lat/centroid_lon — falling back to an s_along seam buffer, "
            "which is blind to runs that abut geographically. Re-extract to get "
            "coordinates before trusting a pooled-spatial number.")

    label_id = _label_ids(df)
    folds = []
    for b in range(n_blocks):
        test = np.where(block == b)[0]
        train = np.where((block != b) & (block >= 0))[0]
        if test.size == 0 or train.size == 0:
            continue
        if has_geo:
            train = _apply_geo_buffer(train, lat, lon, test, buffer_m)
        else:
            t_lo, t_hi = float(s[test].min()), float(s[test].max())
            train = _apply_buffer(train, s, t_lo, t_hi, buffer_m)
        train, test = _drop_straddlers(train, test, label_id)
        if train.size and test.size:
            folds.append((train, test))
    if len(folds) < 2:
        raise DegenerateSplitError(
            f"only {len(folds)} usable pooled block(s) after the {buffer_m} m seam "
            "buffer — lower n_blocks, shrink the buffer, or survey more ground.")
    return Split(folds, POOLED_BLOCK_MODE, "pooled-spatial")


def chain_positions(df, chain_order=None):
    """``(S, order)``: each row's distance in metres along the runs laid end to end,
    and the run order used. ``S`` is NaN where ``s_along`` is. See
    :func:`chain_layout` for how the chain is built.
    """
    layout = chain_layout(df, chain_order)
    S = apply_chain_layout(layout, df["group"].astype(str).to_numpy(),
                           df["s_along"].to_numpy(float))
    return S, list(layout["order"])


def apply_chain_layout(layout, runs, s_along):
    """Chain position (m) of each ``(run, s_along)`` under ``layout``; NaN for a run
    the layout does not hold or a missing ``s_along``. Works on ANY window of a run,
    not only the rows the layout was built from."""
    runs = np.asarray(runs).astype(str)
    s = np.asarray(s_along, float)
    S = np.full(len(s), np.nan)
    for g, p in layout["runs"].items():
        m = (runs == g) & np.isfinite(s)
        S[m] = p["offset"] + p["sign"] * (s[m] - p["base"])
    return S


def chain_fold_of(meta, runs, s_along, *, buffer_m=0.0):
    """Index of the fold whose held-out stretch contains each window, or -1.

    ``meta`` is a chain :attr:`Split.meta` (or the copy a model sidecar carries).
    -1 means no fold can score the window out-of-fold: its run is not in the chain, its
    ``s_along`` is missing, its block produced no fold, or it lies within ``buffer_m``
    chain metres of a cut — too close to the neighbouring fold's training ground.

    A window past either end of its run's LABELLED extent (scoring tables cover more
    ground than the labels) is pinned to that end of the run's own stretch. Left to
    extrapolate, it would land in the NEXT run's stretch and take that fold, which may
    have trained on this run's end right beside it.
    """
    layout = meta["chain_layout"]
    n = int(meta["n_blocks"])
    runs = np.asarray(runs).astype(str)
    S = apply_chain_layout(layout, runs, s_along)
    for g, r in layout["runs"].items():
        m = runs == g
        S[m] = np.clip(S[m], r["offset"], r["offset"] + r["length"])
    edges = np.linspace(0.0, float(layout["total_m"]), n + 1)
    out = np.full(len(S), -1, dtype=int)
    ok = np.isfinite(S)
    blk = np.clip(np.searchsorted(edges, S[ok], side="right") - 1, 0, n - 1)
    fold_of_block = {int(b): k for k, b in enumerate(meta["fold_blocks"])}
    fold = np.array([fold_of_block.get(int(b), -1) for b in blk], dtype=int)
    if buffer_m > 0 and n > 1:
        near = np.min(np.abs(S[ok][:, None] - edges[1:-1][None, :]), axis=1) < buffer_m
        fold[near] = -1
    out[ok] = fold
    return out


def chain_layout(df, chain_order=None):
    """The JSON-able recipe that turns ``(run, s_along)`` into a chain position:
    ``{"order", "runs": {run: {"sign", "base", "offset", "length"}}, "total_m"}``.

    Each run contributes its own ``s_along`` extent, shifted to start where the
    previous run ended — the real gap between runs (17.8 km between the two newsite
    reaches) is deliberately not counted, so equal chain lengths are equal amounts of
    SURVEYED canal.

    Orientation comes from geography: the rows' principal axis (in local metres) is
    the chain direction, pointed the way most rows' ``s_along`` already runs, and a
    run whose own ``s_along`` points against it is flipped. That keeps a centreline
    traced in the opposite direction from making the chain jump back on itself. Order
    is ``chain_order`` when given (every run named exactly once), else runs sorted by
    their mean position on that axis. Without coordinates, ``chain_order`` is required
    and each run's ``s_along`` is used as it stands.

    This is a fold assignment only. It never replaces ``group``: train-detector finds
    each run's canal half-width at ``<results>/<group>/canal_trim.json``, and a
    pseudo-run name would silently fall back to the config W.
    """
    s = df["s_along"].to_numpy(float)
    groups = df["group"].astype(str).to_numpy()
    finite = np.isfinite(s)
    labelled = sorted({g for g in groups.tolist() if g and g.lower() != "nan"})
    if chain_order is not None:
        order = [str(g) for g in chain_order]
        if sorted(order) != labelled:
            raise ValueError(
                f"chain_order must name every labelled run exactly once; got {order}, "
                f"the table holds {labelled}")

    live = []
    for g in labelled:
        if (finite & (groups == g)).any():
            live.append(g)
        else:
            logger.warning("group %r has no finite s_along — its rows join no fold", g)
    if not live:
        raise DegenerateSplitError(
            "s_along is entirely NaN — no centerline was configured, so there is no "
            "spatial axis to chain. Trace the centerlines and re-extract.")

    has_geo = {"centroid_lat", "centroid_lon"}.issubset(df.columns)
    proj = None
    if has_geo:
        lat = df["centroid_lat"].to_numpy(float)
        lon = df["centroid_lon"].to_numpy(float)
        ok = finite & np.isfinite(lat) & np.isfinite(lon)
        if ok.sum() >= 2:
            lat0 = float(np.mean(lat[ok]))
            xy = np.column_stack([(lon - float(np.mean(lon[ok])))
                                  * np.cos(np.radians(lat0)), lat - lat0]) * 111_320.0
            axis = np.linalg.svd(xy[ok] - xy[ok].mean(axis=0), full_matrices=False)[2][0]
            proj = np.full(len(df), np.nan)
            proj[ok] = xy[ok] @ axis
    if proj is None and chain_order is None:
        raise DegenerateSplitError(
            "no usable centroid_lat/centroid_lon, so the canal order of the runs cannot "
            "be inferred — pass chain_order explicitly.")

    sign = {g: 1.0 for g in live}
    if proj is not None:
        agree = {}
        for g in live:
            m = (groups == g) & np.isfinite(proj)
            c = np.corrcoef(s[m], proj[m])[0, 1] if m.sum() >= 2 else np.nan
            agree[g] = (1.0 if not np.isfinite(c) or c >= 0 else -1.0, int(m.sum()))
        if sum(d * n for d, n in agree.values()) < 0:
            proj = -proj
            agree = {g: (-d, n) for g, (d, n) in agree.items()}
        sign = {g: d for g, (d, _) in agree.items()}
        if chain_order is None:
            order = sorted(live, key=lambda g: float(np.nanmean(proj[groups == g])))

    runs = {}
    offset = 0.0
    for g in order:
        if g not in live:
            continue
        m = (groups == g) & finite
        base = float(s[m].min() if sign[g] > 0 else s[m].max())
        length = float(np.max(sign[g] * (s[m] - base)))
        runs[g] = {"sign": float(sign[g]), "base": base, "offset": offset,
                   "length": length}
        offset += length
    return {"order": [g for g in order if g in live], "runs": runs,
            "total_m": float(offset)}


def _chain_folds(df, n_blocks, buffer_m, chain_order):
    """Fold *k* holds out the *k*-th equal length of the chained runs (see
    :func:`make_splitter` and :func:`chain_positions`)."""
    n_blocks = int(n_blocks)
    if n_blocks < 2:
        raise DegenerateSplitError(f"mode='chain' needs n_blocks >= 2, got {n_blocks}")
    layout = chain_layout(df, chain_order)
    S = apply_chain_layout(layout, df["group"].astype(str).to_numpy(),
                           df["s_along"].to_numpy(float))
    finite = np.isfinite(S)
    hi = float(S[finite].max())
    edges = np.linspace(0.0, hi, n_blocks + 1)
    edges[-1] = np.nextafter(hi, np.inf)
    block = np.full(len(df), -1, dtype=int)
    block[finite] = np.clip(np.searchsorted(edges, S[finite], side="right") - 1,
                            0, n_blocks - 1)

    has_geo = {"centroid_lat", "centroid_lon"}.issubset(df.columns)
    if has_geo:
        lat = df["centroid_lat"].to_numpy(float)
        lon = df["centroid_lon"].to_numpy(float)
    label_id = _label_ids(df)
    folds, fold_blocks = [], []
    for b in range(n_blocks):
        test = np.where(block == b)[0]
        train = np.where((block != b) & (block >= 0))[0]
        if test.size == 0 or train.size == 0:
            continue
        if has_geo:
            train = _apply_geo_buffer(train, lat, lon, test, buffer_m)
        else:
            # The chain axis is shared across runs, so an interval buffer on it is
            # valid — conservative, since it closes the real gaps between runs.
            train = _apply_buffer(train, S, float(S[test].min()), float(S[test].max()),
                                  buffer_m)
        train, test = _drop_straddlers(train, test, label_id)
        if train.size and test.size:
            folds.append((train, test))
            fold_blocks.append(b)
    if len(folds) < 2:
        raise DegenerateSplitError(
            f"only {len(folds)} usable chained block(s) after the {buffer_m} m seam "
            "buffer — lower n_blocks, shrink the buffer, or survey more ground.")
    return Split(folds, CHAIN_MODE, "chained-spatial",
                 meta={"chain_layout": layout, "n_blocks": n_blocks,
                       "fold_blocks": fold_blocks})


def _label_ids(df):
    if "label_id" in df.columns:
        return df["label_id"].to_numpy(int)
    return np.full(len(df), -1, dtype=int)


def _drop_straddlers(train, test, label_id):
    """A polygon with windows on both sides of a fold boundary has its windows dropped
    from that fold entirely, so no polygon contributes to both train and test."""
    straddlers = (set(label_id[test].tolist()) & set(label_id[train].tolist())) - {-1}
    if not straddlers:
        return train, test
    bad = np.asarray(sorted(straddlers), dtype=int)
    return train[~np.isin(label_id[train], bad)], test[~np.isin(label_id[test], bad)]


def _apply_buffer(train, s, t_lo, t_hi, buffer_m):
    """Drop training rows within ``buffer_m`` along-track of the held-out interval,
    and unconditionally drop training rows with unknown position.

    A row with a NaN s_along cannot be shown to be far enough away from the held-out
    interval to be safe to train on — that is true whether buffer_m is 7.5 or 0, so
    the NaN policy does not change with the buffer size (a zero buffer means zero
    tolerance, not zero verification)."""
    st = s[train]
    finite = np.isfinite(st)
    if buffer_m <= 0:
        return train[finite]
    far = (st < t_lo - buffer_m) | (st > t_hi + buffer_m)
    return train[finite & far]


EARTH_RADIUS_M = 6_371_000.0


def _apply_geo_buffer(train, lat, lon, test, buffer_m):
    """Drop training rows within ``buffer_m`` GREAT-CIRCLE metres of any held-out row.

    ``s_along`` is measured along each run's OWN centerline and every run starts at
    s=0, so across groups the s axes are independent and their numeric overlap says
    nothing about physical adjacency. Buffering on it made a run 20 km away look like
    a neighbour and emptied that fold's training set. Distance on the ground is what
    the seam buffer always meant, so it is what is measured.

    Training rows with unknown position are dropped unconditionally, the same policy
    :func:`_apply_buffer` applies to a NaN ``s_along``: a row that cannot be shown to
    be far enough from the held-out run is never safe to train on, at any buffer size.
    """
    ok = np.isfinite(lat[train]) & np.isfinite(lon[train])
    cand = train[ok]
    if buffer_m <= 0 or cand.size == 0:
        return cand
    te = test[np.isfinite(lat[test]) & np.isfinite(lon[test])]
    if te.size == 0:
        return cand
    from sklearn.neighbors import BallTree
    tree = BallTree(np.radians(np.column_stack([lat[te], lon[te]])), metric="haversine")
    near = tree.query_radius(
        np.radians(np.column_stack([lat[cand], lon[cand]])),
        r=float(buffer_m) / EARTH_RADIUS_M, count_only=True)
    return cand[near == 0]


def _block_folds(df, n_blocks, buffer_m):
    s = df["s_along"].to_numpy(float)
    finite = np.isfinite(s)
    if not finite.any():
        raise DegenerateSplitError(
            "only one group and s_along is entirely NaN — no centerline was configured, "
            "so there is no spatial axis to block on. Trace the canal centerline "
            "(subsystem 1) and re-extract, or label a second run.")
    lo, hi = float(s[finite].min()), float(s[finite].max())
    edges = np.linspace(lo, hi, int(n_blocks) + 1)
    edges[-1] = np.nextafter(hi, np.inf)
    block = np.clip(np.searchsorted(edges, s, side="right") - 1, 0, int(n_blocks) - 1)
    block = np.where(finite, block, -1)
    label_id = _label_ids(df)
    folds = []
    for b in range(int(n_blocks)):
        test = np.where(block == b)[0]
        if test.size == 0:
            continue
        t_lo, t_hi = float(s[test].min()), float(s[test].max())
        train = np.where((block != b) & finite)[0]
        train = _apply_buffer(train, s, t_lo, t_hi, buffer_m)
        train, test = _drop_straddlers(train, test, label_id)
        if train.size and test.size:
            folds.append((train, test))
    if len(folds) < 2:
        raise DegenerateSplitError(
            f"only {len(folds)} usable s_along block(s) after the seam buffer "
            f"({buffer_m} m) — widen the survey, lower cv_blocks, or shrink cv_buffer_m.")
    return Split(folds, BLOCK_MODE, "within-survey-spatial")


def _group_folds(df, buffer_m):
    groups = df["group"].astype(str).to_numpy()
    s = df["s_along"].to_numpy(float)
    finite = np.isfinite(s)
    valid_groups = sorted({x for x in groups.tolist() if x and x.lower() != "nan"})
    # A group with NO finite s_along (no centerline configured when its features
    # were extracted) can be neither seam-buffered against its neighbours nor kept
    # as training data (the buffer's unconditional finite-drop removes every row),
    # so it silently collapses the fold count and the generic "fewer than 2 folds"
    # message below would misdiagnose the cause as overlapping intervals. Refuse
    # by name instead.
    dead = [g for g in valid_groups if not finite[groups == g].any()]
    if dead:
        raise DegenerateSplitError(
            f"group(s) {', '.join(repr(g) for g in dead)} have no finite s_along — "
            "no centerline was configured when their features were extracted, so "
            "they can be neither seam-buffered nor used as training data. Trace "
            "the canal centerline and re-extract those runs (subsystem 1), or "
            "remove them from the corpus.")
    label_id = _label_ids(df)
    # Seam buffer: the dirty stretches were driven back-to-back down the same canal, so
    # one run's rows can sit metres from the next run's. Prefer GROUND distance — each
    # run has its own centerline starting at s=0, so s_along cannot express adjacency
    # across groups. Fall back to the s interval only for tables with no coordinates
    # (older corpora, and the block-fold path, where s IS a shared axis).
    has_geo = {"centroid_lat", "centroid_lon"}.issubset(df.columns)
    if has_geo:
        lat = df["centroid_lat"].to_numpy(float)
        lon = df["centroid_lon"].to_numpy(float)
    else:
        logger.warning(
            "no centroid_lat/centroid_lon in the feature table — falling back to the "
            "s_along seam buffer across groups. That is only valid if every group "
            "shares one centerline; with per-run centerlines it drops training rows "
            "from runs that are nowhere near the held-out one.")
    folds = []
    for g in valid_groups:
        test = np.where(groups == g)[0]
        train = np.where(groups != g)[0]
        if has_geo:
            train = _apply_geo_buffer(train, lat, lon, test, buffer_m)
        elif np.isfinite(s[test]).any():
            t_lo = float(np.nanmin(s[test])); t_hi = float(np.nanmax(s[test]))
            train = _apply_buffer(train, s, t_lo, t_hi, buffer_m)
        train, test = _drop_straddlers(train, test, label_id)
        if train.size and test.size:
            folds.append((train, test))
    if len(folds) < 2:
        raise DegenerateSplitError(
            "fewer than 2 usable leave-one-group-out folds survived the seam buffer — "
            "the runs' s_along intervals overlap, so holding one out leaves no clean "
            "training data. Check that each run projects onto its own stretch.")
    return Split(folds, GROUP_MODE, "across-run")
