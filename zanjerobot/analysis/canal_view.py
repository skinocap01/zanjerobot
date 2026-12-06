"""Interactive plotly view of the canal-centerline (s, n) sidescan mosaic.

Renders the float substrate array directly — crisp at any zoom, unlike a baked
PNG — with pan / box-zoom / scroll-zoom and (s, n, value) hover. The tool for
inspecting a long canal strip in a notebook. Requires the 'notebook' extra
(plotly).

    from zanjerobot.analysis.canal_view import show_canal_interactive
    show_canal_interactive(OUTPUT_DIR).show(config={"scrollZoom": True})
"""

import json
from pathlib import Path

import numpy as np


def _require_plotly():
    try:
        import plotly.graph_objects as go
        return go
    except ImportError as exc:
        raise ImportError(
            "the canal interactive view needs the 'notebook' extra: "
            "pip install 'zanjerobot[notebook]'  (plotly)"
        ) from exc


def canal_interactive_figure(mosaic, s_edges, n_edges,
                             title="Canal-centerline SideScan", height=420,
                             max_cells=2_000_000, smooth_m=0.4):
    """Return a plotly Figure for an (s, n) canal mosaic (pan/zoom/scroll, crisp).

    ``mosaic`` row 0 = n = ``n_edges[0]`` (bottom), matching the saved figure, so
    +n (left) is at the top. Percentile (5/95) contrast, same as the PNG. The
    scatter is coverage-smoothed (Gaussian sigma ``smooth_m`` metres) so it reads
    as a continuous mosaic rather than blocky, while the genuinely-empty far swath
    stays no-data (``smooth_m=0`` disables). If the array exceeds ``max_cells`` it
    is coarsened in the along-canal (column) direction only (noted in the title).
    """
    go = _require_plotly()
    from zanjerobot.core.canal_frame import smooth_mosaic
    m = np.asarray(mosaic, dtype=float)
    n_rows, n_cols = m.shape
    if smooth_m and n_cols > 1:
        pixel = (float(s_edges[1]) - float(s_edges[0])) / n_cols
        m = smooth_mosaic(m, smooth_m, pixel)

    stride = 1
    if n_rows * n_cols > max_cells:
        stride = int(np.ceil(n_rows * n_cols / max_cells))
        m = m[:, ::stride]

    nz = m[m > 0]
    vmin = float(np.percentile(nz, 5)) if nz.size else 0.0
    vmax = float(np.percentile(nz, 95)) if nz.size else 1.0
    s0, s1 = float(s_edges[0]), float(s_edges[1])
    nlo, nhi = float(n_edges[0]), float(n_edges[1])
    x = np.linspace(s0, s1, m.shape[1])
    y = np.linspace(nlo, nhi, m.shape[0])   # ascending: nlo at bottom (origin lower)

    fig = go.Figure(go.Heatmap(
        z=m, x=x, y=y, zmin=vmin, zmax=vmax, colorscale="gray",
        colorbar=dict(title="backscatter"),
        hovertemplate="s=%{x:.1f} m<br>n=%{y:.1f} m<br>%{z:.2f}<extra></extra>",
    ))
    fig.add_hline(y=0.0, line=dict(color="cyan", dash="dash", width=1))
    subtitle = title + (f"  (columns coarsened {stride}× for display)" if stride > 1 else "")
    fig.update_layout(
        title=subtitle, height=height, template="plotly_dark",
        xaxis_title="Along-canal distance (m)",
        yaxis_title="Cross-canal offset (m), + = left",
        margin=dict(l=70, r=20, t=50, b=50),
        dragmode="pan",
    )
    return fig


def show_canal_interactive(out_dir, **kwargs):
    """Load the persisted substrate (``canal_frame.npy`` + ``canal_frame_meta.json``)
    from ``out_dir`` and return the interactive plotly figure.

    Displays inline when it is the cell's last expression; call
    ``.show(config={"scrollZoom": True})`` on it to enable scroll-wheel zoom.
    """
    out_dir = Path(out_dir)
    meta = json.loads((out_dir / "canal_frame_meta.json").read_text())
    mosaic = np.load(out_dir / "canal_frame.npy")
    return canal_interactive_figure(
        mosaic, (meta["s_min"], meta["s_max"]), (meta["n_min"], meta["n_max"]),
        **kwargs)
