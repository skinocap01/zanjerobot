import json

import numpy as np
import pytest

pytest.importorskip("plotly")   # skip whole module if the notebook extra isn't installed

from zanjerobot.analysis.canal_view import canal_interactive_figure, show_canal_interactive


def test_canal_interactive_figure_builds():
    import plotly.graph_objects as go
    mosaic = np.random.default_rng(0).random((150, 400)).astype(np.float32)
    fig = canal_interactive_figure(mosaic, (0.0, 80.0), (-15.0, 15.0))
    assert isinstance(fig, go.Figure)
    assert any(isinstance(t, go.Heatmap) for t in fig.data), "one heatmap trace"
    ht = next(t for t in fig.data if isinstance(t, go.Heatmap))
    assert ht.z.shape == (150, 400)                     # full-resolution data
    assert ht.x[0] == 0.0 and ht.x[-1] == 80.0          # s axis spans the extent
    assert ht.y[0] == -15.0 and ht.y[-1] == 15.0        # n ascending -> origin lower
    assert "Along-canal distance" in fig.layout.xaxis.title.text


def test_canal_interactive_figure_coarsens_large():
    mosaic = np.random.default_rng(1).random((150, 5000)).astype(np.float32)
    fig = canal_interactive_figure(mosaic, (0.0, 1000.0), (-15.0, 15.0), max_cells=300_000)
    ht = fig.data[0]
    assert ht.z.shape[1] < 5000, "wide mosaic coarsened in columns"
    assert ht.z.shape[0] == 150, "rows (cross-canal) never coarsened"


def test_show_canal_interactive_loads_substrate(tmp_path):
    mosaic = np.random.default_rng(2).random((150, 300)).astype(np.float32)
    np.save(tmp_path / "canal_frame.npy", mosaic)
    (tmp_path / "canal_frame_meta.json").write_text(json.dumps({
        "s_min": 0.0, "s_max": 60.0, "n_min": -15.0, "n_max": 15.0,
    }))
    fig = show_canal_interactive(tmp_path)
    assert fig.data[0].z.shape == (150, 300)
