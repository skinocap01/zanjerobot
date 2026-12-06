import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from zanjerobot.core import plotting
from zanjerobot.config import PipelineConfig, load_config


def _save(tmp_path):
    fig, ax = plt.subplots()
    ax.plot([0, 1], [0, 1])
    png = tmp_path / "fig.png"
    plotting.save_figure(fig, str(png), dpi=50)
    return png


def test_config_save_pdf_defaults_off():
    """PDF companions are OFF by default as of 2026-09-02. The PDF of a large sidescan
    waterfall embeds a multi-megapixel raster and stalls with Errno 60 on cloud-synced
    folders — it killed 2 of 11 surveys in a real batch, twice. Opt in with
    `save_pdf: true` when you actually need vector companions."""
    assert PipelineConfig().save_pdf is False


def test_save_figure_writes_pdf_when_enabled(tmp_path):
    plotting.SAVE_PDF = True
    try:
        png = _save(tmp_path)
        assert png.exists()
        assert png.with_suffix(".pdf").exists()
    finally:
        plotting.SAVE_PDF = False   # restore the default; this is a module global


def test_save_figure_skips_pdf_when_disabled(tmp_path):
    plotting.SAVE_PDF = False
    try:
        png = _save(tmp_path)
        assert png.exists()
        assert not png.with_suffix(".pdf").exists()
    finally:
        plotting.SAVE_PDF = False  # restore the default


def test_load_config_applies_save_pdf(tmp_path):
    p = tmp_path / "c.yaml"
    p.write_text("save_pdf: false\n")
    try:
        cfg = load_config(p)
        assert cfg.save_pdf is False
        assert plotting.SAVE_PDF is False
    finally:
        plotting.SAVE_PDF = False  # restore the default

    # also accepts it under the output: block
    p.write_text("output:\n  save_pdf: false\n")
    try:
        cfg = load_config(p)
        assert cfg.save_pdf is False
    finally:
        plotting.SAVE_PDF = True
