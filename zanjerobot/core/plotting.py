import numpy as np
import matplotlib.pyplot as plt

COLORS = {
    "primary":   "#1f77b4",   # blue
    "secondary": "#ff7f0e",   # orange
    "accent":    "#2ca02c",   # green (third series)
}

SONAR_CMAP = "gray"
DPI = 300

SEVERITY_COLORS = {
    "significant": "#d62728",
    "moderate":    "#ff7f0e",
    "minor":       "#ffbb78",
    "negligible":  "#aec7e8",
}

# Module toggle: whether save_figure also writes a PDF companion next to each PNG.
# load_config() sets this from config.save_pdf. Disable it (config.save_pdf: false or the
# process --no-pdf flag) to halve figure writes — the large sidescan PDFs are what stall a
# cloud-synced output folder (iCloud etc.). PNGs are always written.
SAVE_PDF = True


def save_figure(fig, path: str, dpi: int = DPI) -> None:
    """Save a figure as a PNG (plus a PDF companion unless SAVE_PDF is False), then close it."""
    fig.savefig(path, dpi=dpi, bbox_inches="tight")
    if SAVE_PDF:
        fig.savefig(path.replace(".png", ".pdf"), dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def plot_comparison_grid(panels, out_png, dpi, title):
    """Stacked per-segment depth_bandpass panels with shared y-limits and severity shading."""
    n = len(panels)
    if n == 0:
        return
    # pagination (D3): cap 12 panels/figure
    if n > 12:
        for pg in range(0, n, 12):
            suffix = f"_p{pg // 12 + 1}"
            plot_comparison_grid(panels[pg:pg + 12],
                                 out_png.replace(".png", f"{suffix}.png"), dpi, title)
        return
    # common y-limit over ALL panels (C2, nit 28)
    ymax = max((np.max(np.abs(p["depth_bp"])) for p in panels if len(p["depth_bp"])), default=0.1)
    ylim = (-ymax * 1.1, ymax * 1.1)
    fig, axes = plt.subplots(n, 1, figsize=(12, 1.6 * n + 1), sharex=True, sharey=True, squeeze=False)
    for ax, p in zip(axes[:, 0], panels):
        ax.plot(p["along"], p["depth_bp"], color=COLORS["primary"], lw=0.8, zorder=2)
        for z in p["zones"]:
            c = SEVERITY_COLORS.get(z.get("severity", ""), "gray")
            ax.axvspan(z["start_distance_m"], z["end_distance_m"], alpha=0.3, color=c, zorder=1)
        for tb in p.get("tile_boundaries", []):
            ax.axvline(tb, color="gray", ls="--", lw=0.6, zorder=0)
        ax.set_ylim(ylim)
        cond = p["condition"] if p["condition"] is not None else "-"
        tag = "  [featured: highest anomaly]" if p.get("featured") else ""
        ax.set_title(f"{p['run_id']} · {cond} · {p['anomaly_fraction']:.1f}%{tag}",
                     fontsize=9, loc="left")
        ax.set_ylabel("resid (m)")
    axes[-1, 0].set_xlabel("Along-canal centerline coordinate (m)")
    fig.suptitle(title)
    fig.tight_layout()
    save_figure(fig, out_png, dpi)


def set_distance_xticks(ax, distance: np.ndarray) -> None:
    """Apply human-readable distance ticks to a data-space axis."""
    d_max = distance[-1]
    if d_max > 500:
        spacing = 100
    elif d_max > 200:
        spacing = 50
    else:
        spacing = 20
    ticks = np.arange(0, d_max + spacing, spacing)
    ax.set_xticks(ticks)
    ax.set_xlabel("Distance along canal path (m)")
