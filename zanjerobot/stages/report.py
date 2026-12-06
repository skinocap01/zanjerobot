import json
import logging
from pathlib import Path

from jinja2 import Environment, FileSystemLoader

logger = logging.getLogger(__name__)


def run_report(results_dir: str | Path, fmt: str = "html", config=None) -> Path:
    """Stage 5: Assemble HTML (and optionally PDF) report from a results directory."""
    results_dir = Path(results_dir)
    out = results_dir / "05_report"
    out.mkdir(parents=True, exist_ok=True)

    with open(results_dir / "01_ingest" / "metadata.json") as f:
        metadata = json.load(f)
    with open(results_dir / "04_integration" / "summary.json") as f:
        summary = json.load(f)

    has_sidescan = (results_dir / "03_sidescan").exists()

    from zanjerobot.ml.report_panel import (detections_panel_html,
                                        evaluation_panel_html)
    detections_panel = detections_panel_html(results_dir)
    # image_mode='link': report.html sits in 05_report/ and reaches the figure
    # by relative path. The notebook bundle passes 'embed' instead, since it
    # must be a single self-contained file.
    evaluation_panel = evaluation_panel_html(results_dir, image_mode="link")

    template_dir = Path(__file__).parent.parent / "templates"
    env      = Environment(loader=FileSystemLoader(str(template_dir)))
    template = env.get_template("report.html")
    html     = template.render(
        metadata=metadata,
        summary=summary,
        has_sidescan=has_sidescan,
        detections_panel=detections_panel,
        evaluation_panel=evaluation_panel,
    )

    html_path = out / "report.html"
    html_path.write_text(html, encoding="utf-8")
    logger.info("  HTML report → %s", html_path)

    if fmt == "pdf":
        try:
            from weasyprint import HTML as WeasyHTML
            WeasyHTML(string=html, base_url=str(results_dir)).write_pdf(out / "report.pdf")
            logger.info("  PDF report → %s", out / "report.pdf")
        except ImportError:
            logger.warning("weasyprint not installed; skipping PDF generation")

    return html_path
