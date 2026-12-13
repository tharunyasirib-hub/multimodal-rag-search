"""Generate the fictional sample PDF used by the demo and tests (text + a pricing table).

python scripts/make_sample_pdf.py sample_docs/pricing_guide.pdf
"""

import sys
from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

PRICING_ROWS = [
    ["Plan", "Monthly price", "Seats included", "Support SLA"],
    ["Starter", "$29", "3", "48 hours"],
    ["Growth", "$99", "10", "24 hours"],
    ["Enterprise", "Custom", "Unlimited", "4 hours"],
]


def make_pdf(path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    styles = getSampleStyleSheet()
    table = Table(PRICING_ROWS)
    table.setStyle(
        TableStyle(
            [
                ("GRID", (0, 0), (-1, -1), 0.5, colors.black),
                ("BACKGROUND", (0, 0), (-1, 0), colors.lightgrey),
            ]
        )
    )
    story = [
        Paragraph("Acme Analytics Pricing Guide (fictional sample)", styles["Title"]),
        Paragraph(
            "Acme Analytics offers three plans. Every plan includes unlimited dashboards and "
            "single sign-on. The Growth plan adds anomaly detection alerts and API access.",
            styles["BodyText"],
        ),
        Spacer(1, 12),
        table,
        Spacer(1, 12),
        Paragraph(
            "Extra seats cost $12 per seat per month on Starter and Growth. Annual billing "
            "saves 15 percent compared with paying monthly.",
            styles["BodyText"],
        ),
    ]
    SimpleDocTemplate(str(path), pagesize=letter).build(story)
    return path


if __name__ == "__main__":
    print(make_pdf(sys.argv[1] if len(sys.argv) > 1 else "sample_docs/pricing_guide.pdf"))
