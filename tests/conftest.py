"""Synthetic annual reports for tests: two companies, two years, one financial table each.
Numbers are made up; they only need to be distinct so retrieval and arithmetic can be checked."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.platypus import PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

FIXTURES = {
    ("Acme Motors", "FY2024"): {"revenue": "4,120", "net_profit": "312", "debt": "1,850", "note": "Debt rose as we funded the new EV plant in Pune."},
    ("Acme Motors", "FY2025"): {"revenue": "4,780", "net_profit": "401", "debt": "1,420", "note": "We repaid Rs 430 crore of term loans from operating cash flow."},
    ("Zenith Bank", "FY2024"): {"revenue": "9,050", "net_profit": "1,210", "debt": "0", "note": "Gross NPA improved to 2.1 percent on better retail recoveries."},
    ("Zenith Bank", "FY2025"): {"revenue": "10,300", "net_profit": "1,465", "debt": "0", "note": "Gross NPA improved further to 1.7 percent."},
}


def make_report(path: Path, company: str, fy: str, d: dict) -> None:
    styles = getSampleStyleSheet()
    doc = SimpleDocTemplate(str(path), pagesize=A4)
    story = [
        Paragraph(f"{company} Annual Report {fy}", styles["Title"]),
        Paragraph("CHAIRMAN'S MESSAGE", styles["Heading2"]),
        Paragraph(f"Dear shareholders, {fy} was a year of disciplined growth for {company}. {d['note']}", styles["BodyText"]),
        PageBreak(),
        Paragraph("FINANCIAL HIGHLIGHTS", styles["Heading2"]),
        Paragraph("All figures in Rs crore unless stated otherwise.", styles["BodyText"]),
        Spacer(1, 12),
    ]
    t = Table(
        [["Particulars", fy], ["Revenue from operations", d["revenue"]], ["Net profit", d["net_profit"]], ["Total borrowings", d["debt"]]],
    )
    t.setStyle(TableStyle([("GRID", (0, 0), (-1, -1), 0.5, colors.black)]))
    story.append(t)
    doc.build(story)


@pytest.fixture(scope="session")
def data_dir(tmp_path_factory) -> Path:
    root = tmp_path_factory.mktemp("data")
    (root / "raw").mkdir()
    rows = ["file,company,fiscal_year,doc_type"]
    for (company, fy), d in FIXTURES.items():
        fname = f"{company.replace(' ', '_')}_{fy}.pdf"
        make_report(root / "raw" / fname, company, fy, d)
        rows.append(f"{fname},{company},{fy},annual_report")
    (root / "manifest.csv").write_text("\n".join(rows) + "\n")
    return root
