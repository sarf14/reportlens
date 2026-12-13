"""A labeled synthetic corpus of annual reports, used by the offline retrieval
ablation (evals/retrieval_eval.py) and the zero-setup demo (scripts/demo.py).

Everything here is deterministic and self-contained: no network, no API key, no
real PDFs. Four companies across four sectors, three fiscal years each. Each
report has one financial-highlights table and three prose sections (chairman's
message, management discussion, risk factors). Numbers are fictional but grow
consistently year on year so derived figures (growth, margin) are well defined.

The point of the corpus is the *query set*: for every query we know exactly which
chunk(s) contain the answer, so retrieval can be scored against ground truth.
Queries are split between exact-token lookups (which favour BM25) and paraphrased
"why" questions whose wording never appears in the source text (which favour dense
embeddings) - the setup that makes a hybrid + reranker ablation meaningful.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from reportlens.ingest.pdf import table_to_markdown
from reportlens.schemas import Chunk

YEARS = ["FY2023", "FY2024", "FY2025"]


@dataclass
class CompanySpec:
    company: str
    sector: str
    # FY2023 base values in Rs crore, and per-year multiplicative growth applied for FY2024, FY2025.
    revenue: float
    ebitda_margin: float  # as a fraction of revenue
    net_margin: float
    borrowings: float
    revenue_growth: float
    borrowings_trend: float  # <1 means deleveraging
    margin_story: str  # qualitative reason, deliberately keyword-light
    risk_story: str
    growth_story: str
    extra_lines: dict[str, float] = field(default_factory=dict)


COMPANIES: list[CompanySpec] = [
    CompanySpec(
        company="Acme Motors", sector="automobiles",
        revenue=4120, ebitda_margin=0.112, net_margin=0.076, borrowings=1850,
        revenue_growth=1.16, borrowings_trend=0.77,
        margin_story=(
            "Profitability strengthened through the year as richer product mix and firmer realisations "
            "more than offset input-cost pressure; the premium sport-utility range and spare-parts "
            "business carried a larger share of volumes, lifting contribution per vehicle."),
        risk_story=(
            "The business remains exposed to commodity-price swings in steel and aluminium, to the pace "
            "of the transition to electric mobility, and to any tightening of vehicle-financing availability "
            "that could soften retail demand."),
        growth_story=(
            "disciplined growth as we ramped the new electric-vehicle plant in Pune and deepened our rural "
            "distribution network"),
    ),
    CompanySpec(
        company="Zenith Bank", sector="banking",
        revenue=9050, ebitda_margin=0.52, net_margin=0.134, borrowings=0,
        revenue_growth=1.14, borrowings_trend=1.0,
        margin_story=(
            "Earnings quality improved as the cost of deposits stabilised and recoveries from previously "
            "written-off accounts flowed back; a better blend of low-cost current and savings balances widened "
            "the net interest spread."),
        risk_story=(
            "Key uncertainties include the direction of policy interest rates, concentration in unsecured retail "
            "lending, and the operational and fraud exposure that comes with rapid growth in digital transactions."),
        growth_story=(
            "steady expansion of the retail franchise, with asset quality holding firm and the branch and "
            "digital channels both contributing to deposit growth"),
        extra_lines={},
    ),
    CompanySpec(
        company="Helios Pharma", sector="pharmaceuticals",
        revenue=6240, ebitda_margin=0.238, net_margin=0.158, borrowings=920,
        revenue_growth=1.11, borrowings_trend=0.88,
        margin_story=(
            "Operating leverage came through as newly launched specialty molecules, which carry higher "
            "gross margins, scaled up in regulated markets, while remediation spending at the flagship site eased."),
        risk_story=(
            "The company is subject to regulatory inspections of its manufacturing sites, pricing controls in "
            "key export markets, and the ever-present possibility of patent litigation around its filings."),
        growth_story=(
            "broad-based growth led by the specialty portfolio in regulated markets and a healthy pipeline "
            "of abbreviated new drug applications"),
    ),
    CompanySpec(
        company="Orbit Telecom", sector="telecommunications",
        revenue=11800, ebitda_margin=0.41, net_margin=0.061, borrowings=6400,
        revenue_growth=1.09, borrowings_trend=0.82,
        margin_story=(
            "Margins widened as the average revenue earned per subscriber rose on tariff repair and a shift "
            "of users onto higher data plans, even as the cost of running the network held broadly flat."),
        risk_story=(
            "The principal risks are the capital intensity of spectrum acquisition and network build-out, intense "
            "price competition, and the heavy debt load taken on to fund earlier auctions."),
        growth_story=(
            "subscriber additions on the back of 5G roll-out in major circles and continued migration of the base "
            "to postpaid plans"),
    ),
]


def _fin(spec: CompanySpec, year_idx: int) -> dict[str, float]:
    """Financial line items (Rs crore) for a company in a given year (0=FY2023)."""
    rev = spec.revenue * spec.revenue_growth ** year_idx
    ebitda = rev * spec.ebitda_margin * (1 + 0.012 * year_idx)  # modest margin expansion
    net = rev * spec.net_margin * (1 + 0.015 * year_idx)
    debt = spec.borrowings * spec.borrowings_trend ** year_idx
    out = {
        "Revenue from operations": rev,
        "EBITDA": ebitda,
        "Net profit": net,
        "Total borrowings": debt,
    }
    out.update({k: v * spec.revenue_growth ** year_idx for k, v in spec.extra_lines.items()})
    return out


def _fmt(x: float) -> str:
    return f"{round(x):,}"


def _table_markdown(spec: CompanySpec, year_idx: int) -> str:
    fin = _fin(spec, year_idx)
    rows = [["Particulars", YEARS[year_idx]]] + [[k, _fmt(v)] for k, v in fin.items()]
    return table_to_markdown(rows)


def _chunk(cid: str, spec: CompanySpec, fy: str, page: int, kind: str, section: str, text: str) -> Chunk:
    return Chunk(chunk_id=cid, company=spec.company, fiscal_year=fy, doc_type="annual_report",
                 source_file=f"{spec.company.replace(' ', '_')}_{fy}.pdf", page=page, kind=kind,
                 section=section, text=text)


def build_chunks() -> list[Chunk]:
    """The full corpus as retrievable chunks, with stable, readable chunk_ids."""
    chunks: list[Chunk] = []
    for spec in COMPANIES:
        slug = spec.company.split()[0].lower()
        for yi, fy in enumerate(YEARS):
            fyl = fy.lower()
            chunks.append(_chunk(f"{slug}-{fyl}-chair", spec, fy, 1, "text", "CHAIRMAN'S MESSAGE",
                f"Dear shareholders, {fy} was a year of {spec.growth_story} for {spec.company}."))
            chunks.append(_chunk(f"{slug}-{fyl}-table", spec, fy, 2, "table", "FINANCIAL HIGHLIGHTS",
                "All figures in Rs crore unless stated otherwise.\n" + _table_markdown(spec, yi)))
            chunks.append(_chunk(f"{slug}-{fyl}-mda", spec, fy, 3, "text", "MANAGEMENT DISCUSSION AND ANALYSIS",
                spec.margin_story))
            chunks.append(_chunk(f"{slug}-{fyl}-risk", spec, fy, 4, "text", "RISK FACTORS",
                spec.risk_story))
    return chunks


@dataclass
class EvalQuery:
    qid: str
    query: str
    company: str
    fiscal_year: str
    relevant: list[str]  # chunk_ids that contain the answer
    kind: str  # "exact" (favours BM25) | "semantic" (favours dense)


def build_queries() -> list[EvalQuery]:
    """Ground-truth retrieval queries. 'exact' queries use source tokens; 'semantic'
    queries are paraphrases whose words do not appear in the target chunk."""
    qs: list[EvalQuery] = []
    for spec in COMPANIES:
        slug = spec.company.split()[0].lower()
        for fy in YEARS:
            fyl = fy.lower()
            # Exact-token lookups -> the financial table chunk.
            qs.append(EvalQuery(f"{slug}-{fyl}-borrow", f"{spec.company} total borrowings {fy}",
                                spec.company, fy, [f"{slug}-{fyl}-table"], "exact"))
            qs.append(EvalQuery(f"{slug}-{fyl}-ebitda", f"EBITDA of {spec.company} in {fy}",
                                spec.company, fy, [f"{slug}-{fyl}-table"], "exact"))
            # Paraphrased, keyword-light questions -> the right prose chunk.
            qs.append(EvalQuery(f"{slug}-{fyl}-why", f"why did {spec.company} become more profitable in {fy}",
                                spec.company, fy, [f"{slug}-{fyl}-mda"], "semantic"))
            qs.append(EvalQuery(f"{slug}-{fyl}-danger", f"what could go wrong for {spec.company}",
                                spec.company, fy, [f"{slug}-{fyl}-risk"], "semantic"))
    return qs


def financials(company: str, fiscal_year: str) -> dict[str, float]:
    """Exact line items for a report, for building a golden end-to-end eval set."""
    spec = next(s for s in COMPANIES if s.company == company)
    return _fin(spec, YEARS.index(fiscal_year))
