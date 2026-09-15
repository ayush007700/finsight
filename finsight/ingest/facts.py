"""Flatten SEC XBRL companyfacts into the `financial_facts` table.

This is the half of the system that must never be approximated. Every value
here is a number the company itself tagged in a filing, carried with the
accession it came from -- so a margin the calculation agent reports can be
traced back to a specific 10-K line item.

companyfacts nests as facts -> taxonomy -> tag -> units -> [observations],
so flattening is four levels deep.
"""

from __future__ import annotations

from datetime import date, datetime

from finsight.db.session import connect
from finsight.ingest.edgar import EdgarClient

# Tagging is not uniform across companies: some report "Revenues", others
# "RevenueFromContractWithCustomerExcludingAssessedTax" for the same line.
# Keeping several synonyms per concept and resolving at query time beats
# guessing at ingest time. Ingesting *all* tags would mean ~2M rows of mostly
# unusable detail, so this is a curated set covering the standard statements.
TRACKED_TAGS: dict[str, tuple[str, ...]] = {
    "revenue": (
        "RevenueFromContractWithCustomerExcludingAssessedTax",
        "RevenueFromContractWithCustomerIncludingAssessedTax",
        "Revenues",
        "SalesRevenueNet",
    ),
    "cost_of_revenue": (
        "CostOfRevenue",
        "CostOfGoodsAndServicesSold",
        "CostOfGoodsSold",
    ),
    "gross_profit": ("GrossProfit",),
    "operating_income": ("OperatingIncomeLoss",),
    "net_income": ("NetIncomeLoss", "ProfitLoss"),
    "rnd_expense": ("ResearchAndDevelopmentExpense",),
    "sga_expense": (
        "SellingGeneralAndAdministrativeExpense",
        "GeneralAndAdministrativeExpense",
    ),
    "operating_expenses": ("OperatingExpenses", "CostsAndExpenses"),
    "eps_basic": ("EarningsPerShareBasic",),
    "eps_diluted": ("EarningsPerShareDiluted",),
    "assets": ("Assets",),
    "assets_current": ("AssetsCurrent",),
    "liabilities": ("Liabilities",),
    "liabilities_current": ("LiabilitiesCurrent",),
    "equity": (
        "StockholdersEquity",
        "StockholdersEquityIncludingPortionAttributableToNoncontrollingInterest",
    ),
    "cash": (
        "CashAndCashEquivalentsAtCarryingValue",
        "CashCashEquivalentsRestrictedCashAndRestrictedCashEquivalents",
    ),
    "inventory": ("InventoryNet",),
    "long_term_debt": ("LongTermDebtNoncurrent", "LongTermDebt"),
    "operating_cash_flow": ("NetCashProvidedByUsedInOperatingActivities",),
    "capex": ("PaymentsToAcquirePropertyPlantAndEquipment",),
    "shares_diluted": ("WeightedAverageNumberOfDilutedSharesOutstanding",),
}

# Reverse index: tag -> concept, so a row knows which concept it satisfies.
TAG_TO_CONCEPT: dict[str, str] = {
    tag: concept for concept, tags in TRACKED_TAGS.items() for tag in tags
}

ACCEPTED_UNITS = {"USD", "USD/shares", "shares"}
EARLIEST_PERIOD_END = date(2018, 1, 1)


def _parse_date(value: str | None) -> date | None:
    if not value:
        return None
    try:
        return datetime.strptime(value, "%Y-%m-%d").date()
    except ValueError:
        return None


def flatten_company_facts(cik: int, payload: dict) -> list[tuple]:
    """Return DB-ready rows for the tracked tags in a companyfacts payload."""
    rows: list[tuple] = []
    seen: set[tuple] = set()

    for taxonomy, tags in payload.get("facts", {}).items():
        for tag, tag_body in tags.items():
            if tag not in TAG_TO_CONCEPT:
                continue
            label = tag_body.get("label")
            for unit, observations in tag_body.get("units", {}).items():
                if unit not in ACCEPTED_UNITS:
                    continue
                for obs in observations:
                    period_end = _parse_date(obs.get("end"))
                    if period_end is None or period_end < EARLIEST_PERIOD_END:
                        continue
                    if obs.get("val") is None:
                        continue

                    period_start = _parse_date(obs.get("start"))
                    accession = obs.get("accn")

                    # The same fact is repeated across filings that include
                    # comparative periods; the UNIQUE constraint covers this,
                    # but de-duping here keeps the batch insert small.
                    key = (taxonomy, tag, unit, period_start, period_end, accession)
                    if key in seen:
                        continue
                    seen.add(key)

                    rows.append(
                        (
                            cik, taxonomy, tag, label, unit, obs["val"],
                            period_start, period_end,
                            obs.get("fy"), obs.get("fp"),
                            obs.get("form"), _parse_date(obs.get("filed")),
                            accession, obs.get("frame"),
                        )
                    )
    return rows


def upsert_facts(rows: list[tuple]) -> int:
    if not rows:
        return 0
    with connect() as conn:
        with conn.cursor() as cur:
            cur.executemany(
                """
                INSERT INTO financial_facts (
                    cik, taxonomy, tag, label, unit, value,
                    period_start, period_end, fiscal_year, fiscal_period,
                    form, filed_date, accession_no, frame
                )
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                ON CONFLICT (cik, taxonomy, tag, unit, period_start, period_end, accession_no)
                DO NOTHING
                """,
                rows,
            )
    return len(rows)


def load_facts_for_company(client: EdgarClient, cik: int) -> int:
    payload = client.company_facts(cik)
    rows = flatten_company_facts(cik, payload)
    upsert_facts(rows)
    return len(rows)
