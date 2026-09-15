"""Company universe and the `companies` table loader."""

from __future__ import annotations

from dataclasses import dataclass

from finsight.db.session import connect
from finsight.ingest.edgar import EdgarClient

# A deliberately cross-sector universe: comparison questions ("how does X's
# gross margin compare to its peers") only get interesting when the corpus
# spans more than one industry. Large caps also have the cleanest XBRL tagging,
# which keeps early ingestion from turning into a data-cleaning project.
DEFAULT_UNIVERSE: list[str] = [
    # Technology
    "AAPL", "MSFT", "GOOGL", "AMZN", "META", "NVDA", "AMD", "INTC", "CRM", "NFLX",
    # Financials
    "JPM", "BAC", "GS",
    # Healthcare
    "JNJ", "PFE", "UNH",
    # Consumer
    "WMT", "COST", "HD", "KO", "PG",
    # Energy & industrials
    "XOM", "CVX", "BA", "CAT",
]


@dataclass(frozen=True)
class Company:
    cik: int
    ticker: str
    name: str
    sic: str | None = None
    sic_description: str | None = None
    fiscal_year_end: str | None = None


def resolve_tickers(client: EdgarClient, tickers: list[str]) -> list[Company]:
    """Map tickers to CIKs using SEC's own ticker file.

    Hardcoding CIKs would be faster but goes stale silently; this is one
    request and keeps the universe list human-editable.
    """
    wanted = {t.upper() for t in tickers}
    rows = client.company_tickers()

    found: dict[str, Company] = {}
    for row in rows.values():
        ticker = str(row["ticker"]).upper()
        if ticker in wanted and ticker not in found:
            found[ticker] = Company(
                cik=int(row["cik_str"]),
                ticker=ticker,
                name=str(row["title"]),
            )

    missing = wanted - found.keys()
    if missing:
        raise ValueError(f"Tickers not found in SEC ticker file: {sorted(missing)}")

    # Preserve the caller's ordering so logs read predictably.
    return [found[t.upper()] for t in tickers]


def enrich_from_submissions(client: EdgarClient, company: Company) -> Company:
    """Fill in SIC code and fiscal year end from the submissions endpoint."""
    data = client.submissions(company.cik)
    return Company(
        cik=company.cik,
        ticker=company.ticker,
        name=data.get("name") or company.name,
        sic=data.get("sic") or None,
        sic_description=data.get("sicDescription") or None,
        fiscal_year_end=data.get("fiscalYearEnd") or None,
    )


def upsert_companies(companies: list[Company]) -> int:
    with connect() as conn:
        with conn.cursor() as cur:
            cur.executemany(
                """
                INSERT INTO companies (cik, ticker, name, sic, sic_description, fiscal_year_end)
                VALUES (%s, %s, %s, %s, %s, %s)
                ON CONFLICT (cik) DO UPDATE SET
                    ticker = EXCLUDED.ticker,
                    name = EXCLUDED.name,
                    sic = EXCLUDED.sic,
                    sic_description = EXCLUDED.sic_description,
                    fiscal_year_end = EXCLUDED.fiscal_year_end
                """,
                [
                    (c.cik, c.ticker, c.name, c.sic, c.sic_description, c.fiscal_year_end)
                    for c in companies
                ],
            )
    return len(companies)


def load_companies(tickers: list[str] | None = None) -> list[Company]:
    tickers = tickers or DEFAULT_UNIVERSE
    with EdgarClient() as client:
        base = resolve_tickers(client, tickers)
        enriched = [enrich_from_submissions(client, c) for c in base]
    upsert_companies(enriched)
    return enriched
