"""Vector retrieval over filing chunks.

Every result carries the metadata needed to cite it -- ticker, form, fiscal
period, Item, and the SEC URL -- because an answer this system is allowed to
give must be checkable against the filing it came from.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

from finsight.config import get_settings
from finsight.db.session import connect
from finsight.rag.embeddings import get_embedder


@dataclass
class RetrievedChunk:
    chunk_id: int
    text: str
    ticker: str
    company: str
    form: str
    fiscal_year: int | None
    fiscal_period: str | None
    period_of_report: Any
    item: str | None
    section_title: str | None
    accession_no: str
    url: str | None
    similarity: float

    @property
    def label(self) -> str:
        """Short human-readable citation, e.g. 'AAPL 10-K FY2024, Item 7'."""
        period = ""
        if self.fiscal_year:
            period = f" {self.fiscal_period or ''}{self.fiscal_year}".rstrip()
        item = f", {self.item}" if self.item else ""
        return f"{self.ticker} {self.form}{period}{item}"


SEARCH_SQL = """
SELECT
    k.id                AS chunk_id,
    k.text,
    c.ticker,
    c.name              AS company,
    f.form,
    f.fiscal_year,
    f.fiscal_period,
    f.period_of_report,
    s.item,
    s.title             AS section_title,
    f.accession_no,
    f.primary_doc_url   AS url,
    1 - (k.embedding <=> %(query_vec)s::vector) AS similarity
FROM filing_chunks k
JOIN filings   f ON f.id  = k.filing_id
JOIN companies c ON c.cik = f.cik
LEFT JOIN filing_sections s ON s.id = k.section_id
WHERE k.embedding IS NOT NULL
  AND (%(tickers)s::text[]  IS NULL OR c.ticker = ANY(%(tickers)s))
  AND (%(forms)s::text[]    IS NULL OR f.form   = ANY(%(forms)s))
  AND (%(fiscal_years)s::int[] IS NULL OR f.fiscal_year = ANY(%(fiscal_years)s))
ORDER BY k.embedding <=> %(query_vec)s::vector
LIMIT %(top_k)s
"""


def search(
    query: str,
    top_k: int | None = None,
    tickers: Sequence[str] | None = None,
    forms: Sequence[str] | None = None,
    fiscal_years: Sequence[int] | None = None,
) -> list[RetrievedChunk]:
    settings = get_settings()
    query_vec = get_embedder().embed(query)

    params = {
        "query_vec": query_vec,
        "top_k": top_k or settings.retrieval_top_k,
        "tickers": [t.upper() for t in tickers] if tickers else None,
        "forms": list(forms) if forms else None,
        "fiscal_years": list(fiscal_years) if fiscal_years else None,
    }

    with connect(autocommit=True) as conn:
        rows = conn.execute(SEARCH_SQL, params).fetchall()

    return [RetrievedChunk(**row) for row in rows]


def format_context(chunks: list[RetrievedChunk]) -> str:
    """Render retrieved chunks as numbered sources for the prompt.

    The [S1]/[S2] markers are what the model cites and what the grounding
    check later resolves back to a filing.
    """
    blocks = []
    for i, chunk in enumerate(chunks, start=1):
        blocks.append(
            f"[S{i}] {chunk.label}\n"
            f"Source: {chunk.url or chunk.accession_no}\n"
            f"---\n{chunk.text}"
        )
    return "\n\n".join(blocks)
