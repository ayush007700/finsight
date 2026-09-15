"""Populate the `filings` table from SEC's submissions endpoint.

The submissions JSON stores recent filings column-wise (parallel arrays keyed
by field name) rather than as a list of objects, so the first job here is to
transpose it into rows.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime
from typing import Iterable

from finsight.db.session import connect
from finsight.ingest.edgar import EdgarClient

DEFAULT_FORMS = ("10-K", "10-Q")


@dataclass(frozen=True)
class Filing:
    cik: int
    accession_no: str
    form: str
    filing_date: date
    period_of_report: date | None
    primary_doc: str | None

    @property
    def primary_doc_url(self) -> str | None:
        if not self.primary_doc:
            return None
        return EdgarClient.document_url(self.cik, self.accession_no, self.primary_doc)


def _parse_date(value: str | None) -> date | None:
    if not value:
        return None
    try:
        return datetime.strptime(value, "%Y-%m-%d").date()
    except ValueError:
        return None


def _transpose_recent(recent: dict) -> Iterable[dict]:
    """SEC returns {"form": [...], "accessionNumber": [...], ...}; yield row dicts."""
    keys = list(recent.keys())
    if not keys:
        return
    length = len(recent[keys[0]])
    for i in range(length):
        yield {k: recent[k][i] for k in keys}


def _fiscal_period(form: str, period_end: date | None, fiscal_year_end: str | None) -> tuple[int | None, str | None]:
    """Derive (fiscal_year, fiscal_period) from the report period.

    This is a heuristic on the calendar month, which is right for the large-cap
    universe but is *not* authoritative -- `financial_facts` carries SEC's own
    `fy`/`fp` values, and those are what the calculation agent trusts. This
    field exists only to make filings human-browsable.
    """
    if period_end is None:
        return None, None
    if form.startswith("10-K"):
        return period_end.year, "FY"
    if form.startswith("10-Q"):
        # Fiscal-year-end "MMDD" tells us where the company's year starts.
        fye_month = int(fiscal_year_end[:2]) if fiscal_year_end and len(fiscal_year_end) == 4 else 12
        months_elapsed = (period_end.month - fye_month - 1) % 12 + 1
        quarter = (months_elapsed - 1) // 3 + 1
        fiscal_year = period_end.year if period_end.month <= fye_month else period_end.year + 1
        return fiscal_year, f"Q{min(quarter, 4)}"
    return period_end.year, None


def fetch_filings(
    client: EdgarClient,
    cik: int,
    forms: tuple[str, ...] = DEFAULT_FORMS,
    limit_per_form: int = 8,
) -> list[Filing]:
    data = client.submissions(cik)
    recent = data.get("filings", {}).get("recent", {})

    counts = {form: 0 for form in forms}
    filings: list[Filing] = []
    for row in _transpose_recent(recent):
        form = str(row.get("form", ""))
        if form not in counts or counts[form] >= limit_per_form:
            continue
        filing_date = _parse_date(row.get("filingDate"))
        if filing_date is None:
            continue
        counts[form] += 1
        filings.append(
            Filing(
                cik=cik,
                accession_no=str(row["accessionNumber"]),
                form=form,
                filing_date=filing_date,
                period_of_report=_parse_date(row.get("reportDate")),
                primary_doc=str(row.get("primaryDocument") or "") or None,
            )
        )
        if all(counts[f] >= limit_per_form for f in forms):
            break
    return filings


def upsert_filings(filings: list[Filing], fiscal_year_end: str | None = None) -> int:
    if not filings:
        return 0
    payload = []
    for f in filings:
        fy, fp = _fiscal_period(f.form, f.period_of_report, fiscal_year_end)
        payload.append(
            (
                f.cik, f.accession_no, f.form, f.filing_date, f.period_of_report,
                fy, fp, f.primary_doc, f.primary_doc_url,
            )
        )
    with connect() as conn:
        with conn.cursor() as cur:
            cur.executemany(
                """
                INSERT INTO filings (
                    cik, accession_no, form, filing_date, period_of_report,
                    fiscal_year, fiscal_period, primary_doc, primary_doc_url
                )
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)
                ON CONFLICT (accession_no) DO UPDATE SET
                    period_of_report = EXCLUDED.period_of_report,
                    fiscal_year = EXCLUDED.fiscal_year,
                    fiscal_period = EXCLUDED.fiscal_period,
                    primary_doc = EXCLUDED.primary_doc,
                    primary_doc_url = EXCLUDED.primary_doc_url
                """,
                payload,
            )
    return len(payload)
