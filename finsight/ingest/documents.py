"""Fetch filing documents and split them into Items.

A 10-K is one enormous HTML file. Retrieval over it is far better when chunks
carry the Item they came from -- "Item 1A. Risk Factors" and "Item 7. MD&A"
answer very different questions, and a citation naming the Item is one a human
can go and check.

Two traps, both of which return the wrong text rather than failing:

  * The table of contents repeats every Item heading, so matching the first
    occurrence yields a section a few characters long. The longest span for
    each Item is the real body.

  * A 10-Q has two Item 1s and two Item 2s. Part I Item 1 is the financial
    statements and Part I Item 2 is the MD&A; Part II Item 1 is legal
    proceedings and Part II Item 2 is unregistered equity sales. Matching on
    the bare number picks whichever happens to be longer.
"""

from __future__ import annotations

import re
import warnings
from dataclasses import dataclass

from bs4 import BeautifulSoup, XMLParsedAsHTMLWarning

from finsight.config import get_settings
from finsight.db.session import connect
from finsight.ingest.edgar import EdgarClient

# Items worth indexing, keyed "PART:ITEM". Everything else is exhibits,
# signatures, and boilerplate that adds retrieval noise but no answers.
WANTED_10K = {
    "I:1": "Business",
    "I:1A": "Risk Factors",
    "I:3": "Legal Proceedings",
    "II:5": "Market for Registrant's Common Equity",
    "II:7": "Management's Discussion and Analysis",
    "II:7A": "Quantitative and Qualitative Disclosures About Market Risk",
}

WANTED_10Q = {
    "I:1": "Financial Statements",
    "I:2": "Management's Discussion and Analysis",
    "I:3": "Quantitative and Qualitative Disclosures About Market Risk",
    "II:1": "Legal Proceedings",
    "II:1A": "Risk Factors",
}

ITEM_PATTERN = re.compile(
    r"^[ \t]*Item[ \t]+(\d{1,2})[ \t]*([A-Z])?[ \t]*[.:–—-]?[ \t]*(.{0,120})$",
    re.IGNORECASE | re.MULTILINE,
)

PART_PATTERN = re.compile(r"^[ \t]*PART[ \t]+(I{1,3}|IV)\b", re.IGNORECASE | re.MULTILINE)

# Which Items legitimately live in which Part, per form. This is the filter
# that separates a real section heading from a cross-reference.
#
# Filings refer to their own sections constantly ("see Item 1A, Risk Factors"),
# and after HTML flattening those references sit at the start of a line and
# match ITEM_PATTERN exactly like a heading does. Treated as a boundary, one
# such reference truncates the section it appears in -- Walmart's MD&A came out
# at 2.4k characters instead of 44k because a mid-body reference to Item 1A cut
# it short. The reference is detectable because it lands in the wrong Part:
# a 10-Q has no Item 1A in Part I. Requiring a valid (Part, Item) pair drops
# the references and keeps the headings.
VALID_ITEMS: dict[str, dict[str, set[str]]] = {
    "10-K": {
        "I": {"1", "1A", "1B", "1C", "2", "3", "4"},
        "II": {"5", "6", "7", "7A", "8", "9", "9A", "9B"},
        "III": {"10", "11", "12", "13", "14"},
        "IV": {"15", "16"},
    },
    "10-Q": {
        "I": {"1", "2", "3", "4"},
        "II": {"1", "1A", "2", "3", "4", "5", "6"},
    },
}

MIN_SECTION_CHARS = 500


@dataclass
class Section:
    item: str
    title: str
    seq: int
    text: str

    @property
    def char_count(self) -> int:
        return len(self.text)


def html_to_text(html: str) -> str:
    """Flatten filing HTML to text, preserving block boundaries."""
    with warnings.catch_warnings():
        # Inline XBRL filings are XHTML; bs4 warns about parsing them as HTML,
        # which is exactly what is wanted here.
        warnings.simplefilter("ignore", XMLParsedAsHTMLWarning)
        soup = BeautifulSoup(html, "lxml")

    # Inline XBRL carries a hidden block of tagged facts at the top. It is
    # machine data, already captured in financial_facts, and it wrecks section
    # detection if left in.
    for tag in soup(["script", "style"]):
        tag.decompose()
    for hidden in soup.select('[style*="display:none"], [style*="display: none"]'):
        hidden.decompose()

    text = soup.get_text("\n")

    # Filings are full of non-breaking spaces and ragged blank lines.
    text = text.replace("\xa0", " ")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n[ \t]+", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def _part_at(part_marks: list[tuple[int, str]], position: int) -> str:
    """Which PART heading most recently preceded this offset."""
    current = "I"
    for offset, part in part_marks:
        if offset > position:
            break
        current = part
    return current


def split_into_sections(text: str, form: str) -> list[Section]:
    is_10k = form.startswith("10-K")
    wanted = WANTED_10K if is_10k else WANTED_10Q

    matches = list(ITEM_PATTERN.finditer(text))
    if not matches:
        return []

    part_marks = [(m.start(), m.group(1).upper()) for m in PART_PATTERN.finditer(text)]
    valid = VALID_ITEMS["10-K" if is_10k else "10-Q"]

    # Keep only matches that are plausible headings; cross-references are
    # dropped here so they cannot act as section boundaries below.
    headings: list[tuple[int, int, str]] = []  # (start, end_of_match, key)
    for match in matches:
        number, letter, _trailing = match.groups()
        item_no = f"{number}{(letter or '').upper()}"
        part = _part_at(part_marks, match.start())
        if item_no not in valid.get(part, set()):
            continue
        headings.append((match.start(), match.end(), f"{part}:{item_no}"))

    # Each heading owns the text up to the next heading, whichever Item that is.
    spans: dict[str, tuple[int, int]] = {}
    for i, (_start, match_end, key) in enumerate(headings):
        if key not in wanted:
            continue
        end = headings[i + 1][0] if i + 1 < len(headings) else len(text)
        if key not in spans or (end - match_end) > (spans[key][1] - spans[key][0]):
            spans[key] = (match_end, end)

    sections: list[Section] = []
    for seq, (key, (start, end)) in enumerate(
        sorted(spans.items(), key=lambda kv: kv[1][0])
    ):
        body = text[start:end].strip()
        if len(body) < MIN_SECTION_CHARS:
            continue
        part, item_no = key.split(":")
        # 10-K Item numbers are unique document-wide, so the bare label reads
        # better in a citation. 10-Q labels must carry the Part to be unique.
        label = f"Item {item_no}" if is_10k else f"Part {part} Item {item_no}"
        sections.append(Section(item=label, title=wanted[key], seq=seq, text=body))

    if not sections:
        return _whole_document_fallback(text)
    return sections


# Some filers do not organise the document by Item at all. Intel, for one,
# writes its 10-Q under custom topic headings and puts the SEC-required Item
# index in the back matter -- so every Item heading in the file sits in the
# last 1% of it, each span is a few dozen characters, and Item-based splitting
# finds nothing. Netflix's 10-Qs do something similar.
#
# Dropping those filings would silently remove whole companies from the corpus,
# which is worse than a coarser citation. The fallback indexes the document as
# one section: retrieval still works, and the citation degrades to the filing
# ("INTC 10-Q Q3 2026") without naming an Item.
FALLBACK_MIN_CHARS = 5_000


def _whole_document_fallback(text: str) -> list[Section]:
    if len(text) < FALLBACK_MIN_CHARS:
        return []
    return [Section(item="Full filing", title="Full filing text", seq=0, text=text)]


def store_sections(filing_id: int, sections: list[Section]) -> int:
    # Mark the attempt either way. A filing whose layout defeats the splitter
    # should not be retried on every run; re-extraction happens by clearing
    # ingested_at explicitly after a parser change.
    if not sections:
        with connect() as conn:
            conn.execute("UPDATE filings SET ingested_at = now() WHERE id = %s", (filing_id,))
        return 0
    with connect() as conn:
        with conn.cursor() as cur:
            cur.executemany(
                """
                INSERT INTO filing_sections (filing_id, item, title, seq, char_count, text)
                VALUES (%s, %s, %s, %s, %s, %s)
                ON CONFLICT (filing_id, item) DO UPDATE SET
                    title = EXCLUDED.title,
                    seq = EXCLUDED.seq,
                    char_count = EXCLUDED.char_count,
                    text = EXCLUDED.text
                """,
                [(filing_id, s.item, s.title, s.seq, s.char_count, s.text) for s in sections],
            )
            cur.execute("UPDATE filings SET ingested_at = now() WHERE id = %s", (filing_id,))
    return len(sections)


def ingest_filing_document(client: EdgarClient, filing: dict) -> int:
    """Fetch one filing, extract Items, and store them. Returns section count."""
    settings = get_settings()
    if not filing.get("primary_doc"):
        return 0

    # Filings are large and immutable; caching them makes re-runs of the
    # section-splitting logic free and keeps load off SEC's servers.
    cache_path = settings.raw_dir / f"{filing['accession_no']}.html"
    if cache_path.exists():
        html = cache_path.read_text(encoding="utf-8", errors="ignore")
    else:
        html = client.filing_document(
            filing["cik"], filing["accession_no"], filing["primary_doc"]
        )
        cache_path.write_text(html, encoding="utf-8", errors="ignore")

    text = html_to_text(html)
    sections = split_into_sections(text, filing["form"])
    return store_sections(filing["id"], sections)


def pending_filings(limit: int | None = None) -> list[dict]:
    sql = """
        SELECT id, cik, accession_no, form, primary_doc
        FROM filings
        WHERE ingested_at IS NULL AND primary_doc IS NOT NULL
        ORDER BY period_of_report DESC NULLS LAST
    """
    if limit:
        sql += f" LIMIT {int(limit)}"
    with connect(autocommit=True) as conn:
        return conn.execute(sql).fetchall()
