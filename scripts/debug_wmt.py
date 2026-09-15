from finsight.config import get_settings
from finsight.db.session import connect
from finsight.ingest.documents import ITEM_PATTERN, PART_PATTERN, _part_at, html_to_text

with connect(autocommit=True) as c:
    row = c.execute(
        """SELECT f.accession_no FROM filings f JOIN companies ct USING(cik)
           WHERE ct.ticker='WMT' AND f.ingested_at IS NOT NULL LIMIT 1"""
    ).fetchone()

path = get_settings().raw_dir / f"{row['accession_no']}.html"
text = html_to_text(path.read_text(encoding="utf-8", errors="ignore"))
parts = [(m.start(), m.group(1).upper()) for m in PART_PATTERN.finditer(text)]
print("PART markers:", parts[:12])
print()
matches = list(ITEM_PATTERN.finditer(text))
for i, m in enumerate(matches):
    num, letter, trail = m.groups()
    end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
    span = end - m.end()
    print(f"  @{m.start():>7} Part {_part_at(parts, m.start()):3s} Item {num}{letter or '':1s}  span={span:>7,}  {trail[:52]!r}")
