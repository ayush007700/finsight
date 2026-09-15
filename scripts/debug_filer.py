import sys

from finsight.config import get_settings
from finsight.db.session import connect
from finsight.ingest.documents import ITEM_PATTERN, PART_PATTERN, VALID_ITEMS, _part_at, html_to_text

ticker = sys.argv[1]
with connect(autocommit=True) as c:
    row = c.execute(
        """SELECT f.accession_no, f.form FROM filings f JOIN companies ct USING(cik)
           WHERE ct.ticker=%s AND f.primary_doc IS NOT NULL
           ORDER BY f.period_of_report DESC LIMIT 1""",
        (ticker,),
    ).fetchone()

path = get_settings().raw_dir / f"{row['accession_no']}.html"
if not path.exists():
    print("not cached:", path)
    raise SystemExit(1)

text = html_to_text(path.read_text(encoding="utf-8", errors="ignore"))
parts = [(m.start(), m.group(1).upper()) for m in PART_PATTERN.finditer(text)]
valid = VALID_ITEMS["10-K" if row["form"].startswith("10-K") else "10-Q"]
print(f"{ticker} {row['form']}  chars={len(text):,}  PART markers={parts[:10]}")
for m in ITEM_PATTERN.finditer(text):
    num, letter, trail = m.groups()
    item_no = f"{num}{(letter or '').upper()}"
    part = _part_at(parts, m.start())
    ok = "OK " if item_no in valid.get(part, set()) else "drop"
    print(f"  @{m.start():>7} {ok} Part {part:3s} Item {item_no:3s}  {trail[:50]!r}")
