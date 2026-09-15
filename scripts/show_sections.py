from finsight.db.session import connect

with connect(autocommit=True) as c:
    rows = c.execute(
        """SELECT ct.ticker, f.form, s.item, s.title, s.char_count
           FROM filing_sections s
           JOIN filings f ON f.id = s.filing_id
           JOIN companies ct USING (cik)
           ORDER BY f.id, s.seq"""
    ).fetchall()
for r in rows:
    print(f"  {r['ticker']:6s} {r['form']:5s} {r['item']:18s} {r['title'][:40]:42s} {r['char_count']:>8,}")
