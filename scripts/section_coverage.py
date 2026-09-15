from finsight.db.session import connect

with connect(autocommit=True) as c:
    print("filings processed:", c.execute("SELECT COUNT(*) n FROM filings WHERE ingested_at IS NOT NULL").fetchone()["n"])
    print("filings with sections:", c.execute("SELECT COUNT(DISTINCT filing_id) n FROM filing_sections").fetchone()["n"])
    print("total sections:", c.execute("SELECT COUNT(*) n FROM filing_sections").fetchone()["n"])
    print()
    print("empty extractions by ticker:")
    rows = c.execute(
        """SELECT ct.ticker, f.form, COUNT(*) n
           FROM filings f JOIN companies ct USING (cik)
           WHERE f.ingested_at IS NOT NULL
             AND NOT EXISTS (SELECT 1 FROM filing_sections s WHERE s.filing_id = f.id)
           GROUP BY ct.ticker, f.form ORDER BY n DESC"""
    ).fetchall()
    for r in rows:
        print(f"   {r['ticker']:6s} {r['form']:5s} {r['n']}")
    if not rows:
        print("   none")
    print()
    print("sections per form:")
    for r in c.execute(
        """SELECT f.form, s.item, COUNT(*) n, ROUND(AVG(s.char_count)) avg_chars
           FROM filing_sections s JOIN filings f ON f.id = s.filing_id
           GROUP BY f.form, s.item ORDER BY f.form, n DESC"""
    ).fetchall():
        print(f"   {r['form']:5s} {r['item']:18s} {r['n']:>4}  avg {int(r['avg_chars']):>7,} chars")
