from finsight.db.session import connect

with connect(autocommit=True) as c:
    rows = c.execute(
        """SELECT ct.ticker, f.form, f.accession_no, f.period_of_report
           FROM filings f JOIN companies ct USING (cik)
           WHERE f.ingested_at IS NOT NULL
             AND NOT EXISTS (SELECT 1 FROM filing_sections s WHERE s.filing_id = f.id)"""
    ).fetchall()
print("processed but empty:", [(r["ticker"], r["form"], str(r["period_of_report"])) for r in rows])
