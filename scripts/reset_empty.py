from finsight.db.session import connect

with connect() as c:
    n = c.execute(
        """UPDATE filings f SET ingested_at = NULL
           WHERE f.ingested_at IS NOT NULL
             AND NOT EXISTS (SELECT 1 FROM filing_sections s WHERE s.filing_id = f.id)"""
    ).rowcount
print("reset for re-extraction:", n)
