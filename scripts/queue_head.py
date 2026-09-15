from finsight.db.session import connect
from finsight.rag.chunker import chunk_sections
from finsight.rag.index import filings_needing_chunks

pending = filings_needing_chunks()
print(f"pending: {len(pending)}")
for f in pending[:6]:
    with connect(autocommit=True) as c:
        secs = c.execute(
            "SELECT id, item, title, seq, text FROM filing_sections WHERE filing_id=%s ORDER BY seq",
            (f["id"],),
        ).fetchall()
    n = len(chunk_sections(secs))
    print(f"  {f['ticker']:6s} {f['form']:5s} {n:>4} chunks  ~{n/1.5/60:.1f} min")
