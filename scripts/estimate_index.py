"""Estimate chunk count and wall time without calling Bedrock."""

from finsight.config import get_settings
from finsight.db.session import connect
from finsight.rag.chunker import chunk_sections
from finsight.rag.index import filings_needing_chunks

pending = filings_needing_chunks()
total_chunks = 0
for f in pending:
    with connect(autocommit=True) as c:
        sections = c.execute(
            "SELECT id, item, title, seq, text FROM filing_sections WHERE filing_id=%s ORDER BY seq",
            (f["id"],),
        ).fetchall()
    total_chunks += len(chunk_sections(sections))

rate = get_settings().embedding_rate_limit
print(f"filings pending : {len(pending)}")
print(f"chunks to embed : {total_chunks:,}")
print(f"at {rate}/sec    : {total_chunks / rate / 60:.0f} minutes")
# Titan Text Embeddings V2 is $0.02 per million input tokens.
tokens = total_chunks * (get_settings().chunk_chars / 4)
print(f"est. Titan cost : ${tokens / 1e6 * 0.02:.2f}")
