"""Confirm the HNSW index is actually used, and check retrieval diversity."""

from finsight.db.session import connect
from finsight.rag.embeddings import get_embedder

vec = get_embedder().embed("customer concentration risk")

with connect(autocommit=True) as c:
    print("chunks:", c.execute("SELECT COUNT(*) n FROM filing_chunks").fetchone()["n"])
    print()
    plan = c.execute(
        """EXPLAIN ANALYZE
           SELECT id FROM filing_chunks
           WHERE embedding IS NOT NULL
           ORDER BY embedding <=> %s::vector LIMIT 12""",
        (vec,),
    ).fetchall()
    for row in plan:
        print("  ", row["QUERY PLAN"])
