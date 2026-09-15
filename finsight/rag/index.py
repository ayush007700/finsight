"""Embed filing sections into pgvector."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

from finsight.config import get_settings
from finsight.db.session import connect
from finsight.rag.chunker import Chunk, chunk_sections
from finsight.rag.embeddings import get_embedder

# Titan embeds a single string per call, so throughput comes from concurrency
# rather than batching. The useful ceiling is set by the account's Bedrock
# quota, not by this number -- the embedder paces itself (see embeddings.py),
# so extra workers past the quota just wait.


@dataclass
class IndexStats:
    filings: int = 0
    chunks: int = 0
    skipped: int = 0
    failed: int = 0


def filings_needing_chunks(limit: int | None = None) -> list[dict]:
    sql = """
        SELECT f.id, f.accession_no, f.form, f.fiscal_year, f.fiscal_period, c.ticker
        FROM filings f
        JOIN companies c ON c.cik = f.cik
        WHERE EXISTS (SELECT 1 FROM filing_sections s WHERE s.filing_id = f.id)
          AND NOT EXISTS (SELECT 1 FROM filing_chunks k WHERE k.filing_id = f.id)
        ORDER BY f.period_of_report DESC NULLS LAST
    """
    if limit:
        sql += f" LIMIT {int(limit)}"
    with connect(autocommit=True) as conn:
        return conn.execute(sql).fetchall()


def _load_sections(filing_id: int) -> list[dict]:
    with connect(autocommit=True) as conn:
        return conn.execute(
            """
            SELECT id, item, title, seq, text
            FROM filing_sections WHERE filing_id = %s ORDER BY seq
            """,
            (filing_id,),
        ).fetchall()


def _embed_chunks(chunks: list[Chunk]) -> list[list[float]]:
    embedder = get_embedder()
    workers = get_settings().embedding_concurrency
    with ThreadPoolExecutor(max_workers=workers) as pool:
        return list(pool.map(lambda c: embedder.embed(c.text), chunks))


def _store_chunks(filing_id: int, chunks: list[Chunk], vectors: list[list[float]]) -> int:
    with connect() as conn:
        with conn.cursor() as cur:
            cur.executemany(
                """
                INSERT INTO filing_chunks
                    (filing_id, section_id, chunk_index, text, n_chars, embedding)
                VALUES (%s, %s, %s, %s, %s, %s)
                ON CONFLICT (filing_id, chunk_index) DO UPDATE SET
                    text = EXCLUDED.text,
                    n_chars = EXCLUDED.n_chars,
                    embedding = EXCLUDED.embedding
                """,
                [
                    (filing_id, c.section_id, c.index, c.text, c.n_chars, v)
                    for c, v in zip(chunks, vectors)
                ],
            )
    return len(chunks)


def index_filing(filing_id: int) -> int:
    sections = _load_sections(filing_id)
    if not sections:
        return 0
    chunks = chunk_sections(sections)
    if not chunks:
        return 0
    vectors = _embed_chunks(chunks)
    return _store_chunks(filing_id, chunks, vectors)


def index_pending(limit: int | None = None, progress=None) -> IndexStats:
    stats = IndexStats()
    for filing in filings_needing_chunks(limit):
        # A single filing that will not embed must not end a run that has
        # hours of work left. Chunks commit per filing, so the next run
        # picks up exactly where this one stopped.
        try:
            count = index_filing(filing["id"])
        except Exception as exc:  # noqa: BLE001
            stats.failed += 1
            if progress:
                progress(filing, None, exc)
            continue
        if count:
            stats.filings += 1
            stats.chunks += count
        else:
            stats.skipped += 1
        if progress:
            progress(filing, count, None)
    return stats
