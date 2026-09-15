"""Postgres connection helpers.

psycopg3 connections, with pgvector's type adapters registered so that a
Python list round-trips to a `vector` column without manual string formatting.
"""

from __future__ import annotations

from contextlib import contextmanager
from pathlib import Path
from typing import Iterator

import psycopg
from pgvector.psycopg import register_vector
from psycopg.rows import dict_row

from finsight.config import get_settings

SCHEMA_PATH = Path(__file__).resolve().parent / "schema.sql"


@contextmanager
def connect(autocommit: bool = False) -> Iterator[psycopg.Connection]:
    settings = get_settings()
    conn = psycopg.connect(
        settings.database_url,
        row_factory=dict_row,
        autocommit=autocommit,
    )
    try:
        register_vector(conn)
        yield conn
        if not autocommit:
            conn.commit()
    except Exception:
        if not autocommit:
            conn.rollback()
        raise
    finally:
        conn.close()


def apply_schema() -> None:
    """Idempotently apply schema.sql.

    docker-compose runs this file on first boot of an empty volume; this makes
    it re-runnable against an existing database (and against RDS, which has no
    entrypoint hook).
    """
    sql = SCHEMA_PATH.read_text(encoding="utf-8")
    with connect(autocommit=True) as conn:
        conn.execute(sql)
    seed_concept_tags()


def seed_concept_tags() -> None:
    """Mirror the Python tag mapping into SQL so views can use it.

    Kept as a table rather than a hardcoded CASE so that adding a tag synonym
    is a one-line change in facts.py plus a re-run of `finsight init`.
    """
    from finsight.ingest.facts import TRACKED_TAGS

    rows = [
        (concept, tag, priority)
        for concept, tags in TRACKED_TAGS.items()
        for priority, tag in enumerate(tags)
    ]
    with connect() as conn:
        with conn.cursor() as cur:
            cur.executemany(
                """
                INSERT INTO concept_tags (concept, tag, priority)
                VALUES (%s, %s, %s)
                ON CONFLICT (concept, tag) DO UPDATE SET priority = EXCLUDED.priority
                """,
                rows,
            )


def healthcheck() -> dict:
    with connect(autocommit=True) as conn:
        version = conn.execute("SELECT version() AS v").fetchone()["v"]
        has_vector = conn.execute(
            "SELECT COUNT(*) AS n FROM pg_extension WHERE extname = 'vector'"
        ).fetchone()["n"]
        tables = conn.execute(
            """
            SELECT table_name FROM information_schema.tables
            WHERE table_schema = 'public' ORDER BY table_name
            """
        ).fetchall()
    return {
        "version": version.split(",")[0],
        "pgvector": bool(has_vector),
        "tables": [t["table_name"] for t in tables],
    }
