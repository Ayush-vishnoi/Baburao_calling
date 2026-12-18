"""Server-only PostgreSQL access; all values are bound parameters."""

from contextlib import contextmanager
from dataclasses import dataclass
import os

from app.rag.config import Settings


@dataclass(frozen=True)
class Hit:
    key: str
    source: str
    section: str
    text: str
    score: float


def vector(values: list[float]) -> str:
    return "[" + ",".join(map(str, values)) + "]"


@contextmanager
def connect(cfg: Settings, *, ingest: bool = False):
    import psycopg

    with psycopg.connect(
        cfg.dsn, sslmode="verify-full",
        sslrootcert=os.getenv("RAG_DATABASE_CA_CERT") or "system", connect_timeout=3,
        prepare_threshold=None,
    ) as conn:
        if not ingest:
            conn.execute("set transaction read only")
        conn.execute(
            "select set_config('statement_timeout', %s, true)",
            (str(30000 if ingest else int(cfg.timeout * 1000)),),
        )
        yield conn


def search(cfg: Settings, embedding: list[float]) -> list[Hit]:
    with connect(cfg) as conn:
        rows = conn.execute(
            """
            with nearest as materialized (
                select document_key, section, content, content_hash,
                       embedding OPERATOR(extensions.<=>) %s::extensions.vector as distance
                from voice_knowledge.chunks
                where model = %s
                order by distance
                limit %s
            ), unique_hits as (
                select distinct on (content_hash) * from nearest
                where distance <= %s
                order by content_hash, distance, document_key
            )
            select h.document_key, d.source, h.section, h.content, 1 - h.distance
            from unique_hits h join voice_knowledge.documents d on d.key = h.document_key
            order by h.distance, h.document_key, h.section
            limit %s
            """,
            (vector(embedding), cfg.index_model, cfg.top_k * 5, 1 - cfg.threshold, cfg.top_k),
        ).fetchall()
    return [Hit(*row) for row in rows]
