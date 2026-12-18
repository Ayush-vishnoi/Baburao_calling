"""Offline operator CLI; never imported by a voice conversation."""

import argparse
from dataclasses import dataclass
from pathlib import Path

from app.agent.llm import load_config
from app.rag.config import Settings, settings
from app.rag.documents import CHUNKER_VERSION, Document, chunks, digest, load_documents
from app.rag.embedding import download, embed
from app.rag.store import connect, vector


@dataclass
class Plan:
    changes: list[tuple[Document, str, list[tuple[str, str]]]]
    removed: list[str]


def plan(docs: list[Document], previous: dict[str, str], cfg: Settings, size: int, overlap: int) -> Plan:
    changes = []
    active = set()
    seen_content = set()
    for doc in sorted(docs, key=lambda d: d.key):
        content = chunks(doc, size, overlap)
        if not content:
            continue
        body_hash = digest(doc.text)
        if body_hash in seen_content:
            continue
        seen_content.add(body_hash)
        active.add(doc.key)
        fingerprint = digest(repr((body_hash, doc.source, CHUNKER_VERSION, size, overlap, cfg.index_model)))
        if previous.get(doc.key) != fingerprint:
            changes.append((doc, fingerprint, content))
    return Plan(changes, sorted(previous.keys() - active))


def sync(cfg: Settings, docs: list[Document], size: int, overlap: int, prune: bool = False) -> tuple[int, int]:
    with connect(cfg, ingest=True) as conn:
        # Serialize uploads. Readers see the previous corpus until commit.
        conn.execute("select pg_advisory_xact_lock(606016)")
        previous = dict(conn.execute("select key, fingerprint from voice_knowledge.documents").fetchall())
        ops = plan(docs, previous, cfg, size, overlap)
        if not ops.changes and len(ops.removed) == len(previous) and ops.removed:
            raise ValueError("Empty corpus snapshot; refusing to delete indexed knowledge.")
        for doc, fingerprint, content in ops.changes:
            conn.execute(
                """insert into voice_knowledge.documents (key, source, fingerprint)
                   values (%s,%s,%s) on conflict (key) do update
                   set source=excluded.source, fingerprint=excluded.fingerprint, updated_at=now()""",
                (doc.key, doc.source, fingerprint),
            )
            conn.execute("delete from voice_knowledge.chunks where document_key=%s", (doc.key,))
            with conn.cursor() as cur:
                for offset in range(0, len(content), 16):
                    batch = content[offset:offset + 16]
                    vectors = embed(cfg, [f"{section}\n{text}" for section, text in batch])
                    cur.executemany(
                        """insert into voice_knowledge.chunks
                           (document_key, ordinal, section, content, content_hash, model, embedding)
                           values (%s,%s,%s,%s,%s,%s,%s::extensions.vector)""",
                        [(doc.key, offset + i, section, text, digest(text), cfg.index_model, vector(values))
                         for i, ((section, text), values) in enumerate(zip(batch, vectors, strict=True))],
                    )
        if prune and ops.removed:
            conn.execute("delete from voice_knowledge.documents where key = any(%s)", (ops.removed,))
        return len(ops.changes), len(ops.removed) if prune else 0


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--path", type=Path, default=Path("knowledge/public"))
    parser.add_argument("--chunk-size", type=int, default=700)
    parser.add_argument("--overlap", type=int, default=100)
    parser.add_argument("--prune", action="store_true", help="Delete index entries absent from this complete snapshot.")
    parser.add_argument("--download-model", action="store_true")
    args = parser.parse_args()
    load_config()
    try:
        cfg = settings()
        if cfg is None:
            raise ValueError("Set RAG_ENABLED=true before ingestion.")
        if args.download_model:
            if cfg.provider != "local":
                raise ValueError("Model download applies only to the local embedding provider.")
            download(cfg)
            print("Embedding model cached.")
        else:
            docs = load_documents(args.path)
            if not docs:
                raise ValueError("No nonempty reviewed documents found.")
            changed, removed = sync(cfg, docs, args.chunk_size, args.overlap, args.prune)
            print(f"Reindexed {changed} document(s); removed {removed}.")
    except Exception as exc:
        raise SystemExit(f"Ingestion failed ({type(exc).__name__}); check settings, files and migration.") from None


if __name__ == "__main__":
    main()
