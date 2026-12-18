-- The voice corpus is private; use dedicated PostgreSQL credentials, not anon keys.
create schema if not exists extensions;
create extension if not exists vector with schema extensions;
create schema if not exists voice_knowledge;
revoke all on schema voice_knowledge from public, anon, authenticated;

create table voice_knowledge.documents (
    key text primary key,
    source text not null,
    fingerprint text not null,
    updated_at timestamptz not null default now()
);

create table voice_knowledge.chunks (
    document_key text not null references voice_knowledge.documents(key) on delete cascade,
    ordinal integer not null,
    section text not null,
    content text not null,
    content_hash text not null,
    model text not null,
    embedding extensions.vector(1024) not null,
    primary key (document_key, ordinal)
);

create index voice_knowledge_embedding_hnsw on voice_knowledge.chunks
    using hnsw (embedding extensions.vector_cosine_ops);
revoke all on all tables in schema voice_knowledge from public, anon, authenticated;
