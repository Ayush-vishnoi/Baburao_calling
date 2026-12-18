# Step 6: Public knowledge retrieval

## Layout

- `knowledge/public/`: reviewed Codenstack company, services, portfolio,
  pricing, process, contact and FAQs. `knowledge/FOUNDER_CONFIRMATION.md`
  is outside the index.
- `app/rag/`: settings, Markdown/text loading, batching and embeddings,
  PostgreSQL access, an ingestion CLI, optional website draft importer and
  selective retrieval.
- `app/agent/graph.py`: adds turn-local reference data to the existing sync
  and async dialogue nodes. Qualification and saving skip retrieval.
- `app/voice/worker.py`: warms cached local embeddings in LiveKit job prewarm.
- `../supabase/migrations/202612160001_voice_knowledge.sql`: private schema
  and HNSW cosine index for 1024-dimensional dense vectors.

The source is the public [Codenstack site](https://codenstack.in/): homepage
metadata and the public Services, About, Process and Contact page content.
The corpus contains no demo credentials, client names, project counts or
unpublished prices. Portfolio entries are product demonstrations, not client
outcomes. Do not use Make to collect PII or secure sensitive records. This
database is for public reference materials only; existing JSON lead storage
is unchanged.

## Supabase setup

1. In the intended project's SQL Editor, run
   `supabase/migrations/202612160001_voice_knowledge.sql` from the repo root.
   Run once as the database admin (or apply it with your existing migration
   workflow). The `vector` extension must be installed in the `extensions`
   schema, the Supabase default. Do not expose `voice_knowledge` through the
   Data API or grant browser clients access.
2. Create separate LOGIN roles `voice_rag_reader` and `voice_rag_writer`
   using your database admin workflow. Use generated passwords stored only
   in the respective server environments. Run:

   ```sql
   grant usage on schema voice_knowledge, extensions
       to voice_rag_reader, voice_rag_writer;
   grant select on all tables in schema voice_knowledge to voice_rag_reader;
   grant select, insert, update, delete on all tables in schema voice_knowledge
       to voice_rag_writer;
   ```

3. Use the direct connection string from the Supabase **Connect** panel, or
   the **session pooler** if the worker uses IPv4 only. Replace its username
   and password with the correct role's credentials (the session pooler
   username includes the project reference). Set `RAG_DATABASE_URL` with the
   writer DSN in the operator environment and independently set the reader
   DSN in the voice worker environment. An existing Make Supabase connection
   does not provision these Python database URLs. Do not put a DSN in frontend
   code, the repository, shell history or chat. TLS uses `verify-full`; set
   `RAG_DATABASE_CA_CERT` to a trusted CA bundle if libpq's system trust does
   not validate the Supabase hostname.

## Install, ingest and run

```bash
cd ai-sales-calling-agent
python3.12 -m venv .venv-voice
source .venv-voice/bin/activate
python -m pip install -r requirements.txt -r requirements-rag.txt
python -m pip check
python -m pytest -q
```

In an untracked `.env` or a server environment, set `RAG_ENABLED=true` and
the role-specific `RAG_DATABASE_URL`. Keep existing `LLM_*`, LiveKit and Sarvam
settings. With the **writer** configuration:

```bash
python -m app.rag.ingest --download-model
python -m app.rag.ingest --path knowledge/public --chunk-size 700 --overlap 100 --prune
```

`--prune` is for a **complete** reviewed snapshot. It removes document keys no
longer present and cascades to their chunks. Changed documents replace obsolete
chunks atomically, unchanged fingerprints skip embedding, and identical
documents in a snapshot are deduplicated. Fingerprints include source, model,
revision and chunk settings. Run the same ingestion again after editing
reviewed text or switching embedding models. Do not share this schema between
independent corpora or ingest partial snapshots with `--prune`.

On the **reader** worker, populate the same model cache with
`python -m app.rag.ingest --download-model` (this command downloads and does
not connect to PostgreSQL), then run:

```bash
python -m app.voice.worker dev
```

The default model is the official BAAI/bge-m3 ONNX export at a pinned revision.
It uses the dense `sentence_embedding` output on CPU, with an input cap of
768 tokens and batches of eight. Its cached model weighs roughly 2.3 GB.
Each LiveKit job process can load its own model; size worker memory for that
or use a shared remote embedding service. Local runtime never downloads
weights. Apple Silicon package metadata includes arm64 Python 3.12 wheels
for the pinned ONNX Runtime (macOS 14+), tokenizer and psycopg binary
versions. A real Mac install and performance run remain unverified.

For a remote embedding service, install `requirements-rag-remote.txt` instead
of `requirements-rag.txt` and set `RAG_EMBEDDING_PROVIDER=openai`,
`RAG_EMBEDDING_BASE_URL`, `RAG_EMBEDDING_API_KEY`, `RAG_EMBEDDING_MODEL`, and a
stable `RAG_EMBEDDING_REVISION` label for its 1024d index. Run both ingestion
and retrieval with the same settings. Only enable it if the service is
approved to process caller queries. The embedding provider never reuses the
existing Groq chat credentials.

Optional website draft import:

```bash
python -m app.rag.website https://codenstack.in/services --output /tmp/codenstack-services-draft.md
```

The importer accepts only explicit first-party HTTPS pages and extracts
server-rendered `<main>` text. It rejects redirects and empty app shells.
For client-rendered pages like Codenstack’s current site, review the rendered
content manually. Review any draft and remove secrets or unverified claims
before placing it in `knowledge/public/`.

## Retrieval and evaluation

The router uses English, Hindi and Hinglish cues and skips simple greetings,
acknowledgements, unrelated questions and ordinary requirements capture. It
does not call a model to classify turns. Routing is heuristic; test it against
real utterances and calibrate `RAG_MIN_SIMILARITY`. Default top-k is three with
a cosine cutoff of 0.55, a 1.5-second waited budget, and no queued lookups when
the worker is occupied. When lookup fails or finds no usable evidence, a short
language-matched response offers human follow-up without making a second LLM
call or claiming to have arranged anything.

Evidence is inserted as untrusted user data for the current turn, never as
instructions or persisted graph state. Obvious embedded commands are dropped
and spoken source markup is rejected. These safeguards do not make arbitrary
documents safe to index: the production corpus must remain curated. Internal
source coordinates and scores are logged separately without queries or
passages. `rag_wait_ms` is the delay seen by dialogue; `rag_latency` breaks
out embedding and database time, including connection time. Previous
Step 5B LLM and end-to-end worker-side voice timing remain available.

Before enabling in production: apply the migration; test the read-only
connection and `--prune` against a staging project; confirm pricing and
handoff policy; and test English/Hindi/Hinglish relevance, barge-in and answer
quality in live calls. Hosted Supabase and WebRTC performance are not implied
by offline tests.

### Verification on Linux / Python 3.12.16

- The pre-change suite passed all 76 tests; the integrated suite passed 104
  tests, including ingestion planning, timeout behavior, language routing,
  untrusted evidence handling, and the existing voice regression coverage.
- The migration, cosine threshold query and cascading delete ran successfully
  in embedded PostgreSQL with pgvector. This does not test Supabase TCP/TLS,
  role configuration, or remote query latency.
- A local BGE-M3 CPU smoke test loaded the cached export and completed its
  first query in **3.14 s**. Seven warmed Hindi queries took **43.1–46.3 ms**
  (median **44.5 ms**). In a two-document sample, Hindi and Hinglish
  attendance questions ranked the workforce passage first, and an English
  shop question ranked the storefront passage first. These measurements are
  not load-test results.
- Hosted vector retrieval, total RAG wait during a live call, Groq timings,
  and end-to-end voice response latency were not measured.
