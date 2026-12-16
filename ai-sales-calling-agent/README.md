# Codenstack VoiceAI

This repository currently provides a text-based sales qualification agent,
validated lead extraction and scoring, deterministic summaries, and local JSON
persistence. FastAPI serves health and API documentation; it does not expose a
chat, call, or ingestion endpoint. Step 5A adds an async, session-isolated
boundary for a future Codenstack business receptionist voice worker. LiveKit,
Sarvam, telephony, RAG, PostgreSQL, and the frontend are not wired.

See the [Step 5A audit and Step 5B handoff](STEP_5A.md) for compatibility and
outstanding work.

## Project structure

```
ai-sales-calling-agent/
│
├── app/
│   ├── agent/      # Dialogue logic, system prompts, orchestration
│   ├── tools/      # Agent-callable functions (CRM, booking, lead capture)
│   ├── voice/      # STT, TTS and telephony adapters
│   ├── rag/        # Document ingestion, embeddings, retrieval
│   ├── database/   # Engine, sessions, ORM models
│   └── api/        # FastAPI app and route handlers
│
├── knowledge/      # Source documents for the RAG index (.md, .pdf, .txt)
├── tests/          # Unit and integration tests
│
├── .env            # Local secrets (git-ignored)
├── .env.example    # Documented environment template
├── .gitignore
├── requirements.txt
├── README.md
└── main.py         # Entry point
```

## Getting started

```bash
cd ai-sales-calling-agent

python3.12 -m venv .venv       # use a new venv if migrating from Python 3.11
source .venv/bin/activate        # Windows: .venv\Scripts\activate

pip install -r requirements.txt

cp .env.example .env             # then fill in your API keys

python main.py
```

The API starts at `http://localhost:8000` (interactive docs at `/docs`).

```bash
curl http://localhost:8000/health
# {"status":"ok","version":"0.1.0"}
```

### Running the agent from the terminal

The qualification agent is a separate CLI entry point that talks to the same
gateway and keeps the conversation state between turns:

```bash
python test_agent.py              # interactive multi-turn conversation
python test_langchain.py          # single-shot connectivity check
python test_gateway.py            # raw OpenAI SDK connectivity check
python verify_graph_offline.py    # offline graph check - no network needed
```

### Step 4: structured lead qualification

Normal conversation turns preserve the LangGraph message state without
extracting or saving a lead. A caller explicitly finalizes a state by setting
`finalize_lead=True` (or `request_summary=True`) before invoking the graph.
The workflow then validates a `LeadQualification`, creates a deterministic
handoff summary, and saves it atomically to `data/leads.json`. Reusing the
conversation ID updates the existing record instead of creating a duplicate.

The extractor first attempts LangChain's configured structured-output method.
If the provider rejects that capability, it requests strict JSON, accepts a
JSON object in a markdown fence, retries malformed output once, and refuses to
save invalid data.

## Configuration

Set `LLM_BASE_URL` (the API base, not `/chat/completions`), `LLM_MODEL`, and
`LLM_API_KEY` for any chat provider that implements OpenAI-compatible Chat
Completions. Optional settings are `LLM_TEMPERATURE`, `LLM_TIMEOUT_SECONDS`,
and `LLM_MAX_RETRIES`. Environment values take precedence over the local
`.env` file. FastAPI health and docs require none of these values. The
LiveKit and Sarvam entries in [`.env.example`](.env.example) are placeholders
for Step 5B, not active configuration.

`app.agent.llm.chat` remains synchronous; `achat` uses async invocation and
`astream_chat` exposes **internal** provider deltas. A voice adapter should
create one `VoiceSession` per conversation, consume `stream_reply` for approved
speech only, and call `finalize` separately for private lead processing. The
reply is buffered and checked as a whole; this does not provide token-to-audio
streaming.

## Adding knowledge

Drop product docs, pricing sheets or FAQs into `knowledge/`, then run the
ingestion job to (re)build the vector index:

```bash
python -m app.rag.ingest --path ./knowledge
```

> The ingestion module is a placeholder in this scaffold — implement
> `app/rag/ingest.py` to wire it to your chosen vector store.

## Testing

```bash
pytest -q
```

The suite under `tests/` runs fully offline - the LLM call is replaced with a
deterministic stub, so no API key or network access is required.

```bash
pytest -q
# all tests passed
```

## Roadmap

- [x] Wire up the agent graph and system prompts in `app/agent/`
- [ ] Implement the streaming voice loop in `app/voice/`
- [ ] Add Twilio webhooks and media-stream handling in `app/api/`
- [ ] Build the RAG ingestion + retrieval pipeline in `app/rag/`
- [ ] Persist transcripts and leads via `app/database/`
- [ ] Add tools: CRM lookup, calendar booking, call summary

## Troubleshooting

| Symptom | Cause | Fix |
| --- | --- | --- |
| `403 email_verification_required` | The gateway account email is not confirmed | Open the confirmation link sent on signup at <https://tokenharbor.ai/dashboard>, then retry |
| `402` / `billing_error` | Free token quota exhausted | Top up the gateway plan and retry |
| `401` / `invalid_api_key` | Wrong or revoked key | Re-copy `LLM_API_KEY` from `.env` |
| `404` / `model_not_found` | Model not enabled on the gateway | Set `LLM_MODEL` to a model listed in your gateway dashboard |
| `ImportError: No module named 'fastapi'` | Dependencies not installed | Activate the venv and run `pip install -r requirements.txt` |

> `requirements.txt` pins `langchain-core==0.3.33` and `chromadb==0.5.3`
> because `langchain 0.3.3` requires `langchain-core>=0.3.10` while `langgraph
> 0.2.x` excludes `langchain-core` `0.3.0`-`0.3.22`, and `langchain-chroma
> 0.1.4` excludes `chromadb` `0.5.4`/`0.5.5`.
