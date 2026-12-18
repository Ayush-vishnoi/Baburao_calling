# Codenstack VoiceAI

The repository provides a synchronous sales qualification CLI and a separate
LiveKit WebRTC receptionist worker using Sarvam. Both reuse the existing
LangGraph dialogue and the private lead qualification, scoring, summary, and
local JSON pipeline. FastAPI still serves only health and API documentation.
Live voice verification is pending credentials. Telephony, RAG, PostgreSQL
and a custom frontend are outside this release.

See the [Step 5B setup and verification notes](STEP_5B.md) and the
[historical Step 5A audit](STEP_5A.md).

## Project structure

```
ai-sales-calling-agent/
│
├── app/
│   ├── agent/      # Dialogue logic, system prompts, orchestration
│   ├── tools/      # Agent-callable functions (CRM, booking, lead capture)
│   ├── voice/      # LiveKit worker, supported LLM bridge, config and latency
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
├── requirements-linux-py312.lock
├── README.md
└── main.py         # Entry point
```

## Getting started

```bash
cd ai-sales-calling-agent

python3.12 -m venv .venv-voice   # use a clean environment, not the Step 5A venv
source .venv-voice/bin/activate

python -m pip install -r requirements.txt

python main.py
```

The API starts at `http://localhost:8000` (interactive docs at `/docs`).

```bash
curl http://localhost:8000/health
# {"status":"ok","version":"0.1.0"}
```

### Running the voice worker

Set the LiveKit, Sarvam and LLM settings in an untracked `.env` or inject them
via your environment. Use `.env.example` as a template without overwriting
existing local settings. Then run:

```bash
python -m app.voice.worker dev
```

In the same [LiveKit Cloud project's Agents dashboard](https://cloud.livekit.io/),
launch the [Agent Console](https://docs.livekit.io/testing/agent-console/),
select `codenstack-receptionist`, and start a new call with microphone access.
The worker is explicitly dispatched by that name. Use a private test room with
one caller. See the [live checklist](STEP_5B.md#live-verification-checklist).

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
LiveKit and Sarvam entries in [`.env.example`](.env.example) are required for
the voice worker, not the CLI or FastAPI. The Sarvam model IDs and default
persona are validated against the supported Step 5B configuration.

`app.agent.llm.chat` remains synchronous; `achat` uses async invocation and
`astream_chat` exposes **internal** provider deltas. A voice adapter should
create one `VoiceSession` per conversation. The worker sends only checked
`stream_reply` output to TTS and finalizes privately at the end of a call
with a completed dialogue turn. The reply is buffered before TTS; Sarvam
audio streams back once the approved text arrives.

## Adding knowledge

The optional [Step 6 knowledge base](STEP_6.md) uses reviewed public documents
in `knowledge/public/`, 1024-dimensional multilingual embeddings, and a
private Supabase pgvector schema. Ingestion is a separate operator command;
the LiveKit worker retrieves selectively and retains the existing qualification
flow. RAG is off by default, and FastAPI and JSON lead persistence are unchanged.

## Testing

```bash
pytest -q
```

The suite under `tests/` runs fully offline, using synthetic provider results
and local SDK sessions. No API key or network access is required.

```bash
pytest -q
# all tests passed
```

## Roadmap

- [x] Wire up the agent graph and system prompts in `app/agent/`
- [x] Implement the LiveKit/Sarvam worker and verify it offline
- [ ] Verify the pipeline in a real browser/WebRTC conversation
- [ ] Add Twilio webhooks and media-stream handling in `app/api/`
- [x] Build optional RAG ingestion and retrieval in `app/rag/`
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
