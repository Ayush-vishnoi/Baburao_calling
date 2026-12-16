# Step 5A audit and Step 5B handoff

## What exists

- `main.py` starts FastAPI. The ASGI app has `/health` and generated OpenAPI and
  Swagger docs; the Figma Make wrapper serves those Swagger docs at `/`.
- The current graph uses caller-owned state and a synchronous Chat Completions
  client. The CLI carries the transcript across turns. Finalization is
  explicit: native structured output first, validated JSON with one malformed
  response retry as fallback, then deterministic summary, scoring and local
  JSON upsert. This flow and its legacy state fields remain intact.
- Voice, RAG and database packages are scaffold placeholders. There is no
  browser client, WebRTC room worker, Docker definition, telephony, or API
  route for live agent turns. Root-level `test_*.py` scripts are manual live
  probes; `pytest.ini` deliberately discovers only the offline `tests/` suite.

## Compatibility

| Area | Evidence and decision |
| --- | --- |
| Python | Make now selects Python 3.12. Use a fresh virtual environment instead of reusing one built under 3.11. |
| LangChain / LangGraph | Existing `langchain==0.3.3`, `langchain-core==0.3.33`, `langchain-openai==0.2.2`, and `langgraph==0.2.60` expose the APIs Step 5A needs: `invoke`, `ainvoke`, `astream` and dual-mode `RunnableLambda`. [ChatOpenAI docs](https://docs.langchain.com/oss/python/integrations/chat/openai) and [LangGraph streaming docs](https://docs.langchain.com/oss/python/langgraph/streaming) describe the interfaces. Newer graph streaming envelopes are not assumed. |
| LiveKit and Silero | [LiveKit's Sarvam STT](https://docs.livekit.io/agents/models/stt/plugins/sarvam/) and [TTS](https://docs.livekit.io/agents/models/tts/plugins/sarvam/) guides document the plugin. [LiveKit Agents 1.9.3 release metadata](https://pypi.org/project/livekit-agents/1.9.3/) allows Python 3.12 but requires `openai>=3.19,<4`. This repo pins `openai==1.51.0`; `langchain-openai==0.2.2` also requires `openai<2`. Silero adds a native ONNX Runtime dependency. Do not install the new voice extras into this environment until the constraints are resolved. |
| Saaras / Bulbul | Sarvam documents [`saaras:v4` realtime WebSocket STT](https://docs.sarvam.ai/api-reference/speech-to-text/transcribe/realtime/ws) and [`bulbul:v4-flash` TTS](https://docs.sarvam.ai/api-reference/text-to-speech/convert). The [release-tagged LiveKit Sarvam plugin](https://github.com/livekit/agents/tree/livekit-agents%401.9.3/livekit-plugins/livekit-plugins-sarvam/livekit/plugins/sarvam) declares both identifiers; the rendered LiveKit TTS guide still lists older models. Confirm Flash voice persona, language, streaming codec/sample rate, and subscription access before wiring. |
| Existing scaffold dependencies | No package pins were changed for Step 5A. FastAPI, Pydantic and the offline agent are exercised by regression tests, not a production security audit. Chroma, SQL and telephony are not used by the active app; do not read their presence as implementation or compatibility proof. |

## Session and speech boundary

`VoiceSession` owns a fresh conversation ID and transcript. It serializes turns
and finalization on one event loop; do not share the instance across calls.
The async dialogue node reads only conversation messages, binds no tools, and
does not pass private qualification state into its model prompt. Raw provider
chunks and graph events are internal. The session yields only a checked
complete reply; structured markers and tool-bearing output fall back to a
generic sentence, and non-text blocks are not read aloud. Do not treat the
text guard as a general-purpose redaction service for arbitrary caller input.

`finalize()` returns save success, not the summary, score, or record. It
executes the synchronous qualification in a thread. Cancellation of dialogue
does not commit a partial turn; cancellation cannot stop qualification
already running in a thread. The JSON writer now serializes read-modify-write
within one process and still atomically replaces its file. It does not lock
across worker processes or provide durable session recovery.

## Git hygiene

- `.DS_Store` and the empty custom-icon file named `Icon` with a trailing
  carriage return are tracked macOS metadata. Ignore rules now cover future
  copies. These two existing index entries are candidates for untracking;
  this audit does not rewrite Git history.
- Keep environments, caches, build output, recordings, transcripts, SQLite
  files and `data/leads.json` out of Git. The current tracked-file inventory
  contained none of these artifacts and no populated `.env` or key files.
  This is a filename and repository review, not a secret-history certification.
- Keep credential values out of `.env.example`, logs and CLI transcripts.
  The existing live smoke scripts use provider-specific diagnostics and can
  print gateway details or raw provider errors; do not use them as production
  workers or share their unreviewed output.

## Before Step 5B implementation

1. Resolve the shared OpenAI SDK constraint in a clean Python 3.12 environment.
   Evaluate a coordinated LangChain/LangGraph/SDK upgrade with regressions,
   or an explicitly separated voice worker and dependency set. Lock the chosen
   versions and verify installs on the intended Linux/Docker target.
2. Configure LiveKit and Sarvam securely, select a V4 Flash persona, and confirm
   that the chosen OpenAI-compatible gateway supports streaming and the native
   structured-output or JSON fallback required by qualification.
3. Run a real WebRTC session with Silero, Saaras V4 and Bulbul V4 Flash. Verify
   audio format, first-audio latency, turn detection, interruption, cancellation,
   concurrency and failure paths. Keep raw state/LLM deltas away from TTS.
4. Define the lead retention policy and deployment topology. Keep JSON on a
   single writer until a multi-worker persistence design is in place.

Step 5A is an offline integration boundary, not a live voice validation.
