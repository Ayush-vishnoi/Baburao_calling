# Step 5B: LiveKit voice worker

## Dependency compatibility

The existing 59 offline tests passed on Python 3.12.16 before edits and again
after the coordinated dependency upgrade. All packages resolve in **one**
clean Python 3.12 Linux x86-64 environment with normal pip dependency checks.
Use `requirements.txt` for the pinned direct packages and extras; it loads
`requirements-linux-py312.lock` for the exact transitive versions. Other
platforms and architectures have not been verified.

Verification on a second clean install of the lock: **76 offline tests**
(59 regressions and 17 new tests), `pip check`, and the standalone lead
qualification workflow passed. New tests exercise the SDK's cancellation
and playout clearing with synthetic audio, not a live room.

| Component | Resolved version |
| --- | --- |
| Python (verified) | 3.12.16 |
| LiveKit Agents, Sarvam, Silero, LangChain and OpenAI plugins | 1.9.3 each |
| LiveKit RTC / API / protocol | 1.2.1 / 2.0.1 / 2.0.1 |
| LangChain / LangChain Core / LangChain OpenAI / LangGraph | 1.7.0 / 1.9.5 / 1.8.10 / 1.3.4 |
| OpenAI / HTTPX / HTTPX2 | 3.71.0 / 0.28.1 / 2.18.1 |
| FastAPI / Uvicorn / Pydantic | 0.115.0 / 0.30.6 / 2.14.4 |
| ONNX Runtime / filelock | 1.32.0 / 4.6.1 |

[LiveKit Agents 1.9.3](https://pypi.org/project/livekit-agents/1.9.3/) requires
OpenAI `>=3.19,<4`; the [LiveKit OpenAI plugin](https://pypi.org/project/livekit-plugins-openai/1.9.3/),
pulled in by Sarvam, raises the floor to `>=3.28`. The previous
`langchain-openai==0.2.2` required OpenAI `<2`. The
[new LangChain OpenAI package](https://pypi.org/project/langchain-openai/1.8.10/)
requires OpenAI `>=2.45.0`, so `3.71.0` satisfies both sides. The
[LangChain plugin](https://pypi.org/project/livekit-plugins-langchain/1.9.3/)
requires LangGraph `>=1.2.14`. The active stack no longer installs unused
Chroma, SQL, or other scaffold packages that had no runtime callers; their
placeholder modules were not removed or implemented. Do not upgrade a Step 5A
venv in place: pip can leave obsolete packages behind.

## Pipeline and scope

The LiveKit worker uses a named, explicitly dispatched WebRTC room job.
`AgentSession` owns microphone audio, prewarmed local Silero VAD, voice-based
endpointing and interruption, and streaming Sarvam STT and TTS. The delivered
opening greeting is fixed text. The dialogue prompt matches English, Hindi,
or Hinglish and asks one question at a time without promising prices,
capabilities or bookings. No calendar, call transfer, or SIP integration is
provided.

- The installed [Sarvam plugin](https://docs.livekit.io/agents/models/stt/plugins/sarvam/)
  reports native streaming support for `saaras:v4` and `bulbul:v4-flash`.
  The STT plugin uses Sarvam's [legacy-compatible WebSocket route](https://docs.sarvam.ai/api-reference/legacy/speech-to-text/transcribe/ws),
  which documents V4, `unknown` language detection, and `codemix` output. It does
  **not** switch to the separate realtime-v4 wire protocol. TTS uses the
  supported 24 kHz stream rate and an explicit bilingual persona,
  `simran_enhi_customer`; see the [Sarvam voice list](https://docs.sarvam.ai/api/api-guides-tutorials/text-to-speech/voices).
  Models are never downgraded automatically and invalid personas fail startup.
- The [official LiveKit LangChain adapter](https://docs.livekit.io/agents/models/llm/langchain/)
  accepts graph `messages`/`custom` streams. Its default mode can emit raw
  intermediate chunks before the application's output check, and it rebuilds
  graph input from SDK chat history rather than using the existing
  caller-owned `VoiceSession`. Instead, the small `SessionLLM` implements
  LiveKit's `LLM`/`LLMStream` interface. `AgentSession` remains responsible for
  interruption and playout. Only the latest caller text enters the bridge; the
  only model output exits as a single validated text chunk. No tools are bound.
- Preemptive generation is off. An interruption can cancel in-flight
  generation, which does not commit a partial turn. After the full reply is
  approved, a caller can interrupt its playback; the dialogue history in
  Step 5B may still contain the full approved reply, not just the heard prefix.
- Call shutdown explicitly finalizes once if a completed dialogue turn
  exists. Extraction, score, summary and save results are private. A
  per-file OS lock protects local JSON read/modify/write across LiveKit job
  processes on the same host. It is not a distributed database. A synchronous
  qualification request already running in a thread may outlast its await
  deadline; shutdown does not launch a duplicate retry.

## Setup

```bash
cd ai-sales-calling-agent
python3.12 -m venv .venv-voice
source .venv-voice/bin/activate
python -m pip install -r requirements.txt
python -m pip check
python -m pytest -q
```

Use `.env.example` as a template for an **untracked** `.env` or inject the
variables into the worker environment. Never paste secret values into chat or
browser client code. Use the LiveKit Cloud project URL (`wss://…`), API key
and secret for `LIVEKIT_URL`, `LIVEKIT_API_KEY` and `LIVEKIT_API_SECRET`. Set
`SARVAM_API_KEY` with access to both speech models. Use `SARVAM_STT_MODEL=saaras:v4`,
`SARVAM_TTS_MODEL=bulbul:v4-flash` and a compatible `SARVAM_TTS_SPEAKER`
(default `simran_enhi_customer`). Set `LLM_BASE_URL` to the gateway API base
without `/chat/completions`, and set `LLM_API_KEY` and `LLM_MODEL` for a model
that supports streaming Chat Completions. Configuration errors name variables
without printing values. The existing Make preview does not run the worker.

```bash
python -m app.voice.worker dev
```

Use `python -m app.voice.worker start` for non-reloading worker mode.
The synchronous CLI still runs with `python test_agent.py`.

## Live verification checklist

1. Confirm `codenstack-receptionist` is registered in the same LiveKit Cloud
   project as your test room. In the project's **Agents** dashboard, choose
   **Launch Console** and connect to that named agent with the microphone
   enabled. See the official [Agent Console](https://docs.livekit.io/testing/agent-console/)
   and [named dispatch](https://docs.livekit.io/agents/server/agent-dispatch/) docs.
2. Listen for the fixed greeting. Say a fictional project request in English,
   then switch to Hindi/Hinglish. Check the final STT text and listen for a
   short, context-aware reply in the same language. Interrupt while it is
   speaking and verify that playback stops and the next turn is handled.
3. Open a second private room, confirm it does not know the first room's
   details, then disconnect both. Verify separate sanitized lead records in
   local `data/leads.json` and one record per conversation. Use test data only.
4. Inspect worker `voice_latency` lines for complete, non-interrupted turns.
   Do not export raw console traces or caller content when reporting metrics.

**Live status:** Pending. No LiveKit, Sarvam, or gateway credentials were
available to the worker during verification. Installed SDK capabilities,
offline interruption and session behavior are not proof of audible WebRTC.

## Latency measurements

Worker logs are in milliseconds and contain stage names and numbers only.

| Log field | Measurement |
| --- | --- |
| `end_of_turn_ms` | SDK: VAD speech end to committed end of turn |
| `stt_final_after_speech_ms` | SDK: VAD speech end to final transcript, not a vendor compute-only figure |
| `llm_first_text_ms` | Model request path start to first non-empty text delta; a TTFT proxy, not the first hidden token |
| `llm_full_response_ms` | Model request path start to the checked reply; includes stream consumption and validation |
| `speech_buffer_after_first_text_ms` | First text delta to approved release; overlaps LLM generation and must not be added to it |
| `tts_first_audio_ms` | SDK: first TTS input to first audio frame from its TTS node |
| `speech_end_to_worker_playout_ms` | SDK: speech end to worker-side playback start; does not include browser/network playout |

Unavailable samples are omitted. The offline suite uses synthetic timing
values for assertion, not latency benchmarks. No live latency was measured.

## Step 5C gate

The dependency set and SDK bridge are ready for a credentialed smoke test.
Before optimizing latency or claiming live readiness, confirm model access
and audible runs, establish per-language latency baselines, verify actual
barge-in and speech heard on the browser, and agree on lead retention and
failure recovery. Do not remove full-reply validation until a safer streaming
speech boundary is proven.
