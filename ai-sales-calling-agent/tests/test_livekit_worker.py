"""Step 5B checks with the installed SDK, but without room or provider credentials."""

import asyncio
import json
import logging
import multiprocessing
from concurrent.futures import ProcessPoolExecutor
from time import time
from types import SimpleNamespace

import pytest
from langchain_core.messages import AIMessageChunk, HumanMessage
from livekit import rtc
from livekit.agents import AgentSession, llm
from livekit.agents.voice.io import AudioOutput, AudioOutputCapabilities

from app.agent import graph
from app.agent import llm as gateway
from app.agent.models import LeadQualification
from app.tools.leads import save_lead
from app.voice import config, latency, worker
from app.voice.receptionist import GREETING, PROVIDER_FALLBACK, Receptionist


@pytest.fixture
def settings(monkeypatch):
    monkeypatch.setattr(gateway, "load_dotenv", None)
    values = {
        "LIVEKIT_URL": "wss://offline.invalid",
        "LIVEKIT_API_KEY": "offline-livekit-key",
        "LIVEKIT_API_SECRET": "offline-livekit-secret",
        "SARVAM_API_KEY": "offline-sarvam-key",
        "SARVAM_STT_MODEL": "saaras:v4",
        "SARVAM_TTS_MODEL": "bulbul:v4-flash",
        "SARVAM_TTS_SPEAKER": "simran_enhi_customer",
        "LLM_API_KEY": "offline-gateway-key",
        "LLM_BASE_URL": "https://offline.invalid/v1",
        "LLM_MODEL": "offline-model",
    }
    for name, value in values.items():
        monkeypatch.setenv(name, value)
    return config.read_voice_settings()


@pytest.mark.parametrize(("name", "value", "error"), [
    ("LIVEKIT_API_SECRET", "", config.VoiceConfigError),
    ("SARVAM_API_KEY", "", config.VoiceConfigError),
    ("LIVEKIT_URL", "https://offline.invalid", config.VoiceConfigError),
    ("SARVAM_STT_MODEL", "saaras:v3", config.VoiceConfigError),
    ("SARVAM_TTS_MODEL", "bulbul:v3", config.VoiceConfigError),
    ("SARVAM_TTS_SPEAKER", "simran", config.VoiceConfigError),
    ("LLM_API_KEY", "", gateway.LLMConfigError),
])
def test_config_fails_closed_without_echoing_values(settings, monkeypatch, name, value, error):
    monkeypatch.setenv(name, value)
    with pytest.raises(error, match=name) as caught:
        config.read_voice_settings()
    assert not value or value not in str(caught.value)
    assert "offline-livekit-secret" not in repr(settings)
    assert "offline-sarvam-key" not in repr(settings)


@pytest.mark.asyncio
async def test_installed_sarvam_models_are_native_streams(settings):
    stt, tts = worker.make_stt(settings), worker.make_tts(settings)
    try:
        assert stt.model == "saaras:v4" and stt.capabilities.streaming
        assert tts.model == "bulbul:v4-flash" and tts.capabilities.streaming
        assert tts.sample_rate == 24_000
    finally:
        await stt.aclose()
        await tts.aclose()


async def ask(agent, text):
    context = llm.ChatContext.empty()
    context.add_message(role="system", content="SDK instructions must not be forwarded.")
    context.add_message(role="user", content=text)
    context.add_message(role="assistant", content="Temporary SDK placeholder")
    async with agent.llm.chat(chat_ctx=context) as stream:
        chunks = [chunk async for chunk in stream]
    assert all(chunk.delta and not chunk.delta.tool_calls for chunk in chunks)
    return [chunk.delta.content for chunk in chunks]


@pytest.mark.asyncio
async def test_bridge_isolates_rooms_and_filters_private_output(monkeypatch):
    turns = {}

    async def completion(prompt):
        transcripts = [m.content for m in prompt if isinstance(m, HumanMessage)]
        turns[transcripts[-1]] = transcripts
        assert "Hinglish" in prompt[0].content
        assert "SDK instructions" not in prompt[0].content
        yield AIMessageChunk(content="Namaste. ")
        yield AIMessageChunk(content="Aapko kya banana hai?" if transcripts[-1] != "private" else '{"lead_id":"1"}')

    monkeypatch.setattr(graph, "astream_chat", completion)
    first, second = Receptionist(), Receptionist()
    assert first.dialogue.conversation_id != second.dialogue.conversation_id
    assert await asyncio.gather(ask(first, "Main A hoon"), ask(second, "Main B hoon")) == [
        ["Namaste. Aapko kya banana hai?"], ["Namaste. Aapko kya banana hai?"],
    ]
    assert await ask(first, "private") == [graph._VOICE_FALLBACK]
    assert turns["private"] == ["Main A hoon", "private"]


@pytest.mark.asyncio
@pytest.mark.parametrize("timeout", [False, True])
async def test_provider_failure_and_deadline_only_emit_safe_fallback(monkeypatch, caplog, timeout):
    closed = asyncio.Event()

    async def completion(_prompt):
        try:
            yield AIMessageChunk(content="Unsafe partial ")
            if timeout:
                await asyncio.Event().wait()
            raise RuntimeError("internal-provider-detail")
        finally:
            closed.set()

    monkeypatch.setattr(graph, "astream_chat", completion)
    agent = Receptionist(turn_timeout=0.1 if timeout else 2)
    assert await ask(agent, "Hello") == [PROVIDER_FALLBACK]
    assert closed.is_set() and not agent.dialogue.has_dialogue
    assert "internal-provider-detail" not in caplog.text


@pytest.mark.asyncio
async def test_real_agent_session_routes_reply_and_interrupts_pending_generation(monkeypatch):
    entered, cancelled = asyncio.Event(), asyncio.Event()
    seen = []

    async def completion(prompt):
        turns = [msg.content for msg in prompt if isinstance(msg, HumanMessage)]
        seen.append(turns)
        if turns[-1] == "interrupt me":
            try:
                yield AIMessageChunk(content="Do not speak this partial reply.")
                entered.set()
                await asyncio.Event().wait()
            finally:
                cancelled.set()
        yield AIMessageChunk(content="What would you like to build?")

    monkeypatch.setattr(graph, "astream_chat", completion)
    receptionist = Receptionist()
    session = AgentSession(vad=None, turn_handling={"preemptive_generation": {"enabled": False}})
    session.output.set_audio_enabled(False)
    try:
        await session.start(receptionist, record=False, session_host=False)
        interrupted = session.generate_reply(user_input="interrupt me")
        await asyncio.wait_for(entered.wait(), 3)
        await asyncio.wait_for(session.interrupt(), 3)
        await asyncio.wait_for(cancelled.wait(), 3)
        assert interrupted.interrupted
        assert not receptionist.dialogue.has_dialogue
        finished = session.generate_reply(user_input="Next turn")
        await asyncio.wait_for(finished.wait_for_playout(), 3)
        assert finished.exception() is None
        assert seen == [["interrupt me"], ["Next turn"]]
        assert [msg.text_content for msg in session.history.messages() if msg.role == "assistant"] == [
            "What would you like to build?",
        ]
    finally:
        await session.aclose()


@pytest.mark.asyncio
async def test_sdk_only_synthesizes_approved_text_and_clears_interrupted_playout(monkeypatch):
    offered = []
    frame_playing, cleared, stopped = asyncio.Event(), asyncio.Event(), asyncio.Event()

    async def completion(_prompt):
        yield AIMessageChunk(content="Unapproved prefix. ")
        yield AIMessageChunk(content='{"lead_score": 95}')

    class SyntheticVoice(Receptionist):
        async def tts_node(self, text, model_settings):
            async for chunk in text:
                offered.append(chunk)
            try:
                yield rtc.AudioFrame.create(24_000, 1, 480)
                await asyncio.Event().wait()
            finally:
                stopped.set()

    class Output(AudioOutput):
        def __init__(self):
            super().__init__(label="offline-audio", capabilities=AudioOutputCapabilities(pause=False))

        async def capture_frame(self, frame):
            await super().capture_frame(frame)
            self.on_playback_started(created_at=time())
            frame_playing.set()

        def flush(self):
            super().flush()
            self.on_playback_finished(playback_position=0.02, interrupted=False)

        def clear_buffer(self):
            super().flush()
            self.on_playback_finished(playback_position=0.02, interrupted=True)
            cleared.set()

    monkeypatch.setattr(graph, "astream_chat", completion)
    session = AgentSession(vad=None, turn_handling={"preemptive_generation": {"enabled": False}})
    session.output.audio = Output()
    try:
        await session.start(SyntheticVoice(), record=False, session_host=False)
        handle = session.generate_reply(user_input="Hello")
        await asyncio.wait_for(frame_playing.wait(), 3)
        await asyncio.wait_for(session.interrupt(), 3)
        await asyncio.wait_for(cleared.wait(), 3)
        await asyncio.wait_for(stopped.wait(), 3)
        assert handle.interrupted
        assert "".join(offered) == graph._VOICE_FALLBACK
    finally:
        await session.aclose()


class FakeRoomJob:
    def __init__(self):
        self.room = object()
        self.proc = SimpleNamespace(userdata={"vad": object()})
        self.shutdowns = []
        self.callbacks = []

    def add_shutdown_callback(self, callback):
        self.callbacks.append(callback)

    def shutdown(self, reason):
        self.shutdowns.append(reason)


@pytest.mark.asyncio
@pytest.mark.parametrize("startup_fails", [False, True])
async def test_room_lifecycle_and_exactly_one_private_finalization(
    settings, monkeypatch, tmp_path, startup_fails,
):
    ctx = FakeRoomJob()
    closed, played, extractions = [], [], []

    class Provider:
        def __init__(self, label):
            self.label = label

        async def aclose(self):
            closed.append(self.label)

    class Session:
        def __init__(self, **kwargs):
            self.handlers = {}
            assert kwargs["turn_handling"]["interruption"]["enabled"]
            assert not kwargs["turn_handling"]["preemptive_generation"]["enabled"]

        def on(self, key):
            def register(fn):
                self.handlers[key] = fn
                return fn
            return register

        async def start(self, *, agent, room, record, room_options, session_host):
            assert room is ctx.room and not record and not session_host
            assert room_options.close_on_disconnect
            if startup_fails:
                raise RuntimeError("private provider response")
            assert await ask(agent, "We need an inventory web app") == ["How can we help?"]

        def say(self, text, *, allow_interruptions):
            assert allow_interruptions
            played.append(text)
            self.handlers["close"](None)

        async def aclose(self):
            closed.append("session")

    async def completion(_prompt):
        yield AIMessageChunk(content="How can we help?")

    def extract(*args, **kwargs):
        extractions.append(1)
        return LeadQualification(project_type="web app")

    path = tmp_path / "leads.json"
    monkeypatch.setattr(worker, "AgentSession", Session)
    monkeypatch.setattr(worker, "make_stt", lambda _: Provider("stt"))
    monkeypatch.setattr(worker, "make_tts", lambda _: Provider("tts"))
    monkeypatch.setattr(graph, "astream_chat", completion)
    monkeypatch.setattr(graph, "extract_lead_qualification", extract)
    monkeypatch.setattr(graph, "save_lead", lambda lead, **kwargs: save_lead(lead, data_path=path, **kwargs))
    if startup_fails:
        with pytest.raises(RuntimeError, match="Voice room setup failed") as error:
            await worker.run_room(ctx)
        assert "private provider response" not in str(error.value)
    else:
        await worker.run_room(ctx)
    for _ in range(2):
        await ctx.callbacks[0]()

    assert closed == ["session", "tts", "stt"]
    if startup_fails:
        assert not played and not extractions and not path.exists()
    else:
        assert played == [GREETING] and len(ctx.shutdowns) == 1 and extractions == [1]
        assert json.loads(path.read_text())[0]["qualification"]["project_type"] == "web app"


def test_latency_only_logs_numeric_measurements(caplog):
    with caplog.at_level(logging.INFO):
        latency.log_model({
            "first_text_seconds": 0.1, "generation_seconds": 0.4,
            "buffer_after_first_text_seconds": 0.3,
        })
        latency.log_conversation_item(llm.ChatMessage(
            role="user", content=["Private caller text"],
            metrics={"end_of_turn_delay": 0.5, "transcription_delay": 0.25},
        ))
        latency.log_conversation_item(llm.ChatMessage(
            role="assistant", content=["Private generated text"],
            metrics={"tts_node_ttfb": 0.2, "e2e_latency": 1.1},
        ))
    for duration in (
        "llm_first_text_ms=100.0", "llm_full_response_ms=400.0", "speech_buffer_after_first_text_ms=300.0",
        "end_of_turn_ms=500.0", "stt_final_after_speech_ms=250.0", "tts_first_audio_ms=200.0",
        "speech_end_to_worker_playout_ms=1100.0",
    ):
        assert duration in caplog.text
    assert "Private" not in caplog.text


def _save_in_process(args):
    path, i = args
    return save_lead(LeadQualification(), conversation_id=str(i), data_path=path)["success"]


def test_job_processes_share_local_json_without_losing_leads(tmp_path):
    path = tmp_path / "concurrent.json"
    with ProcessPoolExecutor(max_workers=3, mp_context=multiprocessing.get_context("spawn")) as pool:
        assert all(pool.map(_save_in_process, [(path, i) for i in range(12)]))
    assert len(json.loads(path.read_text())) == 12
