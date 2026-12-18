"""Run with `python -m app.voice.worker dev` (explicit LiveKit dispatch)."""

from __future__ import annotations

import asyncio
import logging
import sys
from collections.abc import Awaitable, Callable
from contextlib import AsyncExitStack

from livekit.agents import AgentServer, AgentSession, JobContext, JobProcess, cli, room_io
from livekit.agents.types import APIConnectOptions
from livekit.agents.voice.agent_session import SessionConnectOptions
from livekit.plugins import sarvam, silero

from app.agent.llm import LLMConfigError, load_config
from app.rag.retrieve import prewarm as prewarm_knowledge
from app.voice.config import AGENT_NAME, VoiceConfigError, VoiceSettings, read_voice_settings
from app.voice.latency import log_conversation_item
from app.voice.receptionist import GREETING, Receptionist

logger = logging.getLogger(__name__)


def prewarm(proc: JobProcess) -> None:
    proc.userdata["vad"] = silero.VAD.load()
    load_config()
    prewarm_knowledge()


def make_stt(settings: VoiceSettings) -> sarvam.STT:
    return sarvam.STT(
        model=settings.stt_model, api_key=settings.sarvam_api_key,
        language="unknown", mode="codemix", sample_rate=16_000, flush_signal=True,
    )


def make_tts(settings: VoiceSettings) -> sarvam.TTS:
    return sarvam.TTS(
        model=settings.tts_model, speaker=settings.tts_speaker,
        api_key=settings.sarvam_api_key, target_language_code="en-IN",
        speech_sample_rate=24_000,
    )


async def _bounded_close(close: Callable[[], Awaitable[None]], label: str) -> None:
    try:
        async with asyncio.timeout(4):
            await close()
    except Exception as exc:
        logger.warning("Voice %s close did not complete (%s).", label, type(exc).__name__)


async def run_room(ctx: JobContext) -> None:
    settings = read_voice_settings()
    receptionist = Receptionist()
    resources = AsyncExitStack()
    finished = False
    started = False

    async def finish() -> None:
        nonlocal finished
        if finished:
            return
        finished = True
        await resources.aclose()
        if started and receptionist.dialogue.has_dialogue:
            # Closing a call is the explicit finalization boundary, like CLI exit.
            try:
                async with asyncio.timeout(20):
                    saved = await receptionist.dialogue.finalize()
                if not saved:
                    logger.warning("Voice lead could not be saved at call end.")
            except TimeoutError:
                logger.warning("Voice lead finalization exceeded its shutdown deadline.")
            except Exception as exc:
                logger.warning("Voice lead finalization failed (%s).", type(exc).__name__)

    ctx.add_shutdown_callback(finish)
    try:
        stt = make_stt(settings)
        resources.push_async_callback(_bounded_close, stt.aclose, "STT")
        tts = make_tts(settings)
        resources.push_async_callback(_bounded_close, tts.aclose, "TTS")
        session = AgentSession(
            vad=ctx.proc.userdata["vad"], stt=stt, tts=tts,
            turn_handling={
                "turn_detection": "vad",
                "interruption": {"enabled": True, "mode": "vad", "resume_false_interruption": False},
                "preemptive_generation": {"enabled": False},
            },
            conn_options=SessionConnectOptions(
                stt_conn_options=APIConnectOptions(timeout=8, max_retry=1),
                tts_conn_options=APIConnectOptions(timeout=8, max_retry=1),
                max_unrecoverable_errors=2,
            ),
        )
        resources.push_async_callback(_bounded_close, session.aclose, "session")

        @session.on("conversation_item_added")
        def on_item(event):
            log_conversation_item(event.item)

        @session.on("error")
        def on_error(event):
            logger.warning("Voice session component error (%s).", type(event.error).__name__)

        @session.on("close")
        def on_close(_event):
            if not finished:
                ctx.shutdown("voice session closed")

        async with asyncio.timeout(20):
            # AgentSession opens the JobContext's WebRTC room automatically.
            await session.start(
                room=ctx.room, agent=receptionist,
                room_options=room_io.RoomOptions(
                    text_input=False, video_input=False, close_on_disconnect=True,
                ),
                session_host=False,
                record=False,
            )
        if finished:
            return
        started = True
        session.say(GREETING, allow_interruptions=True)
    except asyncio.CancelledError:
        await finish()
        raise
    except Exception:
        await finish()
        raise RuntimeError("Voice room setup failed; verify room access and provider setup.") from None


def build_server(settings: VoiceSettings | None = None) -> AgentServer:
    credentials = {} if settings is None else {
        "ws_url": settings.livekit_url,
        "api_key": settings.livekit_api_key,
        "api_secret": settings.livekit_api_secret,
    }
    server = AgentServer(
        setup_fnc=prewarm, initialize_process_timeout=45, shutdown_process_timeout=40, **credentials,
    )
    server.rtc_session(agent_name=AGENT_NAME)(run_room)
    return server


def main() -> None:
    if any(arg in {"-h", "--help", "download-files"} for arg in sys.argv[1:]) or len(sys.argv) == 1:
        cli.run_app(build_server())
        return
    try:
        settings = read_voice_settings()
    except (VoiceConfigError, LLMConfigError) as exc:
        raise SystemExit(str(exc)) from None
    cli.run_app(build_server(settings))


if __name__ == "__main__":
    main()
