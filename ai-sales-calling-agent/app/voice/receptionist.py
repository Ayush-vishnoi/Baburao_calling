"""Bridge confirmed LiveKit turns to the session's approved speech channel."""

from __future__ import annotations

import asyncio
import logging
from contextlib import aclosing
from uuid import uuid4

from livekit.agents import Agent, llm
from livekit.agents.types import APIConnectOptions, DEFAULT_API_CONNECT_OPTIONS

from app.agent.session import VoiceSession
from app.voice.latency import log_model

GREETING = "Hello! Welcome to Codenstack. I'm your AI business assistant. How can I help you today?"
PROVIDER_FALLBACK = "Sorry, I couldn't respond just now. Could you try again?"
logger = logging.getLogger(__name__)


class SessionLLM(llm.LLM):
    """An SDK-native LLM whose only output is an approved VoiceSession reply."""

    def __init__(self, dialogue: VoiceSession, turn_timeout: float) -> None:
        super().__init__()
        self.dialogue = dialogue
        self.turn_timeout = turn_timeout

    @property
    def provider(self) -> str:
        return "codenstack"

    @property
    def model(self) -> str:
        return "session-bridge"

    def chat(
        self, *, chat_ctx: llm.ChatContext, tools: list[llm.Tool] | None = None,
        conn_options: APIConnectOptions = DEFAULT_API_CONNECT_OPTIONS, **kwargs,
    ) -> llm.LLMStream:
        return _SessionStream(
            self, chat_ctx=chat_ctx, tools=[], conn_options=conn_options,
            dialogue=self.dialogue, turn_timeout=self.turn_timeout,
        )


class _SessionStream(llm.LLMStream):
    def __init__(self, model: SessionLLM, *, dialogue: VoiceSession, turn_timeout: float, **kwargs) -> None:
        self._dialogue = dialogue
        self._turn_timeout = turn_timeout
        super().__init__(model, **kwargs)

    async def _run(self) -> None:
        # The SDK may append a temporary assistant placeholder. Select only
        # the latest caller text, never mirror SDK/graph/tool metadata to speech.
        caller = next((msg for msg in reversed(self._chat_ctx.messages()) if msg.role == "user"), None)
        if caller is None or not caller.text_content or not caller.text_content.strip():
            return
        try:
            async with asyncio.timeout(self._turn_timeout):
                async with aclosing(self._dialogue.stream_reply(caller.text_content)) as replies:
                    approved = await anext(replies, None)
        except TimeoutError:
            logger.warning("Voice dialogue deadline exceeded.")
            approved = PROVIDER_FALLBACK
        except Exception as exc:
            logger.warning("Voice dialogue failed (%s).", type(exc).__name__)
            approved = PROVIDER_FALLBACK
        if approved:
            self._event_ch.send_nowait(llm.ChatChunk(
                id=str(uuid4()), delta=llm.ChoiceDelta(role="assistant", content=approved),
            ))


class Receptionist(Agent):
    def __init__(self, *, turn_timeout: float = 20.0) -> None:
        self.dialogue = VoiceSession(on_timing=log_model)
        super().__init__(
            instructions="Codenstack business receptionist. Use the private dialogue bridge.",
            llm=SessionLLM(self.dialogue, turn_timeout),
        )
