"""Session-scoped dialogue and private finalization for the voice worker."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator, Callable

from langchain_core.messages import HumanMessage

from app.agent.graph import SalesState, VoiceTiming, agent, initial_state


class VoiceSession:
    """Create one instance per voice conversation, on a single event loop."""

    def __init__(self, *, on_timing: Callable[[VoiceTiming], None] | None = None) -> None:
        self._state = initial_state()
        self._lock = asyncio.Lock()
        self._on_timing = on_timing

    @property
    def conversation_id(self) -> str:
        return self._state["conversation_id"]

    @property
    def has_dialogue(self) -> bool:
        return bool(self._state["messages"])

    async def stream_reply(self, transcript: str) -> AsyncIterator[str]:
        """Yield only the approved reply, once the complete turn is checked."""
        text = transcript.strip()
        if not text:
            return
        async with self._lock:
            turn: SalesState = {
                **self._state,
                "messages": [*self._state["messages"], HumanMessage(content=text)],
                "spoken_reply": None,
            }
            self._state = await agent.ainvoke(turn)
            reply = self._state.get("spoken_reply")
            timing = self._state.get("voice_timing")
        if timing is not None and self._on_timing is not None:
            self._on_timing(timing)
        if reply:
            yield reply

    async def finalize(self) -> bool:
        """Run private qualification and persistence; return only save success."""
        async with self._lock:
            self._state = await agent.ainvoke({**self._state, "finalize_lead": True})
            return self._state.get("save_status") == "saved"
