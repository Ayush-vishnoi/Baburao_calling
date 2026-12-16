"""Numeric-only worker-side voice timings. Never log prompts or transcripts."""

import logging
from math import isfinite

from livekit.agents.llm import ChatMessage

from app.agent.graph import VoiceTiming

logger = logging.getLogger(__name__)


def _log(stage: str, seconds: dict[str, float | None]) -> None:
    fields = {
        name: round(value * 1_000, 1)
        for name, value in seconds.items()
        if value is not None and isfinite(value) and value >= 0
    }
    if fields:
        logger.info("voice_latency %s %s", stage, " ".join(f"{k}_ms={v}" for k, v in fields.items()))


def log_model(timing: VoiceTiming) -> None:
    _log("model", {
        "llm_first_text": timing["first_text_seconds"],
        "llm_full_response": timing["generation_seconds"],
        "speech_buffer_after_first_text": timing["buffer_after_first_text_seconds"],
    })


def log_conversation_item(item: object) -> None:
    if not isinstance(item, ChatMessage):
        return
    metrics = item.metrics
    if item.role == "user":
        _log("input", {
            "end_of_turn": metrics.get("end_of_turn_delay"),
            "stt_final_after_speech": metrics.get("transcription_delay"),
        })
    elif item.role == "assistant":
        _log("output", {
            "tts_first_audio": metrics.get("tts_node_ttfb"),
            "speech_end_to_worker_playout": metrics.get("e2e_latency"),
        })
