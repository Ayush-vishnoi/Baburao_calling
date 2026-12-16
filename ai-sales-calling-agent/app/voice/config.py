"""Validate the worker's credentials and pinned Sarvam model configuration."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from urllib.parse import urlsplit

from livekit.plugins.sarvam.models import BULBUL_V4_FLASH_SPEAKERS

from app.agent.llm import ensure_config, load_config

STT_MODEL = "saaras:v4"
TTS_MODEL = "bulbul:v4-flash"
DEFAULT_SPEAKER = "simran_enhi_customer"
AGENT_NAME = "codenstack-receptionist"


class VoiceConfigError(ValueError):
    """Local configuration failure; never contains input values."""


@dataclass(frozen=True)
class VoiceSettings:
    livekit_url: str = field(repr=False)
    livekit_api_key: str = field(repr=False)
    livekit_api_secret: str = field(repr=False)
    sarvam_api_key: str = field(repr=False)
    stt_model: str
    tts_model: str
    tts_speaker: str


def read_voice_settings() -> VoiceSettings:
    load_config()
    names = ("LIVEKIT_URL", "LIVEKIT_API_KEY", "LIVEKIT_API_SECRET", "SARVAM_API_KEY")
    values = [os.getenv(name, "").strip() for name in names]
    missing = [name for name, value in zip(names, values) if not value]
    if missing:
        raise VoiceConfigError(f"Missing voice configuration: {', '.join(missing)}.")
    try:
        url = urlsplit(values[0])
        valid_url = (
            url.scheme in {"ws", "wss"} and url.hostname
            and url.username is None and url.password is None
            and not url.query and not url.fragment
        )
        _ = url.port
    except ValueError:
        valid_url = False
    if not valid_url:
        raise VoiceConfigError("LIVEKIT_URL must be a ws:// or wss:// URL without credentials.")

    stt_model = os.getenv("SARVAM_STT_MODEL", STT_MODEL).strip()
    tts_model = os.getenv("SARVAM_TTS_MODEL", TTS_MODEL).strip()
    if stt_model != STT_MODEL:
        raise VoiceConfigError(f"SARVAM_STT_MODEL must be {STT_MODEL}.")
    if tts_model != TTS_MODEL:
        raise VoiceConfigError(f"SARVAM_TTS_MODEL must be {TTS_MODEL}.")
    speaker = os.getenv("SARVAM_TTS_SPEAKER", DEFAULT_SPEAKER).strip()
    if speaker not in BULBUL_V4_FLASH_SPEAKERS:
        raise VoiceConfigError("SARVAM_TTS_SPEAKER must be a supported Bulbul V4 Flash persona.")
    ensure_config()
    return VoiceSettings(*values, stt_model, tts_model, speaker)
