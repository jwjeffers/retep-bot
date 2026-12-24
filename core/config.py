from __future__ import annotations
"""Configuration loader for Retep bot."""

import os
from dotenv import load_dotenv

load_dotenv()


def _env_bool(name: str, default: bool = False) -> bool:
    val = os.getenv(name)
    if val is None:
        return default
    return val.strip().lower() in ("1", "true", "yes", "on")


class Config:
    """Centralized configuration from environment variables."""

    # Discord
    DISCORD_TOKEN: str = os.getenv("DISCORD_TOKEN", "")
    BOT_NAME: str = os.getenv("BOT_NAME", "Retep")

    # Scheduling
    MESSAGES_PER_DAY: int = int(os.getenv("MESSAGES_PER_DAY", "1"))
    ACTIVE_HOURS_START: int = int(os.getenv("ACTIVE_HOURS_START", "10"))
    ACTIVE_HOURS_END: int = int(os.getenv("ACTIVE_HOURS_END", "23"))

    # History
    HISTORY_DEPTH: int = int(os.getenv("HISTORY_DEPTH", "10000"))

    # Database
    DB_PATH: str = os.getenv("DB_PATH", "retep.db")

    # Local LLM (Ollama or llama-server with QLoRA fine-tuned GGUF)
    LLM_ENABLED: bool = _env_bool("LLM_ENABLED", False)
    LLM_API_STYLE: str = os.getenv("LLM_API_STYLE", "ollama").strip().lower()  # "ollama" or "openai" (llama-server)
    OLLAMA_URL: str = os.getenv("OLLAMA_URL", "http://127.0.0.1:11434").rstrip("/")
    OLLAMA_MODEL: str = os.getenv("OLLAMA_MODEL", "retep")
    LLM_TIMEOUT: float = float(os.getenv("LLM_TIMEOUT", "30.0"))
    LLM_CONTEXT_MESSAGES: int = int(os.getenv("LLM_CONTEXT_MESSAGES", "10"))

    # Optional Lore RAG (midnight-synced vector memory over chat history)
    RAG_ENABLED: bool = _env_bool("RAG_ENABLED", False)
    RAG_INDEX_DIR: str = os.getenv("RAG_INDEX_DIR", "rag_index")
    RAG_TOP_K: int = int(os.getenv("RAG_TOP_K", "3"))
    RAG_MIN_SCORE: float = float(os.getenv("RAG_MIN_SCORE", "0.42"))

    # Voice Channel Text-to-Speech (edge-tts) & Voice-Activated Listening (faster-whisper)
    TTS_ENABLED: bool = _env_bool("TTS_ENABLED", False)
    TTS_VOICE: str = os.getenv("TTS_VOICE", "en-US-AndrewNeural")
    TTS_IDLE_TIMEOUT: int = int(os.getenv("TTS_IDLE_TIMEOUT", "300"))
    VOICE_LISTEN_ENABLED: bool = _env_bool("VOICE_LISTEN_ENABLED", False)
    VOICE_COOLDOWN_SECONDS: int = int(os.getenv("VOICE_COOLDOWN_SECONDS", "20"))
    STT_MODEL: str = os.getenv("STT_MODEL", "tiny.en")

    @classmethod
    def validate(cls) -> list[str]:
        """Return a list of missing required config keys."""
        errors = []
        if not cls.DISCORD_TOKEN:
            errors.append("DISCORD_TOKEN is not set")
        if cls.ACTIVE_HOURS_START >= cls.ACTIVE_HOURS_END:
            errors.append("ACTIVE_HOURS_START must be before ACTIVE_HOURS_END")
        return errors
