from __future__ import annotations
"""
Async Ollama client for Retep's QLoRA fine-tuned LLM.

Formats live Discord channel history identically to the training dataset
(training/prepare_dataset.py), optionally injects relevant historical lore
from core/rag.py, and calls Ollama's /api/chat endpoint with automatic
timeout handling so callers can gracefully fall back to Markov if needed.
"""

import logging
import re
from datetime import datetime, timezone
from typing import Sequence

import aiohttp

from core.config import Config

logger = logging.getLogger(__name__)

# Must match training/prepare_dataset.py and training/Modelfile
SYSTEM_PROMPT = (
    "You are Retep, a sarcastic, unfiltered friend in the deciduous tree Discord server. "
    "Reply naturally in the server's casual style: short, witty, lowercase when appropriate, "
    "and directly reactive to the chat context."
)

_RE_CUSTOM_EMOJI = re.compile(r"<a?:([A-Za-z0-9_]+):\d+>")
_RE_GIF_URL = re.compile(r"https?://\S*(tenor\.com|giphy\.com|klipy\.com|\.gif)\S*", re.IGNORECASE)
_RE_IMAGE_URL = re.compile(
    r"https?://\S*(cdn\.discordapp\.com|media\.discordapp\.net|imgur\.com|i\.redd\.it|\.(png|jpg|jpeg|webp))\S*",
    re.IGNORECASE,
)
_RE_URL = re.compile(r"https?://\S+", re.IGNORECASE)
_RE_SPEAKER_PREFIX = re.compile(r"^(?:retep|assistant)\s*:\s*", re.IGNORECASE)


def _clean_live_text(text: str, bot_user_id: int | None = None) -> str:
    """Clean a live Discord message's text to match training format."""
    if not text:
        return ""
    cleaned = text
    if bot_user_id is not None:
        cleaned = (
            cleaned
            .replace(f"<@{bot_user_id}>", "")
            .replace(f"<@!{bot_user_id}>", "")
        )
    cleaned = _RE_CUSTOM_EMOJI.sub(r":\1:", cleaned)
    cleaned = _RE_GIF_URL.sub("[gif]", cleaned)
    cleaned = _RE_IMAGE_URL.sub("[image]", cleaned)
    cleaned = _RE_URL.sub("[link]", cleaned)
    # Strip appended "message score: XX.XX" footer from Retep's own previous replies
    cleaned = re.sub(r"\n\nmessage score:\s*-?\d+(?:\.\d+)?\s*$", "", cleaned, flags=re.IGNORECASE)
    return cleaned.strip()


def format_discord_history(
    messages: Sequence[object],
    bot_user_id: int | None = None,
    burst_seconds: int = 90,
    max_chars: int = 2000,
) -> str:
    """
    Convert a chronological sequence of discord.Message objects into the exact
    multi-turn 'AuthorName: text' context string used during LoRA fine-tuning.
    Merges rapid consecutive bursts by the same author within burst_seconds.
    """
    turns: list[tuple[int, str, str, datetime | None]] = []

    for msg in messages:
        author = getattr(msg, "author", None)
        if author is None:
            continue
        author_id = getattr(author, "id", 0)
        is_bot = getattr(author, "bot", False)
        # Keep Retep's own recent replies in context (as "Retep"), skip other bots
        if is_bot and author_id != bot_user_id:
            continue

        raw_text = getattr(msg, "clean_content", None) or getattr(msg, "content", "")
        cleaned = _clean_live_text(raw_text, bot_user_id=bot_user_id)
        if not cleaned:
            continue

        author_name = Config.BOT_NAME if author_id == bot_user_id else getattr(author, "display_name", "Friend")
        created_at = getattr(msg, "created_at", None)
        if created_at is not None and created_at.tzinfo is None:
            created_at = created_at.replace(tzinfo=timezone.utc)

        if turns and turns[-1][0] == author_id:
            prev_ts = turns[-1][3]
            if prev_ts is not None and created_at is not None:
                delta = (created_at - prev_ts).total_seconds()
                if 0 <= delta <= burst_seconds and len(turns[-1][2]) + len(cleaned) + 1 <= 550:
                    turns[-1] = (author_id, author_name, f"{turns[-1][2]}\n{cleaned}", created_at)
                    continue

        turns.append((author_id, author_name, cleaned, created_at))

    lines = [f"{name}: {text}" for _, name, text, _ in turns]
    while len(lines) > 1 and sum(len(x) for x in lines) > max_chars:
        lines.pop(0)
    return "\n".join(lines)


def build_user_prompt(context_text: str, lore_snippets: Sequence[str] | None = None) -> str:
    """
    Build the user turn content. Placing retrieved RAG lore here (instead of mutating
    the system prompt) keeps the system prompt 100% static so llama-server / Ollama
    reuses its KV prefix cache in ~0 ms on every message.
    """
    if not lore_snippets:
        return context_text
    lore_block = "\n".join(f"- {snippet}" for snippet in lore_snippets)
    return (
        f"[Past server moments you recall (use only if naturally relevant):]\n"
        f"{lore_block}\n\n"
        f"{context_text}"
    )


def build_system_prompt(lore_snippets: Sequence[str] | None = None) -> str:
    """Keep system prompt static when called without lore; supports legacy callers."""
    if not lore_snippets:
        return SYSTEM_PROMPT
    lore_block = "\n".join(f"- {snippet}" for snippet in lore_snippets)
    return (
        f"{SYSTEM_PROMPT}\n\n"
        f"[Relevant past server moments you remember (use only if naturally funny/relevant):]\n"
        f"{lore_block}"
    )


def _clean_generated_reply(reply: str, hit_token_limit: bool = False) -> str:
    """Sanitize raw LLM output for Discord and trim incomplete trailing cutoffs."""
    text = reply.strip()
    # Strip accidental quotes wrapping the entire message
    if len(text) >= 2 and text[0] == text[-1] and text[0] in ('"', "'"):
        text = text[1:-1].strip()
    # Strip accidental speaker prefix ("Retep: ...")
    text = _RE_SPEAKER_PREFIX.sub("", text).strip()

    # If generation hit max_tokens mid-thought, trim back to the last clean line/sentence
    if hit_token_limit and text and text[-1] not in ".!?\"')":
        last_nl = text.rfind("\n")
        last_end = max(text.rfind(". "), text.rfind("! "), text.rfind("? "))
        cut = max(last_nl, last_end + 1 if last_end != -1 else -1)
        if cut >= 12:
            text = text[:cut].strip()

    return text[:1500]


async def generate_reply(
    context_text: str,
    lore_snippets: Sequence[str] | None = None,
    max_tokens: int = 110,
    temperature: float = 0.85,
) -> str | None:
    """
    Generate a response from the local Ollama or llama-server backend.
    Returns None if LLM_ENABLED is False, backend is unreachable, or generation fails,
    so callers can fall back cleanly to Markov.
    """
    if not Config.LLM_ENABLED:
        return None
    if not context_text or not context_text.strip():
        return None

    user_content = build_user_prompt(context_text, lore_snippets)

    if Config.LLM_API_STYLE == "openai":
        url = f"{Config.OLLAMA_URL}/v1/chat/completions"
        payload = {
            "model": Config.OLLAMA_MODEL,
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_content},
            ],
            "temperature": temperature,
            "top_p": 0.9,
            "min_p": 0.05,
            "repeat_penalty": 1.15,
            "max_tokens": max_tokens,
        }
    else:
        url = f"{Config.OLLAMA_URL}/api/chat"
        payload = {
            "model": Config.OLLAMA_MODEL,
            "stream": False,
            "keep_alive": "30m",
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_content},
            ],
            "options": {
                "temperature": temperature,
                "top_p": 0.9,
                "min_p": 0.05,
                "repeat_penalty": 1.15,
                "num_predict": max_tokens,
            },
        }

    timeout = aiohttp.ClientTimeout(total=Config.LLM_TIMEOUT)
    try:
        async with aiohttp.ClientSession(timeout=timeout) as session:
            async with session.post(url, json=payload) as resp:
                if resp.status != 200:
                    body = await resp.text()
                    logger.warning("LLM backend returned HTTP %d: %s", resp.status, body[:200])
                    return None
                data = await resp.json()
    except Exception as e:
        logger.warning("LLM request failed (%s) — falling back to Markov", e)
        return None

    hit_limit = False
    if Config.LLM_API_STYLE == "openai":
        choices = data.get("choices") or []
        raw_reply = ((choices[0].get("message") or {}).get("content", "")) if choices else ""
        hit_limit = bool(choices and choices[0].get("finish_reason") == "length")
    else:
        raw_reply = (data.get("message") or {}).get("content", "")
        hit_limit = data.get("done_reason") == "length"
    cleaned = _clean_generated_reply(raw_reply, hit_token_limit=hit_limit)
    if not cleaned:
        logger.warning("Ollama returned empty reply — falling back to Markov")
        return None
    return cleaned


async def check_health() -> bool:
    """Return True if the configured LLM backend (Ollama or llama-server) is reachable."""
    if not Config.LLM_ENABLED:
        return False
    timeout = aiohttp.ClientTimeout(total=3.0)
    try:
        async with aiohttp.ClientSession(timeout=timeout) as session:
            if Config.LLM_API_STYLE == "openai":
                async with session.get(f"{Config.OLLAMA_URL}/health") as resp:
                    return resp.status == 200
            async with session.get(f"{Config.OLLAMA_URL}/api/tags") as resp:
                if resp.status != 200:
                    return False
                data = await resp.json()
        models = [m.get("name", "") for m in data.get("models", [])]
        target = Config.OLLAMA_MODEL
        return any(m == target or m.startswith(f"{target}:") for m in models)
    except Exception:
        return False
