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
import time
from datetime import datetime, timezone
from typing import Sequence

import aiohttp

from core.config import Config

logger = logging.getLogger(__name__)
_http_session: aiohttp.ClientSession | None = None


async def _get_session() -> aiohttp.ClientSession:
    global _http_session
    if _http_session is None or _http_session.closed:
        _http_session = aiohttp.ClientSession()
    return _http_session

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
_RE_ASK_HEADER = re.compile(r"^\*\*(.+?)\s+asked:\*\*\s*(.+?)\n\n([\s\S]+)$")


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


def format_discord_messages(
    messages: Sequence[object],
    bot_user_id: int | None = None,
    extra_user_line: str | None = None,
    burst_seconds: int = 90,
    max_chars: int = 1200,
) -> list[dict[str, str]]:
    """
    Convert a chronological sequence of discord.Message objects into proper
    alternating multi-turn chat messages:
      - Human messages -> {"role": "user", "content": "Author: text\n..."}
      - Retep's own recent replies -> {"role": "assistant", "content": "text"}
      - Other bots -> skipped

    Merges rapid consecutive bursts by the same author within burst_seconds,
    splits Retep's /ask outputs back into (user question, assistant answer),
    and guarantees the returned list starts and ends on a "user" turn.
    """
    # Each raw entry: (role, author_id, author_name, text, created_at)
    entries: list[tuple[str, int, str, str, datetime | None]] = []

    for msg in messages:
        author = getattr(msg, "author", None)
        if author is None:
            continue
        author_id = getattr(author, "id", 0)
        is_bot = getattr(author, "bot", False)
        is_self = bot_user_id is not None and author_id == bot_user_id
        if is_bot and not is_self:
            continue

        raw_text = getattr(msg, "clean_content", None) or getattr(msg, "content", "")
        cleaned = _clean_live_text(raw_text, bot_user_id=bot_user_id)
        if not cleaned:
            continue

        created_at = getattr(msg, "created_at", None)
        if created_at is not None and created_at.tzinfo is None:
            created_at = created_at.replace(tzinfo=timezone.utc)

        if is_self:
            # Unpack /ask replies ("**User asked:** question\n\nanswer") into user + assistant turns
            ask_match = _RE_ASK_HEADER.match(cleaned)
            if ask_match:
                asker = ask_match.group(1).strip()
                question = ask_match.group(2).strip()
                answer = ask_match.group(3).strip()
                if question:
                    entries.append(("user", -1, asker, question, created_at))
                if answer:
                    entries.append(("assistant", author_id, Config.BOT_NAME, answer, created_at))
                continue

            # Merge consecutive Retep messages into one assistant turn
            if entries and entries[-1][0] == "assistant":
                prev_text = entries[-1][3]
                if len(prev_text) + len(cleaned) + 1 <= 550:
                    entries[-1] = ("assistant", author_id, Config.BOT_NAME, f"{prev_text}\n{cleaned}", created_at)
                    continue
            entries.append(("assistant", author_id, Config.BOT_NAME, cleaned, created_at))
            continue

        author_name = getattr(author, "display_name", "Friend")
        if entries and entries[-1][0] == "user" and entries[-1][1] == author_id:
            prev_ts = entries[-1][4]
            if prev_ts is not None and created_at is not None:
                delta = (created_at - prev_ts).total_seconds()
                if 0 <= delta <= burst_seconds and len(entries[-1][3]) + len(cleaned) + 1 <= 550:
                    entries[-1] = ("user", author_id, author_name, f"{entries[-1][3]}\n{cleaned}", created_at)
                    continue

        entries.append(("user", author_id, author_name, cleaned, created_at))

    # Collapse consecutive same-role entries into clean alternating user / assistant messages
    chat_messages: list[dict[str, str]] = []
    for role, _, author_name, text, _ in entries:
        content = text if role == "assistant" else f"{author_name}: {text}"
        if chat_messages and chat_messages[-1]["role"] == role:
            chat_messages[-1]["content"] = f"{chat_messages[-1]['content']}\n{content}"
        else:
            chat_messages.append({"role": role, "content": content})

    if extra_user_line and extra_user_line.strip():
        extra = extra_user_line.strip()
        if chat_messages and chat_messages[-1]["role"] == "user":
            chat_messages[-1]["content"] = f"{chat_messages[-1]['content']}\n{extra}"
        else:
            chat_messages.append({"role": "user", "content": extra})

    # Ensure conversation starts and ends on a "user" turn for Llama chat templates
    while chat_messages and chat_messages[0]["role"] != "user":
        chat_messages.pop(0)
    while chat_messages and chat_messages[-1]["role"] != "user":
        chat_messages.pop()

    # Enforce character budget from oldest turns while keeping at least the final user turn
    while len(chat_messages) > 1 and sum(len(m["content"]) for m in chat_messages) > max_chars:
        chat_messages.pop(0)
        while len(chat_messages) > 1 and chat_messages[0]["role"] != "user":
            chat_messages.pop(0)

    return chat_messages


def format_discord_history(
    messages: Sequence[object],
    bot_user_id: int | None = None,
    burst_seconds: int = 90,
    max_chars: int = 2000,
) -> str:
    """
    Convert a chronological sequence of discord.Message objects into a flat
    'AuthorName: text' string (retained for compatibility and RAG query extraction).
    """
    chat_messages = format_discord_messages(
        messages,
        bot_user_id=bot_user_id,
        burst_seconds=burst_seconds,
        max_chars=max_chars,
    )
    lines: list[str] = []
    for msg in chat_messages:
        if msg["role"] == "assistant":
            lines.append(f"{Config.BOT_NAME}: {msg['content']}")
        else:
            lines.append(msg["content"])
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


def build_chat_messages(
    context: str | Sequence[dict[str, str]],
    lore_snippets: Sequence[str] | None = None,
) -> list[dict[str, str]]:
    """
    Build the full messages array [system, user, assistant, ..., user] with
    SYSTEM_PROMPT kept 100% static for KV prefix caching and optional RAG lore
    attached to the final user turn.
    """
    if isinstance(context, str):
        if not context.strip():
            return []
        turns = [{"role": "user", "content": context}]
    else:
        turns = [
            {"role": m["role"], "content": m["content"]}
            for m in context
            if m.get("content") and m["content"].strip()
        ]
        while turns and turns[0]["role"] != "user":
            turns.pop(0)
        while turns and turns[-1]["role"] != "user":
            turns.pop()
        if not turns:
            return []

    turns[-1]["content"] = build_user_prompt(turns[-1]["content"], lore_snippets)
    return [{"role": "system", "content": SYSTEM_PROMPT}, *turns]


async def generate_reply(
    context_text: str | Sequence[dict[str, str]],
    lore_snippets: Sequence[str] | None = None,
    max_tokens: int = 110,
    temperature: float = 0.85,
) -> str | None:
    """
    Generate a response from the local Ollama or llama-server backend.
    Accepts either a plain context string or a multi-turn list of {role, content}
    messages from format_discord_messages().
    Returns None if LLM_ENABLED is False, backend is unreachable, or generation fails,
    so callers can fall back cleanly to Markov.
    """
    if not Config.LLM_ENABLED:
        return None
    messages_payload = build_chat_messages(context_text, lore_snippets)
    if not messages_payload:
        return None

    if Config.LLM_API_STYLE == "openai":
        url = f"{Config.OLLAMA_URL}/v1/chat/completions"
        payload = {
            "model": Config.OLLAMA_MODEL,
            "messages": messages_payload,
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
            "messages": messages_payload,
            "options": {
                "temperature": temperature,
                "top_p": 0.9,
                "min_p": 0.05,
                "repeat_penalty": 1.15,
                "num_predict": max_tokens,
            },
        }

    timeout = aiohttp.ClientTimeout(total=Config.LLM_TIMEOUT)
    t0 = time.perf_counter()
    try:
        session = await _get_session()
        async with session.post(url, json=payload, timeout=timeout) as resp:
            if resp.status != 200:
                body = await resp.text()
                logger.warning("LLM backend returned HTTP %d: %s", resp.status, body[:200])
                return None
            data = await resp.json()
    except Exception as e:
        logger.warning("LLM request failed (%s) — falling back to Markov", e)
        return None
    elapsed = time.perf_counter() - t0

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
    logger.info("LLM replied in %.2fs (%d chars)", elapsed, len(cleaned))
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
