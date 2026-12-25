from __future__ import annotations
"""
Context-aware reaction GIF retriever for Retep.

Indexes every Tenor / Giphy / .gif URL from the guild's chat history along with:
  1. The human-readable URL slug (e.g. "spongebob my eyes eye burn fire")
  2. Any accompanying caption + the 1-2 messages posted right before it in chat
     (within 3 minutes), capturing the exact vibe that prompted the GIF.

Reuses the all-MiniLM-L6-v2 embedder (sharing with core/score.py when loaded)
and caches float16 vectors in rag_index/gifs_<guild_id>.npz for <5ms retrieval.
"""

import asyncio
import json
import logging
import random
import re
import sqlite3
import threading
import time
from collections import deque
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlparse

import numpy as np

from core.config import Config

logger = logging.getLogger(__name__)

_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
_embedder = None
_embedder_lock = threading.Lock()


def _get_embedder():
    """Reuse MiniLM from core.score if already loaded, otherwise load once on CPU."""
    global _embedder
    with _embedder_lock:
        if _embedder is not None:
            return _embedder
        try:
            from core import score as score_mod
            if getattr(score_mod, "_scorer", None) is not None:
                _embedder = score_mod._scorer.get_model()
                return _embedder
        except Exception:
            pass
        from sentence_transformers import SentenceTransformer
        try:
            _embedder = SentenceTransformer(_MODEL_NAME, device="cpu", local_files_only=True)
        except Exception:
            _embedder = SentenceTransformer(_MODEL_NAME, device="cpu")
        return _embedder

_RE_GIF_URL = re.compile(
    r"https?://\S*(?:tenor\.com|giphy\.com|\.gif)\S*",
    re.IGNORECASE,
)
_RE_TRAILING_PUNCT = re.compile(r"[.,!?;:)\]>'\"]+$")
_RE_TENOR_ID_SUFFIX = re.compile(r"(?:-gif)?-\d{4,}$", re.IGNORECASE)
_RE_GIPHY_ID_SUFFIX = re.compile(r"-[A-Za-z0-9]{10,}$")
_RE_NON_ALNUM = re.compile(r"[^a-zA-Z0-9\s]+")
_RE_URL_ANY = re.compile(r"https?://\S+", re.IGNORECASE)
_RE_MENTION = re.compile(r"<@!?\d+>")
_RE_CUSTOM_EMOJI = re.compile(r"<a?:([A-Za-z0-9_]+):\d+>")

_index_lock = threading.Lock()
_cache: dict[int, tuple[np.ndarray, list[dict]]] = {}
_recent_urls: dict[int, deque[str]] = {}


def extract_gif_url(content: str) -> str | None:
    """Extract a clean Tenor/Giphy/.gif URL from a message, stripping Markov trailing periods."""
    if not content:
        return None
    m = _RE_GIF_URL.search(content)
    if not m:
        return None
    url = _RE_TRAILING_PUNCT.sub("", m.group(0))
    return url if url.startswith("http") else None


def slug_to_description(url: str) -> str:
    """Turn a Tenor/Giphy/.gif URL slug into human-readable keywords."""
    try:
        parsed = urlparse(url)
    except Exception:
        return ""
    path = parsed.path.strip("/")
    if not path:
        return ""
    segment = path.split("/")[-1]
    if segment.lower().endswith(".gif"):
        segment = segment[:-4]

    host = (parsed.netloc or "").lower()
    if "tenor.com" in host:
        segment = _RE_TENOR_ID_SUFFIX.sub("", segment)
    elif "giphy.com" in host:
        segment = _RE_GIPHY_ID_SUFFIX.sub("", segment)

    words = _RE_NON_ALNUM.sub(" ", segment).strip()
    # Drop pure hex/numeric hash slugs that carry no semantic meaning
    tokens = [w for w in words.split() if len(w) > 1 and not w.isdigit()]
    if len(tokens) == 1 and len(tokens[0]) >= 14:
        return ""
    return " ".join(tokens)


def _clean_context_snippet(text: str) -> str:
    s = _RE_URL_ANY.sub("", text)
    s = _RE_MENTION.sub("", s)
    s = _RE_CUSTOM_EMOJI.sub(r"\1", s)
    s = s.strip().rstrip(".")
    return re.sub(r"\s+", " ", s)[:140]


def _parse_ts(ts: str) -> float:
    try:
        s = ts.strip()
        if s.endswith("Z"):
            s = s[:-1] + "+00:00"
        dt = datetime.fromisoformat(s)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.timestamp()
    except Exception:
        return 0.0


def _index_paths(guild_id: int, index_dir: Path | None = None) -> tuple[Path, Path]:
    base = index_dir or Path(Config.GIF_INDEX_DIR)
    return base / f"gifs_{guild_id}.npz", base / f"gifs_{guild_id}.json"


def _extract_guild_gifs(db_path: str, guild_id: int) -> list[dict]:
    """
    Scan messages for a guild and build deduplicated GIF entries with:
      {"url": ..., "desc": "<slug keywords> | <triggering chat context>"}
    """
    conn = sqlite3.connect(db_path)
    cur = conn.cursor()
    cur.execute(
        """SELECT channel_id, content, timestamp
           FROM messages
           WHERE guild_id = ?
           ORDER BY channel_id ASC, timestamp ASC""",
        (guild_id,),
    )

    by_url: dict[str, dict] = {}
    recent_by_chan: dict[int, deque[tuple[float, str]]] = {}

    for channel_id, content, ts in cur:
        if not content:
            continue
        t = _parse_ts(ts)
        buf = recent_by_chan.setdefault(channel_id, deque(maxlen=2))

        url = extract_gif_url(content)
        if url:
            slug = slug_to_description(url)
            caption = _clean_context_snippet(content)
            # Gather up to 2 recent text messages in the same channel within 3 minutes
            ctx_parts = [txt for prev_t, txt in buf if abs(t - prev_t) <= 180 and txt]
            if caption:
                ctx_parts.append(caption)

            entry = by_url.get(url)
            if entry is None:
                entry = {"url": url, "slug": slug, "contexts": []}
                by_url[url] = entry
            if ctx_parts and len(entry["contexts"]) < 3:
                entry["contexts"].append(" / ".join(ctx_parts))
        else:
            cleaned = _clean_context_snippet(content)
            if cleaned and len(cleaned) >= 3:
                buf.append((t, cleaned))

    conn.close()

    items: list[dict] = []
    for entry in by_url.values():
        slug = entry["slug"]
        ctx = " | ".join(entry["contexts"][:2])
        # Repeat slug slightly so visual meaning leads, supported by historical chat context
        parts = []
        if slug:
            parts.append(slug)
        if ctx:
            parts.append(ctx)
        desc = " — ".join(parts).strip()
        if len(desc) < 4:
            continue
        items.append({"url": entry["url"], "slug": slug, "desc": desc[:320]})

    return items


def _build_index_sync(
    guild_id: int,
    db_path: str | None = None,
    index_dir: Path | None = None,
) -> int:
    db = db_path or Config.DB_PATH
    npz_path, meta_path = _index_paths(guild_id, index_dir)
    npz_path.parent.mkdir(parents=True, exist_ok=True)

    items = _extract_guild_gifs(db, guild_id)
    if not items:
        return 0

    embedder = _get_embedder()
    texts = [it["desc"] for it in items]
    vecs = embedder.encode(
        texts,
        batch_size=64,
        normalize_embeddings=True,
        show_progress_bar=False,
    ).astype(np.float16)

    with _index_lock:
        np.savez_compressed(npz_path, embeddings=vecs)
        meta_path.write_text(
            json.dumps({"built_at": time.time(), "items": items}, ensure_ascii=False),
            encoding="utf-8",
        )
        _cache[guild_id] = (vecs, items)

    logger.info(
        "GIF index built for guild %d: %d unique relevant GIFs (%.2f MB in RAM)",
        guild_id, len(items), vecs.nbytes / (1024 * 1024),
    )
    return len(items)


def _load_guild_gif_index(
    guild_id: int,
    index_dir: Path | None = None,
) -> tuple[np.ndarray, list[dict]] | None:
    with _index_lock:
        if guild_id in _cache:
            return _cache[guild_id]

    npz_path, meta_path = _index_paths(guild_id, index_dir)
    if not (npz_path.exists() and meta_path.exists()):
        # Auto-build once if missing
        count = _build_index_sync(guild_id, index_dir=index_dir)
        if count == 0:
            return None
        with _index_lock:
            return _cache.get(guild_id)

    try:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        items = meta.get("items", [])
        with np.load(npz_path) as data:
            vecs = data["embeddings"]
        if len(vecs) != len(items) or not items:
            return None
        with _index_lock:
            _cache[guild_id] = (vecs, items)
        return vecs, items
    except Exception as e:
        logger.warning("Could not load GIF index for guild %d: %s", guild_id, e)
        return None


def _pick_relevant_gif_sync(
    guild_id: int,
    query_text: str,
    min_score: float = 0.38,
    top_k: int = 4,
    index_dir: Path | None = None,
) -> tuple[str, float, str] | None:
    """Return (url, score, slug) for a relevant reaction GIF, or None if nothing matches well."""
    cleaned_q = _clean_context_snippet(query_text)
    if len(cleaned_q) < 4:
        return None

    loaded = _load_guild_gif_index(guild_id, index_dir=index_dir)
    if loaded is None:
        return None
    vecs, items = loaded

    embedder = _get_embedder()
    q_vec = embedder.encode([cleaned_q], normalize_embeddings=True, show_progress_bar=False)[0].astype(np.float32)
    scores = vecs.astype(np.float32) @ q_vec

    k = min(top_k + 6, len(scores))
    top_idx = np.argpartition(scores, -k)[-k:]
    top_idx = top_idx[np.argsort(scores[top_idx])[::-1]]

    recent = _recent_urls.setdefault(guild_id, deque(maxlen=25))
    candidates: list[tuple[str, float, str]] = []
    for idx in top_idx:
        sc = float(scores[int(idx)])
        if sc < min_score:
            break
        it = items[int(idx)]
        if it["url"] in recent:
            continue
        candidates.append((it["url"], sc, it.get("slug", "")))
        if len(candidates) >= top_k:
            break

    if not candidates:
        return None

    # Weighted random pick among top relevant matches so it stays fresh & funny
    weights = [max(0.01, (c[1] - min_score + 0.05) ** 2) for c in candidates]
    chosen = random.choices(candidates, weights=weights, k=1)[0]
    recent.append(chosen[0])
    return chosen


async def rebuild_index(guild_id: int, db_path: str | None = None) -> int:
    """Rebuild the semantic GIF index for a guild (called on midnight sync)."""
    try:
        return await asyncio.to_thread(_build_index_sync, guild_id, db_path)
    except Exception:
        logger.exception("Failed to build GIF index for guild %d", guild_id)
        return 0


async def warmup(guild_ids: list[int]) -> None:
    """Pre-load or build guild GIF indices at startup."""
    for gid in guild_ids:
        try:
            await asyncio.to_thread(_load_guild_gif_index, gid)
        except Exception as e:
            logger.warning("GIF warmup failed for guild %d: %s", gid, e)


async def find_relevant_gif(
    guild_id: int,
    query_text: str,
    min_score: float = 0.38,
) -> tuple[str, float, str] | None:
    """Async lookup for a context-relevant GIF. Returns (url, score, slug) or None."""
    try:
        return await asyncio.to_thread(_pick_relevant_gif_sync, guild_id, query_text, min_score)
    except Exception:
        logger.exception("Relevant GIF search failed for guild %d", guild_id)
        return None
