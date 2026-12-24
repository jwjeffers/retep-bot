from __future__ import annotations
"""
Lightweight midnight-synced RAG memory for Retep.

Chunks historical Discord conversations from retep.db into compact 3–6 turn
lore snippets, embeds them with sentence-transformers/all-MiniLM-L6-v2,
and stores float16 normalized vectors on disk for <5ms cosine retrieval.
"""

import asyncio
import json
import logging
import re
import sqlite3
import threading
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from core.config import Config
from core import database

logger = logging.getLogger(__name__)

_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
_embedder = None
_embedder_lock = threading.Lock()
_index_lock = threading.Lock()
_cache: dict[int, tuple[np.ndarray, list[dict]]] = {}

_RE_URL = re.compile(r"https?://\S+", re.IGNORECASE)
_RE_CUSTOM_EMOJI = re.compile(r"<a?:([A-Za-z0-9_]+):\d+>")
_RE_USER_MENTION = re.compile(r"<@!?(\d+)>")
_RE_COMMAND = re.compile(r"^[!?.$/\\][A-Za-z]{1,20}(?:\s|$)")


def _get_embedder():
    """Load the MiniLM embedding model once on CPU (offline cache first to skip HF HTTP checks)."""
    global _embedder
    with _embedder_lock:
        if _embedder is not None:
            return _embedder
        from sentence_transformers import SentenceTransformer
        try:
            _embedder = SentenceTransformer(_MODEL_NAME, device="cpu", local_files_only=True)
        except Exception:
            _embedder = SentenceTransformer(_MODEL_NAME, device="cpu")
        return _embedder


def _warmup_sync(guild_ids: list[int]) -> None:
    """Pre-load the MiniLM model and guild RAG indices into RAM at startup."""
    _get_embedder()
    for gid in guild_ids:
        _load_guild_index(gid)


async def warmup(guild_ids: list[int]) -> None:
    """Async startup warmup so the very first Discord mention has ~30ms RAG instead of ~7s."""
    if not Config.RAG_ENABLED:
        return
    try:
        await asyncio.to_thread(_warmup_sync, guild_ids)
        logger.info("RAG embedder & indices pre-warmed for %d guild(s)", len(guild_ids))
    except Exception as e:
        logger.warning("RAG warmup failed: %s", e)


def _index_paths(guild_id: int, index_dir: Path | None = None) -> tuple[Path, Path]:
    base = index_dir or Path(Config.RAG_INDEX_DIR)
    return base / f"guild_{guild_id}.npz", base / f"guild_{guild_id}.json"


def _parse_ts(ts: str) -> datetime:
    s = ts.strip()
    if s.endswith("Z"):
        s = s[:-1] + "+00:00"
    dt = datetime.fromisoformat(s)
    return dt.replace(tzinfo=timezone.utc) if dt.tzinfo is None else dt.astimezone(timezone.utc)


def _clean_snippet_line(text: str, author_map: dict[int, str]) -> str | None:
    if not text:
        return None
    t = text.strip()
    if not t or _RE_COMMAND.match(t) or database.is_krillion_message(t):
        return None
    if t.endswith(".") and not t.endswith(".."):
        t = t[:-1].strip()
    if not _RE_URL.sub("", t).strip(" .,!?-:"):
        return None
    t = _RE_URL.sub("[link]", t)
    t = _RE_CUSTOM_EMOJI.sub(r":\1:", t)
    t = _RE_USER_MENTION.sub(lambda m: f"@{author_map.get(int(m.group(1)), 'someone')}", t)
    t = " ".join(t.split())
    if len(t) < 3 or len(t) > 350:
        return None
    return t


def _extract_new_chunks(
    db_path: str,
    guild_id: int,
    since_ts: str | None = None,
    chunk_turns: int = 5,
    gap_minutes: int = 15,
) -> tuple[list[dict], str | None]:
    """Read new messages for guild_id and group them into compact lore chunks."""
    conn = sqlite3.connect(db_path)
    cur = conn.cursor()

    # Build author_id -> latest name lookup
    author_map: dict[int, str] = {}
    for uid, name in cur.execute(
        "SELECT author_id, author_name FROM messages WHERE guild_id = ? ORDER BY timestamp ASC",
        (guild_id,),
    ):
        if name:
            author_map[uid] = name.strip()

    if since_ts:
        rows = cur.execute(
            """SELECT channel_id, author_id, content, timestamp
               FROM messages
               WHERE guild_id = ? AND timestamp > ?
               ORDER BY channel_id ASC, timestamp ASC, id ASC""",
            (guild_id, since_ts),
        ).fetchall()
    else:
        rows = cur.execute(
            """SELECT channel_id, author_id, content, timestamp
               FROM messages
               WHERE guild_id = ?
               ORDER BY channel_id ASC, timestamp ASC, id ASC""",
            (guild_id,),
        ).fetchall()
    conn.close()

    if not rows:
        return [], since_ts

    max_ts = since_ts
    chunks: list[dict] = []
    buf: list[tuple[str, str, datetime]] = []
    last_ch: int | None = None
    last_dt: datetime | None = None

    def _flush() -> None:
        if len(buf) < 2:
            buf.clear()
            return
        date_str = buf[0][2].strftime("%Y-%m-%d")
        text = " | ".join(f"{author}: {msg}" for author, msg, _ in buf)
        if 30 <= len(text) <= 750:
            chunks.append({"date": date_str, "text": f"({date_str}) {text}"})
        buf.clear()

    for ch_id, author_id, content, ts_str in rows:
        if max_ts is None or ts_str > max_ts:
            max_ts = ts_str

        cleaned = _clean_snippet_line(content, author_map)
        if cleaned is None:
            continue
        try:
            dt = _parse_ts(ts_str)
        except Exception:
            continue

        if last_ch != ch_id or (last_dt is not None and (dt - last_dt).total_seconds() > gap_minutes * 60):
            _flush()
        last_ch = ch_id
        last_dt = dt

        author_name = author_map.get(author_id, "Friend")
        buf.append((author_name, cleaned, dt))
        if len(buf) >= chunk_turns:
            _flush()

    _flush()
    return chunks, max_ts


def _update_index_sync(
    guild_id: int,
    db_path: str | None = None,
    index_dir: Path | None = None,
) -> int:
    """Synchronously build or incrementally update a guild's RAG vector index."""
    npz_path, meta_path = _index_paths(guild_id, index_dir)
    npz_path.parent.mkdir(parents=True, exist_ok=True)

    existing_chunks: list[dict] = []
    existing_vecs: np.ndarray | None = None
    last_ts: str | None = None

    if meta_path.exists() and npz_path.exists():
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            existing_chunks = meta.get("chunks", [])
            last_ts = meta.get("last_timestamp")
            with np.load(npz_path) as data:
                existing_vecs = data["embeddings"]
        except Exception as e:
            logger.warning("Corrupt RAG index for guild %d (%s), rebuilding...", guild_id, e)
            existing_chunks = []
            existing_vecs = None
            last_ts = None

    new_chunks, new_max_ts = _extract_new_chunks(db_path or database.DB_PATH, guild_id, since_ts=last_ts)
    if not new_chunks:
        return 0

    embedder = _get_embedder()
    texts = [c["text"] for c in new_chunks]
    new_vecs = embedder.encode(
        texts,
        batch_size=64,
        normalize_embeddings=True,
        show_progress_bar=False,
    ).astype(np.float16)

    if existing_vecs is not None and len(existing_vecs) > 0:
        all_vecs = np.vstack([existing_vecs, new_vecs])
    else:
        all_vecs = new_vecs

    all_chunks = existing_chunks + new_chunks

    with _index_lock:
        np.savez_compressed(npz_path, embeddings=all_vecs)
        meta_path.write_text(
            json.dumps({"last_timestamp": new_max_ts, "chunks": all_chunks}, ensure_ascii=False),
            encoding="utf-8",
        )
        _cache[guild_id] = (all_vecs, all_chunks)

    logger.info(
        "RAG index updated for guild %d: +%d chunks (%d total, %.1f MB in RAM)",
        guild_id, len(new_chunks), len(all_chunks), all_vecs.nbytes / (1024 * 1024),
    )
    return len(new_chunks)


def _load_guild_index(guild_id: int, index_dir: Path | None = None) -> tuple[np.ndarray, list[dict]] | None:
    with _index_lock:
        if guild_id in _cache:
            return _cache[guild_id]

    npz_path, meta_path = _index_paths(guild_id, index_dir)
    if not (npz_path.exists() and meta_path.exists()):
        return None

    try:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        chunks = meta.get("chunks", [])
        with np.load(npz_path) as data:
            vecs = data["embeddings"]
        if len(vecs) != len(chunks) or len(chunks) == 0:
            return None
        with _index_lock:
            _cache[guild_id] = (vecs, chunks)
        return vecs, chunks
    except Exception as e:
        logger.warning("Failed to load RAG index for guild %d: %s", guild_id, e)
        return None


def _retrieve_sync(
    guild_id: int,
    query_text: str,
    top_k: int,
    min_score: float,
    index_dir: Path | None = None,
) -> list[str]:
    loaded = _load_guild_index(guild_id, index_dir)
    if loaded is None or not query_text.strip():
        return []

    vecs, chunks = loaded
    embedder = _get_embedder()
    q_vec = embedder.encode([query_text], normalize_embeddings=True, show_progress_bar=False)[0]
    scores = vecs.astype(np.float32) @ q_vec.astype(np.float32)

    k = min(top_k, len(scores))
    top_indices = np.argpartition(scores, -k)[-k:]
    top_indices = top_indices[np.argsort(scores[top_indices])[::-1]]

    results: list[str] = []
    for idx in top_indices:
        if float(scores[int(idx)]) >= min_score:
            txt = chunks[int(idx)]["text"]
            results.append(txt if len(txt) <= 220 else txt[:217].rstrip() + "...")
    return results


async def update_index(guild_id: int, db_path: str | None = None) -> int:
    """Async wrapper to incrementally index new lore chunks (called on midnight sync)."""
    if not Config.RAG_ENABLED:
        return 0
    try:
        return await asyncio.to_thread(_update_index_sync, guild_id, db_path)
    except Exception:
        logger.exception("Failed to update RAG index for guild %d", guild_id)
        return 0


async def retrieve_lore(
    guild_id: int,
    query_text: str,
    top_k: int | None = None,
    min_score: float | None = None,
) -> list[str]:
    """Retrieve top relevant historical conversation snippets for a guild."""
    if not Config.RAG_ENABLED:
        return []
    try:
        return await asyncio.to_thread(
            _retrieve_sync,
            guild_id,
            query_text,
            top_k if top_k is not None else Config.RAG_TOP_K,
            min_score if min_score is not None else Config.RAG_MIN_SCORE,
        )
    except Exception:
        logger.exception("RAG retrieval failed for guild %d", guild_id)
        return []
