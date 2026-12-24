from __future__ import annotations
"""Tests for dataset preprocessing, Ollama LLM client formatting, and RAG chunking/retrieval."""

import asyncio
import json
import sqlite3
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from core import llm, rag
from core.config import Config
from training import prepare_dataset as prep


def test_strip_artificial_period():
    assert prep.strip_artificial_period("At a party.") == "At a party"
    assert prep.strip_artificial_period("wait...") == "wait..."
    assert prep.strip_artificial_period("hello?") == "hello?"
    assert prep.strip_artificial_period("yo!") == "yo!"


def test_clean_message_content():
    authors = {100: "Frostbyte", 200: "Yogomogo"}

    # Resolves mentions, custom emojis, and strips trailing Markov period
    assert (
        prep.clean_message_content("<@100> look at this <:kekw:99999>.", authors)
        == "@Frostbyte look at this :kekw:"
    )

    # Drops URL-only, commands, and Krillion shares
    assert prep.clean_message_content("https://tenor.com/view/cat-123", authors) is None
    assert prep.clean_message_content("!play despacito", authors) is None
    assert prep.clean_message_content("Krillion #42 🟩🟨⬛", authors) is None

    # Replaces embedded media URLs with placeholders
    assert (
        prep.clean_message_content("lmao https://tenor.com/view/cat-123", authors)
        == "lmao [gif]"
    )

    # Scrubs PII and secrets
    scrubbed = prep.clean_message_content(
        "email me test@example.com or 555-123-4567 at 192.168.1.10",
        authors,
        redacted_terms=["SecretStreet"],
    )
    assert "[email]" in scrubbed
    assert "[phone]" in scrubbed
    assert "[ip]" in scrubbed
    assert "test@example.com" not in scrubbed
    assert "555-123-4567" not in scrubbed

    assert (
        prep.clean_message_content("i live on SecretStreet", authors, redacted_terms=["SecretStreet"])
        == "i live on [redacted]"
    )


def test_session_to_windows_filters_pure_mentions():
    base = datetime(2026, 1, 1, 12, 0, tzinfo=timezone.utc)
    turns = [
        prep.Turn(1, "Alice", "yo league?", base, 1, 10),
        prep.Turn(2, "Bob", "only if we ban briar", base + timedelta(seconds=10), 1, 10),
        prep.Turn(3, "Charlie", "im down in 5", base + timedelta(seconds=20), 1, 10),
        prep.Turn(1, "Alice", "@Bob", base + timedelta(seconds=30), 1, 10),  # pure mention -> skip
        prep.Turn(2, "Bob", "bet launching now", base + timedelta(seconds=40), 1, 10),
    ]
    windows = prep.session_to_windows(turns, min_context_turns=3, stride=1)
    assert len(windows) == 1
    assert windows[0]["messages"][2]["content"] == "bet launching now"


def test_format_discord_history_merges_bursts_and_strips_score():
    base = datetime(2026, 1, 1, 12, 0, tzinfo=timezone.utc)

    def _msg(uid, name, content, offset_s, is_bot=False):
        return SimpleNamespace(
            author=SimpleNamespace(id=uid, display_name=name, bot=is_bot),
            clean_content=content,
            content=content,
            created_at=base + timedelta(seconds=offset_s),
        )

    msgs = [
        _msg(1, "Frostbyte", "yo", 0),
        _msg(1, "Frostbyte", "queue up", 15),
        _msg(999, "OtherBot", "now playing track", 20, is_bot=True),
        _msg(500, "Retep", "no im busy\n\nmessage score: 62.45", 30, is_bot=True),
        _msg(2, "Yogomogo", "<@500> liar", 45),
    ]
    formatted = llm.format_discord_history(msgs, bot_user_id=500)
    assert "Frostbyte: yo\nqueue up" in formatted
    assert "OtherBot" not in formatted
    assert "message score" not in formatted
    assert "Retep: no im busy" in formatted
    assert "Yogomogo: liar" in formatted

    # Proper multi-turn roles: human turns as "user", Retep replies as "assistant" (no speaker prefix)
    turns = llm.format_discord_messages(msgs, bot_user_id=500)
    assert turns == [
        {"role": "user", "content": "Frostbyte: yo\nqueue up"},
        {"role": "assistant", "content": "no im busy"},
        {"role": "user", "content": "Yogomogo: liar"},
    ]

    # Leading/trailing assistant turns are trimmed and /ask headers are split cleanly
    edge_msgs = [
        _msg(500, "Retep", "old stale bot msg", 0, is_bot=True),
        _msg(500, "Retep", "**Yogomogo asked:** who inted\n\ndefinitely frostbyte\n\nmessage score: 78.10", 10, is_bot=True),
        _msg(1, "Frostbyte", "<@500> cap", 20),
        _msg(500, "Retep", "stay mad", 30, is_bot=True),
    ]
    edge_turns = llm.format_discord_messages(edge_msgs, bot_user_id=500)
    assert edge_turns == [
        {"role": "user", "content": "Yogomogo: who inted"},
        {"role": "assistant", "content": "definitely frostbyte"},
        {"role": "user", "content": "Frostbyte: cap"},
    ]

    # extra_user_line preserves the preceding assistant turn
    ask_turns = llm.format_discord_messages(
        edge_msgs, bot_user_id=500, extra_user_line="Sapientor: ratio"
    )
    assert ask_turns[-2] == {"role": "assistant", "content": "stay mad"}
    assert ask_turns[-1] == {"role": "user", "content": "Sapientor: ratio"}

    # build_chat_messages keeps system prompt static and injects RAG lore into the final user turn
    payload_msgs = llm.build_chat_messages(turns, lore_snippets=["(2024-07-12) Frostbyte: diff"])
    assert payload_msgs[0] == {"role": "system", "content": llm.SYSTEM_PROMPT}
    assert payload_msgs[1] == {"role": "user", "content": "Frostbyte: yo\nqueue up"}
    assert payload_msgs[2] == {"role": "assistant", "content": "no im busy"}
    assert "Past server moments" in payload_msgs[3]["content"]
    assert payload_msgs[3]["content"].endswith("Yogomogo: liar")


def test_llm_helpers_and_disabled_fallback():
    assert llm._clean_generated_reply('"Retep: skill issue"') == "skill issue"
    prompt = llm.build_system_prompt(["(2024-07-12) Frostbyte: diff"])
    assert "Relevant past server moments" in prompt

    prev = Config.LLM_ENABLED
    try:
        Config.LLM_ENABLED = False
        assert asyncio.run(llm.generate_reply("Frostbyte: hi")) is None
    finally:
        Config.LLM_ENABLED = prev


def test_rag_extract_chunks_and_retrieve(tmp_path: Path):
    db_file = tmp_path / "test_rag.db"
    conn = sqlite3.connect(str(db_file))
    conn.execute(
        """CREATE TABLE messages (
            id INTEGER PRIMARY KEY,
            channel_id INTEGER,
            guild_id INTEGER,
            author_name TEXT,
            author_id INTEGER,
            content TEXT,
            timestamp TEXT
        )"""
    )
    base = datetime(2026, 5, 1, 18, 0, tzinfo=timezone.utc)
    rows = [
        (1, 10, 1, "Frostbyte", 101, "remember the 2024 mogo sirk olympics.", base.isoformat()),
        (2, 10, 1, "Yogomogo", 102, "yeah frostbyte choked the final round.", (base + timedelta(seconds=20)).isoformat()),
        (3, 10, 1, "Sapientor", 103, "legendary throw honestly.", (base + timedelta(seconds=40)).isoformat()),
    ]
    conn.executemany("INSERT INTO messages VALUES (?, ?, ?, ?, ?, ?, ?)", rows)
    conn.commit()
    conn.close()

    chunks, max_ts = rag._extract_new_chunks(str(db_file), guild_id=1)
    assert len(chunks) == 1
    assert "2026-05-01" in chunks[0]["text"]
    assert "mogo sirk olympics" in chunks[0]["text"]
    assert max_ts == rows[-1][6]

    # Incremental check: no new chunks when passing since_ts=max_ts
    new_chunks, _ = rag._extract_new_chunks(str(db_file), guild_id=1, since_ts=max_ts)
    assert new_chunks == []

    # Verify cosine retrieval with a lightweight fake embedder (no ML model load needed)
    class _FakeEmbedder:
        def encode(self, texts, normalize_embeddings=True, show_progress_bar=False, batch_size=64):
            vecs = []
            for t in texts:
                v = np.array([1.0, 0.0] if "olympics" in t.lower() else [0.0, 1.0], dtype=np.float32)
                vecs.append(v)
            return np.vstack(vecs)

    rag._cache.clear()
    prev_embedder = rag._embedder
    rag._embedder = _FakeEmbedder()
    try:
        idx_dir = tmp_path / "idx"
        added = rag._update_index_sync(1, db_path=str(db_file), index_dir=idx_dir)
        assert added == 1
        hits = rag._retrieve_sync(1, "what happened at the olympics", top_k=2, min_score=0.5, index_dir=idx_dir)
        assert len(hits) == 1
        assert "mogo sirk olympics" in hits[0]
        misses = rag._retrieve_sync(1, "completely unrelated pasta recipe", top_k=2, min_score=0.5, index_dir=idx_dir)
        assert misses == []
    finally:
        rag._embedder = prev_embedder
        rag._cache.clear()


def test_tts_cleaning_and_dashboard_generation(tmp_path: Path):
    from cogs.voice import clean_for_tts
    from core.dashboard import generate_dashboard

    cleaned = clean_for_tts("**bro** <:kekw:12345> https://example.com [gif] :fire: wait 💀")
    assert cleaned == "bro wait"
    assert clean_for_tts("https://tenor.com/view/cat-123") == ""

    out = generate_dashboard(tmp_path / "dash.html")
    assert out.exists()
    html = out.read_text(encoding="utf-8")
    assert "Inside Retep" in html
    assert "__METRICS_JSON__" not in html


def test_voice_recv_rtp_decryption_and_wake_word():
    import struct
    import nacl.secret
    from core import voice_recv

    # Chill VC wake-word detection: explicit address or direct opening ("Retep, ...")
    assert voice_recv.matches_wake_word("hey retep what should we play")
    assert voice_recv.matches_wake_word("yo re-tap are you awake")
    assert voice_recv.matches_wake_word("okay retep settle this")
    assert voice_recv.matches_wake_word("Retep, say something")
    assert voice_recv.matches_wake_word("Retep what do you think")
    assert not voice_recv.matches_wake_word("lets queue aram right now")
    assert not voice_recv.matches_wake_word("I always knew you had a Retep control panel")
    assert not voice_recv.matches_wake_word("No one needs to hit the Retep kill switch")
    assert not voice_recv.matches_wake_word("Retep's like slow in the head")
    assert not voice_recv.matches_wake_word("I hate Retep, good, stab your child")
    assert voice_recv.normalize_wake_word("hey retap who inted") == "hey Retep who inted"

    # Round-trip AEAD XChaCha20-Poly1305 rtpsize WITH 1-word RTP header extension
    key = bytes(range(32))
    ssrc = 424242
    header = bytearray(16)
    header[0] = 0x90  # V=2, X=1 (extension present), CC=0
    header[1] = 0x78  # Opus payload type 120
    struct.pack_into(">H", header, 2, 1)
    struct.pack_into(">I", header, 4, 960)
    struct.pack_into(">I", header, 8, ssrc)
    struct.pack_into(">HH", header, 12, 0xBEDE, 1)  # 1x 32-bit extension word

    ext_body = b"\x10\x20\x30\x40"
    fake_opus = b"\xde\xad\xbe\xef\x11\x22"
    nonce_prefix = struct.pack(">I", 7)
    nonce = nonce_prefix + b"\x00" * 20
    box = nacl.secret.Aead(key)
    ct = box.encrypt(ext_body + fake_opus, bytes(header), nonce).ciphertext
    packet = bytes(header) + ct + nonce_prefix

    res = voice_recv.decrypt_rtp_packet(packet, key, "aead_xchacha20_poly1305_rtpsize")
    assert res == (ssrc, fake_opus)


def test_gif_slug_extraction_and_cleaning():
    from core import gifs

    url = gifs.extract_gif_url("lmao https://tenor.com/view/spongebob-my-eyes-fire-gif-4625130.")
    assert url == "https://tenor.com/view/spongebob-my-eyes-fire-gif-4625130"
    assert gifs.slug_to_description(url) == "spongebob my eyes fire"
    assert gifs.extract_gif_url("just normal text") is None
