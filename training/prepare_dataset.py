from __future__ import annotations
"""
Prepare multi-turn ChatML training data from Retep's SQLite database (retep.db).

Cleans Discord-specific noise (synthetic Markov periods, raw user/emoji IDs,
bot commands, URL-only messages, PII), canonicalizes usernames per author_id,
merges rapid-fire message bursts, segments channels into conversation sessions,
and exports train.jsonl / val.jsonl ready for Unsloth QLoRA fine-tuning.
"""

import argparse
import json
import logging
import random
import re
import sqlite3
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("prepare_dataset")

# Default system prompt — keep identical between training and live Ollama Modelfile!
SYSTEM_PROMPT = (
    "You are Retep, a sarcastic, unfiltered friend in the deciduous tree Discord server. "
    "Reply naturally in the server's casual style: short, witty, lowercase when appropriate, "
    "and directly reactive to the chat context."
)

# Bot IDs to exclude (Retep itself, etc.)
DEFAULT_IGNORED_AUTHOR_IDS = {
    1539670327704027257,  # Retep
}

# Primary active guild ("deciduous tree")
DEFAULT_PRIMARY_GUILD_ID = 629110552983109632

# Regexes for cleaning
RE_USER_MENTION = re.compile(r"<@!?(\d+)>")
RE_CHANNEL_MENTION = re.compile(r"<#(\d+)>")
RE_ROLE_MENTION = re.compile(r"<@&(\d+)>")
RE_CUSTOM_EMOJI = re.compile(r"<a?:([A-Za-z0-9_]+):\d+>")
RE_URL = re.compile(r"https?://\S+", re.IGNORECASE)
RE_GIF_URL = re.compile(r"https?://\S*(tenor\.com|giphy\.com|klipy\.com|\.gif)\S*", re.IGNORECASE)
RE_IMAGE_URL = re.compile(
    r"https?://\S*(cdn\.discordapp\.com|media\.discordapp\.net|imgur\.com|i\.redd\.it|\.(png|jpg|jpeg|webp))\S*",
    re.IGNORECASE,
)
RE_EMAIL = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
RE_PHONE = re.compile(r"(?<!\d)(?:\+?1[-.\s]?)?\(?\d{3}\)?[-.\s]\d{3}[-.\s]\d{4}(?!\d)")
RE_IPV4 = re.compile(r"\b(?:\d{1,3}\.){3}\d{1,3}\b")
RE_SECRET = re.compile(
    r"\b(?:sk-[A-Za-z0-9_-]{20,}|ghp_[A-Za-z0-9]{20,}|[MN][A-Za-z\d]{23}\.[\w-]{6}\.[\w-]{27})\b"
)
RE_COMMAND_PREFIX = re.compile(r"^[!?.$/\\][A-Za-z]{1,20}(?:\s|$)")
RE_KRILLION = re.compile(r"krillion\s*#?\d+", re.IGNORECASE)
RE_WHITESPACE = re.compile(r"[ \t]+")
RE_ONLY_PLACEHOLDERS = re.compile(r"^(?:\[(?:gif|image|link|email|phone|ip|redacted)\]|\s|[.,!?;:\-–—])+$")
RE_ONLY_MENTION = re.compile(r"^(?:@\S+\s*)+$")


@dataclass
class Turn:
    author_id: int
    author_name: str
    content: str
    timestamp: datetime
    guild_id: int
    channel_id: int


def parse_timestamp(ts: str) -> datetime:
    """Parse ISO-8601 timestamps with varying fractional seconds / tz offsets into UTC."""
    s = ts.strip()
    if s.endswith("Z"):
        s = s[:-1] + "+00:00"
    dt = datetime.fromisoformat(s)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    else:
        dt = dt.astimezone(timezone.utc)
    return dt


def strip_artificial_period(text: str) -> str:
    """
    Undo the synthetic trailing '.' that core/database.py appended for Markov chains.
    Preserves ellipses ('...'), '?', '!', and longer multi-sentence prose.
    """
    if not text.endswith(".") or text.endswith(".."):
        return text
    # Don't strip periods from abbreviations or multi-sentence text with internal periods
    body = text[:-1]
    if not body:
        return text
    if ". " in body or "! " in body or "? " in body:
        # Still strip if it's clearly a casual 2-part ping/short message under 120 chars without capital starts
        if len(text) > 140:
            return text
    return body


def clean_message_content(
    text: str,
    author_map: dict[int, str],
    redacted_terms: list[str] | None = None,
) -> str | None:
    """
    Clean a single raw Discord message. Returns cleaned text or None if the message
    should be dropped (bot command, URL-only, empty, Krillion share, etc.).
    """
    if not text:
        return None

    t = text.strip()
    if not t:
        return None

    # Drop Krillion shares and bot commands
    if RE_KRILLION.search(t):
        return None
    if RE_COMMAND_PREFIX.match(t):
        return None

    # Undo synthetic trailing period added by Markov ingestion
    t = strip_artificial_period(t).strip()

    # Check if message is URL-only before replacing placeholders
    without_urls = RE_URL.sub("", t).strip(" .,!?-:")
    if not without_urls:
        return None

    # Replace URLs embedded in real text with compact placeholders
    t = RE_GIF_URL.sub("[gif]", t)
    t = RE_IMAGE_URL.sub("[image]", t)
    t = RE_URL.sub("[link]", t)

    # Resolve Discord mentions & custom emojis to readable tokens
    def _replace_mention(match: re.Match) -> str:
        uid = int(match.group(1))
        name = author_map.get(uid)
        return f"@{name}" if name else "@someone"

    t = RE_USER_MENTION.sub(_replace_mention, t)
    t = RE_CHANNEL_MENTION.sub("#channel", t)
    t = RE_ROLE_MENTION.sub("@role", t)
    t = RE_CUSTOM_EMOJI.sub(r":\1:", t)

    # Scrub sensitive info / PII
    t = RE_SECRET.sub("[redacted]", t)
    t = RE_EMAIL.sub("[email]", t)
    t = RE_PHONE.sub("[phone]", t)
    t = RE_IPV4.sub("[ip]", t)

    if redacted_terms:
        for term in redacted_terms:
            if term:
                t = re.sub(re.escape(term), "[redacted]", t, flags=re.IGNORECASE)

    # Normalize whitespace while preserving intentional newlines
    lines = [RE_WHITESPACE.sub(" ", line).strip() for line in t.splitlines()]
    t = "\n".join(line for line in lines if line)

    if not t or len(t) < 2:
        return None

    # Drop if all that remains is placeholders/punctuation
    if RE_ONLY_PLACEHOLDERS.match(t):
        return None

    # Cap absurdly long copypasta walls
    if len(t) > 600:
        return None

    return t


def build_author_map(
    conn: sqlite3.Connection,
    aliases_path: Path | None = None,
) -> dict[int, str]:
    """Map every author_id to their most frequent display name (overridden by aliases.json)."""
    cur = conn.cursor()
    name_counts: dict[int, Counter[str]] = defaultdict(Counter)
    for author_id, author_name in cur.execute("SELECT author_id, author_name FROM messages"):
        if author_name:
            name_counts[author_id][author_name.strip()] += 1

    author_map = {
        uid: counts.most_common(1)[0][0]
        for uid, counts in name_counts.items()
        if counts
    }

    if aliases_path and aliases_path.exists():
        raw = json.loads(aliases_path.read_text(encoding="utf-8"))
        for k, v in raw.items():
            author_map[int(k)] = str(v).strip()
        logger.info("Loaded %d manual author aliases from %s", len(raw), aliases_path)

    return author_map


def load_redacted_terms(path: Path | None) -> list[str]:
    if not path or not path.exists():
        return []
    terms = [line.strip() for line in path.read_text(encoding="utf-8").splitlines()]
    terms = [t for t in terms if t and not t.startswith("#")]
    logger.info("Loaded %d custom redaction terms from %s", len(terms), path)
    return terms


def build_sessions(
    conn: sqlite3.Connection,
    author_map: dict[int, str],
    redacted_terms: list[str],
    burst_seconds: int = 90,
    session_gap_minutes: int = 15,
    ignored_author_ids: set[int] | None = None,
) -> tuple[list[list[Turn]], dict[str, int]]:
    """
    Stream all messages grouped by (guild_id, channel_id), clean them, merge
    same-author rapid bursts, and split into conversation sessions on idle gaps.
    """
    ignored = ignored_author_ids or DEFAULT_IGNORED_AUTHOR_IDS
    stats = Counter()
    sessions: list[list[Turn]] = []

    cur = conn.cursor()
    query = """
        SELECT id, guild_id, channel_id, author_id, content, timestamp
        FROM messages
        ORDER BY guild_id ASC, channel_id ASC, timestamp ASC, id ASC
    """

    current_session: list[Turn] = []
    last_key: tuple[int, int] | None = None
    gap_threshold = session_gap_minutes * 60

    for _msg_id, guild_id, channel_id, author_id, content, ts_str in cur.execute(query):
        stats["raw_messages"] += 1

        if author_id in ignored:
            stats["dropped_ignored_author"] += 1
            continue

        cleaned = clean_message_content(content, author_map, redacted_terms)
        if cleaned is None:
            stats["dropped_cleaning"] += 1
            continue

        try:
            ts = parse_timestamp(ts_str)
        except Exception:
            stats["dropped_bad_timestamp"] += 1
            continue

        channel_key = (guild_id, channel_id)
        author_name = author_map.get(author_id, "Friend")

        if last_key != channel_key:
            if len(current_session) >= 4:
                sessions.append(current_session)
            current_session = []
            last_key = channel_key

        if current_session:
            prev = current_session[-1]
            delta = (ts - prev.timestamp).total_seconds()

            # Start a new session on a large idle gap (or out-of-order clock skew)
            if delta > gap_threshold or delta < -60:
                if len(current_session) >= 4:
                    sessions.append(current_session)
                current_session = [Turn(author_id, author_name, cleaned, ts, guild_id, channel_id)]
                stats["kept_turns"] += 1
                continue

            # Merge rapid consecutive messages by the same author into a single turn
            if prev.author_id == author_id and delta <= burst_seconds:
                if len(prev.content) + len(cleaned) + 1 <= 550:
                    prev.content = f"{prev.content}\n{cleaned}"
                    prev.timestamp = ts
                    stats["merged_bursts"] += 1
                    continue

        current_session.append(Turn(author_id, author_name, cleaned, ts, guild_id, channel_id))
        stats["kept_turns"] += 1

    if len(current_session) >= 4:
        sessions.append(current_session)

    stats["sessions"] = len(sessions)
    return sessions, dict(stats)


def session_to_windows(
    session: list[Turn],
    min_context_turns: int = 3,
    max_context_turns: int = 10,
    max_context_chars: int = 2000,
    stride: int = 2,
) -> list[dict]:
    """
    Slice a conversation session into multi-turn ChatML examples.
    Each example has 3–10 speaker-labeled context turns and 1 natural reply turn
    from a different speaker.
    """
    # Require at least 2 distinct speakers in the session
    if len({t.author_id for t in session}) < 2:
        return []

    windows: list[dict] = []
    n = len(session)

    i = min_context_turns
    while i < n:
        target = session[i]
        prev = session[i - 1]

        # Only train on actual responses (speaker changed) and non-trivial replies
        if (
            target.author_id != prev.author_id
            and 3 <= len(target.content) <= 450
            and not RE_ONLY_PLACEHOLDERS.match(target.content)
            and not RE_ONLY_MENTION.match(target.content)
        ):
            start = max(0, i - max_context_turns)
            ctx_turns = session[start:i]

            # Trim oldest context turns if character budget exceeded
            formatted_lines = [f"{t.author_name}: {t.content}" for t in ctx_turns]
            while len(formatted_lines) > min_context_turns and sum(len(x) for x in formatted_lines) > max_context_chars:
                formatted_lines.pop(0)

            context_text = "\n".join(formatted_lines)
            windows.append({
                "messages": [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": context_text},
                    {"role": "assistant", "content": target.content},
                ],
                "_guild_id": target.guild_id,
                "_year": target.timestamp.year,
                "_reply_len": len(target.content),
            })
            i += stride
        else:
            i += 1

    return windows


def curate_windows(
    windows: list[dict],
    primary_guild_id: int,
    target_count: int,
    rng: random.Random,
    other_guild_ratio: float = 0.25,
) -> list[dict]:
    """
    Curate a balanced, high-signal training set:
    - Dedicates ~(1 - other_guild_ratio) of budget to the primary guild ('deciduous tree'),
      upsampling 2024–2026 recent windows 1.5x so current slang leads.
    - Reserves up to other_guild_ratio for newer/higher-signal banter from the other guilds
      so the full 8-year history is represented without drowning out current chat.
    """
    primary_recent = [w for w in windows if w["_guild_id"] == primary_guild_id and w["_year"] >= 2024]
    primary_older = [w for w in windows if w["_guild_id"] == primary_guild_id and w["_year"] < 2024]
    other_guilds = [w for w in windows if w["_guild_id"] != primary_guild_id]

    primary_pool: list[dict] = list(primary_recent)
    extra_recent = rng.sample(primary_recent, k=len(primary_recent) // 2) if len(primary_recent) >= 2 else []
    primary_pool.extend(extra_recent)
    primary_pool.extend(primary_older)

    other_budget = int(target_count * other_guild_ratio) if other_guilds else 0
    primary_budget = target_count - other_budget

    if len(primary_pool) > primary_budget:
        rng.shuffle(primary_pool)
        selected = primary_pool[:primary_budget]
    else:
        selected = list(primary_pool)

    remaining = target_count - len(selected)
    if remaining > 0 and other_guilds:
        # Prefer multi-word witty replies and newer years from other guilds
        weights = [
            (1.0 + max(0, w["_year"] - 2018) * 0.25) * (1.2 if 12 <= w["_reply_len"] <= 180 else 0.7)
            for w in other_guilds
        ]
        if len(other_guilds) <= remaining:
            selected.extend(other_guilds)
        else:
            keyed = sorted(
                ((rng.random() ** (1.0 / max(wt, 0.01)), idx) for idx, wt in enumerate(weights)),
                reverse=True,
            )
            for _, idx in keyed[:remaining]:
                selected.append(other_guilds[idx])

    rng.shuffle(selected)
    return selected


def write_jsonl(path: Path, examples: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for ex in examples:
            f.write(json.dumps({"messages": ex["messages"]}, ensure_ascii=False) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="Build QLoRA ChatML dataset from retep.db")
    parser.add_argument("--db", type=Path, default=Path("retep.db"), help="Path to retep.db")
    parser.add_argument("--out-dir", type=Path, default=Path("training/data"), help="Output directory")
    parser.add_argument("--primary-guild", type=int, default=DEFAULT_PRIMARY_GUILD_ID)
    parser.add_argument("--target-examples", type=int, default=30000, help="Target train examples")
    parser.add_argument("--val-ratio", type=float, default=0.05, help="Session-level validation split")
    parser.add_argument("--burst-seconds", type=int, default=90)
    parser.add_argument("--session-gap-minutes", type=int, default=15)
    parser.add_argument("--aliases", type=Path, default=Path("training/aliases.json"))
    parser.add_argument("--redacted-terms", type=Path, default=Path("training/redacted_terms.txt"))
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if not args.db.exists():
        raise FileNotFoundError(f"Database not found: {args.db}")

    rng = random.Random(args.seed)
    conn = sqlite3.connect(str(args.db))

    logger.info("Building canonical author map from %s...", args.db)
    author_map = build_author_map(conn, args.aliases)
    redacted_terms = load_redacted_terms(args.redacted_terms)
    logger.info("Mapped %d unique author IDs", len(author_map))

    logger.info("Cleaning messages, merging bursts (%ds), and segmenting sessions (%dm gap)...",
                args.burst_seconds, args.session_gap_minutes)
    sessions, stats = build_sessions(
        conn,
        author_map=author_map,
        redacted_terms=redacted_terms,
        burst_seconds=args.burst_seconds,
        session_gap_minutes=args.session_gap_minutes,
    )
    conn.close()

    # Split at the SESSION level so adjacent turns never leak between train and val
    rng.shuffle(sessions)
    val_session_count = max(1, int(len(sessions) * args.val_ratio))
    val_sessions = sessions[:val_session_count]
    train_sessions = sessions[val_session_count:]

    train_raw_windows: list[dict] = []
    for s in train_sessions:
        is_primary_recent = s[0].guild_id == args.primary_guild and s[-1].timestamp.year >= 2024
        train_raw_windows.extend(session_to_windows(s, stride=1 if is_primary_recent else 2))

    val_raw_windows: list[dict] = []
    for s in val_sessions:
        val_raw_windows.extend(session_to_windows(s, stride=2))

    train_examples = curate_windows(train_raw_windows, args.primary_guild, args.target_examples, rng)
    val_target = max(300, min(1500, int(len(train_examples) * args.val_ratio)))
    val_examples = curate_windows(val_raw_windows, args.primary_guild, val_target, rng)

    train_path = args.out_dir / "train.jsonl"
    val_path = args.out_dir / "val.jsonl"
    preview_path = args.out_dir / "sample_preview.txt"
    stats_path = args.out_dir / "dataset_stats.json"

    write_jsonl(train_path, train_examples)
    write_jsonl(val_path, val_examples)

    # Save human-readable preview of 15 examples (10 primary guild, 5 other)
    primary_samples = [w for w in train_examples if w["_guild_id"] == args.primary_guild][:10]
    other_samples = [w for w in train_examples if w["_guild_id"] != args.primary_guild][:5]
    with preview_path.open("w", encoding="utf-8") as f:
        for idx, ex in enumerate(primary_samples + other_samples, start=1):
            f.write(f"=== SAMPLE #{idx} (guild={ex['_guild_id']}, year={ex['_year']}) ===\n")
            f.write(f"[CONTEXT]\n{ex['messages'][1]['content']}\n\n")
            f.write(f"[RETEP REPLY]\n{ex['messages'][2]['content']}\n\n")

    # Save summary stats
    guild_breakdown = Counter(ex["_guild_id"] for ex in train_examples)
    year_breakdown = Counter(ex["_year"] for ex in train_examples)
    avg_chars = sum(
        len(ex["messages"][1]["content"]) + len(ex["messages"][2]["content"])
        for ex in train_examples
    ) / max(1, len(train_examples))

    summary = {
        "cleaning_stats": stats,
        "train_sessions": len(train_sessions),
        "val_sessions": len(val_sessions),
        "raw_train_windows": len(train_raw_windows),
        "raw_val_windows": len(val_raw_windows),
        "curated_train_examples": len(train_examples),
        "curated_val_examples": len(val_examples),
        "avg_example_chars": round(avg_chars, 1),
        "est_avg_tokens": round(avg_chars / 3.8 + 45, 1),
        "train_by_guild": dict(guild_breakdown),
        "train_by_year": dict(sorted(year_breakdown.items())),
    }
    stats_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    logger.info("Done! Saved %d train examples -> %s", len(train_examples), train_path)
    logger.info("Saved %d val examples   -> %s", len(val_examples), val_path)
    logger.info("Preview written to      -> %s", preview_path)
    logger.info("Stats summary:\n%s", json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
