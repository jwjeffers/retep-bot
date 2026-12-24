from __future__ import annotations
"""
DAVE-aware Discord voice receiver + local CPU speech-to-text (faster-whisper).

Hooks into discord.py 2.7.1's VoiceConnectionState:
  - Captures OP 5 (SPEAKING) gateway frames to map SSRC -> user_id
  - Registers a UDP socket listener on VoiceConnectionState.add_socket_listener()
  - Decrypts transport (aead_xchacha20_poly1305_rtpsize) + DAVE E2EE (davey)
  - Decodes Opus frames per speaker -> 16 kHz mono float32 PCM
  - Segments utterances on silence and transcribes on CPU via faster-whisper (0% GPU)
"""

import asyncio
import logging
import os
import re
import struct
import threading
import time
from dataclasses import dataclass, field
from typing import Awaitable, Callable

import discord
from discord.voice_state import VoiceConnectionState
import nacl.secret
import numpy as np

from core.config import Config

logger = logging.getLogger(__name__)

_OPUS_SILENCE = b"\xf8\xff\xfe"
_SAMPLE_RATE = 16000
_MIN_SPEECH_SECONDS = 0.45
_MAX_UTTERANCE_SECONDS = 12.0
_SILENCE_COMMIT_SECONDS = 0.85
_MIN_RMS = 0.008

# Phonetic variants of "Retep" (used for normalization & explicit wake-phrase matching)
_RETEP_TOKEN = r"(?:retep|re-?tep|re\s+tep|retap|re-?tap|re\s+tap|reetep|re-?tip|red\s*tap|read\s*tap|red\s*tip|read\s*tip|redeb|re-?tab|retype)"
_RE_RETEP_ANY = re.compile(rf"\b{_RETEP_TOKEN}\b", re.IGNORECASE)
# Chill VC wake phrase:
# 1) Explicit greeting + Retep anywhere ("hey/yo/ok/okay/hi/oi/ask Retep"), OR
# 2) Starting the sentence directly addressing Retep ("Retep, ..." / "Retep what..."),
#    while still ignoring possessive/3rd-person mentions like "Retep's slow" or "the Retep control panel".
_RE_WAKE_WORD = re.compile(
    rf"(?:\b(?:hey|yo|ok|okay|hi|oi|ask|ay|uh|um)\s*,?\s*{_RETEP_TOKEN}\b|^\s*{_RETEP_TOKEN}(?:\s*[,!?]|\s+(?!is\b|was\b|has\b|had\b|does\b|did\b|control\b|kill\b|bot\b)))",
    re.IGNORECASE,
)

# Common Whisper hallucinations on near-silent mic noise
_HALLUCINATIONS = {
    "thank you",
    "thank you.",
    "thanks.",
    "thanks for watching.",
    "thanks for watching",
    "you",
    "you.",
    "bye.",
    "bye",
    "hmm.",
    "uh.",
    "um.",
    "...",
    ".",
}

_whisper_model = None
_whisper_lock = threading.Lock()


def _get_whisper():
    """Load faster-whisper once on CPU (int8, 0% GPU VRAM)."""
    global _whisper_model
    with _whisper_lock:
        if _whisper_model is not None:
            return _whisper_model
        from faster_whisper import WhisperModel

        model_size = Config.STT_MODEL
        stt_threads = 1 if os.getenv("RETEP_GAME_MODE") == "1" else 2
        logger.info("Loading faster-whisper '%s' on CPU (int8, %d thread(s), 0%% GPU)...", model_size, stt_threads)
        try:
            _whisper_model = WhisperModel(
                model_size,
                device="cpu",
                compute_type="int8",
                cpu_threads=stt_threads,
                local_files_only=True,
            )
        except Exception:
            _whisper_model = WhisperModel(
                model_size,
                device="cpu",
                compute_type="int8",
                cpu_threads=stt_threads,
            )
        logger.info("faster-whisper '%s' ready!", model_size)
        return _whisper_model


def matches_wake_word(text: str) -> bool:
    """Return True only when spoken text explicitly addresses Retep ('Hey/Yo/Okay Retep')."""
    return bool(text and _RE_WAKE_WORD.search(text))


def normalize_wake_word(text: str) -> str:
    """Replace phonetic near-misses ('retap', 're-tep', etc.) with 'Retep'."""
    return _RE_RETEP_ANY.sub(Config.BOT_NAME, text).strip()


def decrypt_rtp_packet(
    data: bytes,
    secret_key: bytes,
    mode: str,
) -> tuple[int, bytes] | None:
    """
    Decrypt a Discord voice UDP packet into (ssrc, opus_payload).
    Returns None for RTCP, keepalive, or undecodable packets.
    """
    if len(data) < 16:
        return None
    # RTP version 2, payload type 120 (0x78 = Opus). RTCP uses 200-204.
    if (data[0] >> 6) != 2 or (data[1] & 0x7F) != 0x78:
        return None

    ssrc = struct.unpack_from(">I", data, 8)[0]
    cc = data[0] & 0x0F
    has_ext = bool(data[0] & 0x10)
    has_pad = bool(data[0] & 0x20)

    ext_offset = 12 + 4 * cc
    if len(data) <= ext_offset + 4:
        return None

    try:
        if mode == "aead_xchacha20_poly1305_rtpsize":
            if has_ext:
                if len(data) <= ext_offset + 8:
                    return None
                ext_words = struct.unpack_from(">H", data, ext_offset + 2)[0]
                aad_len = ext_offset + 4
            else:
                ext_words = 0
                aad_len = ext_offset

            aad = data[:aad_len]
            nonce = data[-4:] + b"\x00" * 20
            ciphertext = data[aad_len:-4]
            if len(ciphertext) < 16:
                return None

            box = nacl.secret.Aead(secret_key)
            plaintext = box.decrypt(ciphertext, aad, nonce)
            payload_start = 4 * ext_words
            if payload_start > len(plaintext):
                return None
            payload = plaintext[payload_start:]
        else:
            # Legacy xsalsa20 modes fallback
            box = nacl.secret.SecretBox(secret_key)
            if mode == "xsalsa20_poly1305_lite":
                nonce = data[-4:] + b"\x00" * 20
                ciphertext = data[ext_offset:-4]
            elif mode == "xsalsa20_poly1305_suffix":
                nonce = data[-24:]
                ciphertext = data[ext_offset:-24]
            else:
                nonce = data[:12] + b"\x00" * 12
                ciphertext = data[ext_offset:]
            plaintext = box.decrypt(ciphertext, nonce)
            if has_ext and len(plaintext) >= 4:
                ext_words = struct.unpack_from(">H", plaintext, 2)[0]
                payload = plaintext[4 + 4 * ext_words:]
            else:
                payload = plaintext
    except Exception:
        return None

    if has_pad and payload:
        pad_len = payload[-1]
        if 0 < pad_len <= len(payload):
            payload = payload[:-pad_len]

    if not payload:
        return None
    return ssrc, payload


def pcm48k_stereo_to_16k_mono(pcm_bytes: bytes) -> np.ndarray:
    """Convert 48 kHz 16-bit signed stereo PCM bytes into 16 kHz float32 mono."""
    samples = np.frombuffer(pcm_bytes, dtype=np.int16)
    if samples.size < 6:
        return np.empty(0, dtype=np.float32)
    stereo = samples.reshape(-1, 2)
    mono = (stereo[:, 0].astype(np.float32) + stereo[:, 1].astype(np.float32)) * (0.5 / 32768.0)
    usable = (mono.size // 3) * 3
    if usable == 0:
        return np.empty(0, dtype=np.float32)
    return mono[:usable].reshape(-1, 3).mean(axis=1)


def transcribe_audio_sync(audio_16k: np.ndarray) -> str:
    """Run faster-whisper transcription synchronously (call via asyncio.to_thread)."""
    model = _get_whisper()
    prompt = (
        f"{Config.BOT_NAME}, hey {Config.BOT_NAME}, yo {Config.BOT_NAME}, "
        "deciduous tree, League of Legends, Valorant, Mogo, Sirk, Vlad, Sapientor."
    )
    segments, _ = model.transcribe(
        audio_16k,
        language="en",
        beam_size=1,
        vad_filter=True,
        vad_parameters={"min_silence_duration_ms": 300},
        initial_prompt=prompt,
        condition_on_previous_text=False,
    )
    text = " ".join(seg.text.strip() for seg in segments if seg.text).strip()
    if not text or text.lower() in _HALLUCINATIONS:
        return ""
    return text


@dataclass
class _UserAudioBuffer:
    chunks: list[np.ndarray] = field(default_factory=list)
    total_samples: int = 0
    last_packet_at: float = 0.0
    started_at: float = 0.0


class ListeningVoiceClient(discord.VoiceClient):
    """VoiceClient subclass that captures SSRC -> user_id mappings from initial handshake."""

    def __init__(self, client: discord.Client, channel: discord.abc.Connectable) -> None:
        self.ssrc_to_user: dict[int, int] = {}
        super().__init__(client, channel)

    def create_connection_state(self) -> VoiceConnectionState:
        return VoiceConnectionState(self, hook=self._on_voice_ws_msg)

    async def _on_voice_ws_msg(self, ws, msg: dict) -> None:
        try:
            op = msg.get("op")
            data = msg.get("d") or {}
            if op == 5 and "ssrc" in data and "user_id" in data:
                uid = int(data["user_id"])
                ssrc = int(data["ssrc"])
                if self.user is None or uid != self.user.id:
                    if self.ssrc_to_user.get(ssrc) != uid:
                        logger.info("Voice SSRC mapped (OP 5): ssrc=%s -> user_id=%s", ssrc, uid)
                    self.ssrc_to_user[ssrc] = uid
            elif op == 12 and "audio_ssrc" in data and "user_id" in data:
                uid = int(data["user_id"])
                ssrc = int(data["audio_ssrc"])
                if ssrc and (self.user is None or uid != self.user.id):
                    if self.ssrc_to_user.get(ssrc) != uid:
                        logger.info("Voice SSRC mapped (OP 12): ssrc=%s -> user_id=%s", ssrc, uid)
                    self.ssrc_to_user[ssrc] = uid
            elif op == 13 and "user_id" in data:
                uid = int(data["user_id"])
                for s in [k for k, v in self.ssrc_to_user.items() if v == uid]:
                    self.ssrc_to_user.pop(s, None)
        except Exception as e:
            logger.warning("Voice WS hook error: %s", e)


class VoiceListener:
    """
    Attaches to a connected discord.VoiceClient, decrypts & decodes incoming VC
    speech per user, and fires `on_utterance(user_id, transcript)` when a user
    finishes speaking a phrase.
    """

    def __init__(
        self,
        vc: discord.VoiceClient,
        bot_user_id: int,
        on_utterance: Callable[[int, str], Awaitable[None]],
        is_bot_speaking: Callable[[], bool],
    ):
        self.vc = vc
        self.bot_user_id = bot_user_id
        self.on_utterance = on_utterance
        self.is_bot_speaking = is_bot_speaking

        self._ssrc_to_user: dict[int, int] = (
            vc.ssrc_to_user if isinstance(vc, ListeningVoiceClient) else {}
        )
        self._decoders: dict[int, discord.opus.Decoder] = {}
        self._buffers: dict[int, _UserAudioBuffer] = {}
        self._lock = threading.Lock()
        self._running = False
        self._monitor_task: asyncio.Task | None = None
        self._orig_hook = None
        self._bot_quiet_until: float = 0.0
        self._logged_flags: set[str] = set()

    def _log_once(self, key: str, msg: str, *args) -> None:
        if key not in self._logged_flags:
            self._logged_flags.add(key)
            logger.info(msg, *args)

    def start(self) -> None:
        if self._running:
            return
        if not discord.opus.is_loaded():
            discord.opus._load_default()

        conn = getattr(self.vc, "_connection", None)
        if conn is None:
            logger.warning("Cannot start VoiceListener — missing _connection")
            return

        self._running = True
        # If not using ListeningVoiceClient, attach a fallback WS hook
        if not isinstance(self.vc, ListeningVoiceClient):
            self._orig_hook = conn.hook

            async def _ws_hook(ws, msg: dict) -> None:
                try:
                    op = msg.get("op")
                    data = msg.get("d") or {}
                    if op == 5 and "ssrc" in data and "user_id" in data:
                        uid = int(data["user_id"])
                        ssrc = int(data["ssrc"])
                        if uid != self.bot_user_id:
                            self._ssrc_to_user[ssrc] = uid
                except Exception:
                    pass
                if self._orig_hook is not None:
                    await self._orig_hook(ws, msg)

            conn.hook = _ws_hook
            if getattr(conn, "ws", None) is not None:
                conn.ws._hook = _ws_hook

        conn.add_socket_listener(self._on_udp_packet)
        self._monitor_task = asyncio.create_task(self._monitor_loop())
        logger.info(
            "VoiceListener active in VC #%s (wake word: '%s', known_ssrcs=%d)",
            self.vc.channel.name, Config.BOT_NAME, len(self._ssrc_to_user),
        )

    def stop(self) -> None:
        if not self._running:
            return
        self._running = False
        if self._monitor_task:
            self._monitor_task.cancel()
            self._monitor_task = None
        conn = getattr(self.vc, "_connection", None)
        if conn is not None:
            try:
                conn.remove_socket_listener(self._on_udp_packet)
            except Exception:
                pass
            if not isinstance(self.vc, ListeningVoiceClient) and self._orig_hook is not None:
                conn.hook = self._orig_hook
                if getattr(conn, "ws", None) is not None:
                    conn.ws._hook = self._orig_hook
        with self._lock:
            self._buffers.clear()
            self._decoders.clear()

    def _on_udp_packet(self, data: bytes) -> None:
        if not self._running:
            return

        now = time.monotonic()
        if self.is_bot_speaking():
            self._bot_quiet_until = now + 0.45
            return
        if now < self._bot_quiet_until:
            return

        conn = getattr(self.vc, "_connection", None)
        if conn is None or not conn.secret_key or not conn.mode:
            return

        # Ignore non-RTP / RTCP packets before logging
        if len(data) < 16 or (data[0] >> 6) != 2 or (data[1] & 0x7F) != 0x78:
            return

        self._log_once(
            "first_udp",
            "VC UDP audio packet received (len=%d, mode=%s, hdr=%s)",
            len(data), conn.mode, data[:16].hex(),
        )

        parsed = decrypt_rtp_packet(data, bytes(conn.secret_key), conn.mode)
        if parsed is None:
            self._log_once(
                "rtp_fail",
                "VC RTP decrypt failed (len=%d, mode=%s, hdr=%s)",
                len(data), conn.mode, data[:16].hex(),
            )
            return

        ssrc, opus_payload = parsed
        user_id = self._ssrc_to_user.get(ssrc)
        if user_id is None:
            # Fallback if only 1 human is in VC and Discord didn't re-send OP 5
            humans = [m.id for m in self.vc.channel.members if not m.bot]
            if len(humans) == 1:
                user_id = humans[0]
                self._ssrc_to_user[ssrc] = user_id
                self._log_once(
                    "single_human_map",
                    "VC inferred single-human SSRC mapping: ssrc=%s -> user_id=%s",
                    ssrc, user_id,
                )
            else:
                self._log_once(
                    "unknown_ssrc",
                    "VC packet from unmapped ssrc=%s (known=%s)",
                    ssrc, list(self._ssrc_to_user.keys()),
                )
                return

        if user_id == self.bot_user_id:
            return

        if opus_payload == _OPUS_SILENCE:
            return

        # DAVE E2EE decryption if active in this call
        dave_session = getattr(conn, "dave_session", None)
        dave_ver = getattr(conn, "dave_protocol_version", 0)
        if dave_session is not None and dave_ver > 0:
            try:
                import davey
                opus_payload = dave_session.decrypt(user_id, davey.MediaType.audio, opus_payload)
            except Exception as e:
                self._log_once(
                    "dave_fail",
                    "VC DAVE decrypt error (user_id=%s, dave_v=%s, ready=%s, len=%d): %r",
                    user_id, dave_ver, getattr(dave_session, "ready", None), len(opus_payload), e,
                )
                return

        if not opus_payload or opus_payload == _OPUS_SILENCE:
            return

        decoder = self._decoders.get(ssrc)
        if decoder is None:
            try:
                decoder = discord.opus.Decoder()
                self._decoders[ssrc] = decoder
            except Exception as e:
                self._log_once("opus_init_fail", "VC Opus decoder init failed: %r", e)
                return

        try:
            pcm_bytes = decoder.decode(opus_payload, fec=False)
        except Exception as e:
            self._log_once(
                "opus_fail",
                "VC Opus decode error (len=%d, first4=%s): %r",
                len(opus_payload), opus_payload[:4].hex(), e,
            )
            return

        audio_16k = pcm48k_stereo_to_16k_mono(pcm_bytes)
        if audio_16k.size == 0:
            return

        self._log_once(
            "first_audio",
            "Receiving & decoding live VC audio cleanly (user_id=%s, dave_v=%s)",
            user_id, dave_ver,
        )

        with self._lock:
            buf = self._buffers.get(user_id)
            if buf is None:
                buf = _UserAudioBuffer(started_at=now)
                self._buffers[user_id] = buf
            buf.chunks.append(audio_16k)
            buf.total_samples += audio_16k.size
            buf.last_packet_at = now

    async def _monitor_loop(self) -> None:
        try:
            while self._running and self.vc.is_connected():
                await asyncio.sleep(0.15)
                now = time.monotonic()
                ready: list[tuple[int, np.ndarray]] = []

                with self._lock:
                    for uid, buf in list(self._buffers.items()):
                        silence_for = now - buf.last_packet_at
                        duration = buf.total_samples / _SAMPLE_RATE
                        if silence_for >= _SILENCE_COMMIT_SECONDS or duration >= _MAX_UTTERANCE_SECONDS:
                            self._buffers.pop(uid, None)
                            if duration >= _MIN_SPEECH_SECONDS and buf.chunks:
                                ready.append((uid, np.concatenate(buf.chunks)))

                for uid, audio_16k in ready:
                    rms = float(np.sqrt(np.mean(audio_16k * audio_16k)))
                    if rms < _MIN_RMS:
                        continue
                    try:
                        text = await asyncio.to_thread(transcribe_audio_sync, audio_16k)
                    except Exception as e:
                        logger.warning("STT transcription failed: %s", e)
                        continue
                    if text:
                        await self.on_utterance(uid, text)
        except asyncio.CancelledError:
            return
