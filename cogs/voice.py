from __future__ import annotations
"""Voice cog — VC TTS via edge-tts + voice-activated wake-word listening via faster-whisper."""

import asyncio
import logging
import os
import re
import shutil
import tempfile
import threading
import time
import wave
from pathlib import Path
import discord
from discord import app_commands
from discord.ext import commands

from core import llm, rag
from core.config import Config
from core.voice_recv import ListeningVoiceClient, VoiceListener, matches_wake_word, normalize_wake_word

logger = logging.getLogger(__name__)

_PIPER_VOICES_DIR = Path(__file__).resolve().parent.parent / "training" / "tools" / "piper_voices"
_DEFAULT_PIPER_MODEL = "en_US-ryan-medium"
_piper_cache: dict[str, object] = {}
_piper_lock = threading.Lock()

# Curated natural voices (Microsoft edge-tts + 100% local offline Piper fallback)
VOICE_CHOICES: list[tuple[str, str]] = [
    ("Andrew (Edge Natural Male)", "en-US-AndrewNeural"),
    ("Piper Ryan (Offline / Uncensored)", f"piper:{_DEFAULT_PIPER_MODEL}"),
    ("Guy (Edge Classic Male)", "en-US-GuyNeural"),
    ("Brian (Edge Chill Male)", "en-US-BrianNeural"),
    ("Christopher (Edge Deep Male)", "en-US-ChristopherNeural"),
    ("Steffan (Edge Dry / Deadpan)", "en-US-SteffanNeural"),
    ("Ryan (Edge British Male)", "en-GB-RyanNeural"),
    ("Jenny (Edge Friendly Female)", "en-US-JennyNeural"),
]

_RE_CUSTOM_EMOJI = re.compile(r"<a?:[A-Za-z0-9_]+:\d+>")
_RE_SHORTCODE_EMOJI = re.compile(r":[A-Za-z0-9_]{2,32}:")
_RE_USER_OR_ROLE = re.compile(r"<[@#][!&]?\d+>")
_RE_URL = re.compile(r"https?://\S+", re.IGNORECASE)
_RE_PLACEHOLDER = re.compile(r"\[(?:gif|image|link|email|phone|ip|redacted)\]", re.IGNORECASE)
_RE_MARKDOWN = re.compile(r"[`*_~|>]+")
_RE_WHITESPACE = re.compile(r"\s+")


def _resolve_ffmpeg() -> str | None:
    """Return path to ffmpeg executable (system PATH or bundled imageio-ffmpeg)."""
    sys_ffmpeg = shutil.which("ffmpeg")
    if sys_ffmpeg:
        return sys_ffmpeg
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        return None


def clean_for_tts(text: str, max_chars: int = 350) -> str:
    """Clean Discord formatting, URLs, and custom emojis so edge-tts sounds natural."""
    if not text:
        return ""
    cleaned = _RE_CUSTOM_EMOJI.sub("", text)
    cleaned = _RE_SHORTCODE_EMOJI.sub("", cleaned)
    cleaned = _RE_USER_OR_ROLE.sub("", cleaned)
    cleaned = _RE_URL.sub("", cleaned)
    cleaned = _RE_PLACEHOLDER.sub("", cleaned)
    cleaned = _RE_MARKDOWN.sub("", cleaned)
    # Strip non-BMP pictographs/emojis so TTS doesn't read emoji names awkwardly
    cleaned = "".join(ch for ch in cleaned if ord(ch) <= 0xFFFF)
    cleaned = _RE_WHITESPACE.sub(" ", cleaned).strip()
    if len(cleaned) > max_chars:
        cut = cleaned.rfind(" ", 0, max_chars)
        cleaned = cleaned[: cut if cut > 40 else max_chars].rstrip(",;:") + "."
    return cleaned


class VoiceCog(commands.Cog):
    """Joins a user's voice channel, speaks via edge-tts, and listens for 'Retep' wake words."""

    def __init__(self, bot: commands.Bot):
        self.bot = bot
        self._ffmpeg_exe = _resolve_ffmpeg()
        self._guild_enabled: dict[int, bool] = {}
        self._guild_listen: dict[int, bool] = {}
        self._guild_voice: dict[int, str] = {}
        self._queues: dict[int, asyncio.Queue[tuple[discord.VoiceChannel, str]]] = {}
        self._workers: dict[int, asyncio.Task] = {}
        self._listeners: dict[int, VoiceListener] = {}
        # Rolling spoken transcript per guild for multi-turn VC context
        self._vc_history: dict[int, list[dict[str, str]]] = {}
        self._last_voice_reply: dict[int, float] = {}
        self._reply_locks: dict[int, asyncio.Lock] = {}

        if not self._ffmpeg_exe:
            logger.warning("ffmpeg not found — VC TTS playback will be unavailable")

    def is_enabled(self, guild_id: int) -> bool:
        return self._guild_enabled.get(guild_id, Config.TTS_ENABLED)

    def is_listen_enabled(self, guild_id: int) -> bool:
        return self._guild_listen.get(guild_id, Config.VOICE_LISTEN_ENABLED)

    def get_voice(self, guild_id: int) -> str:
        return self._guild_voice.get(guild_id, Config.TTS_VOICE)

    async def cog_unload(self) -> None:
        for listener in list(self._listeners.values()):
            listener.stop()
        self._listeners.clear()
        for task in self._workers.values():
            task.cancel()
        self._workers.clear()
        for vc in list(self.bot.voice_clients):
            try:
                await vc.disconnect(force=True)
            except Exception:
                pass

    def _stop_listener(self, guild_id: int) -> None:
        listener = self._listeners.pop(guild_id, None)
        if listener is not None:
            listener.stop()

    def _start_listener_if_enabled(self, vc: discord.VoiceClient) -> None:
        guild_id = vc.guild.id
        if not self.is_listen_enabled(guild_id) or not self.bot.user:
            return
        existing = self._listeners.get(guild_id)
        if existing is not None and existing.vc is vc and existing._running:
            return
        self._stop_listener(guild_id)

        async def _handle_utterance(user_id: int, transcript: str) -> None:
            await self._on_vc_utterance(vc.guild, vc.channel, user_id, transcript)

        listener = VoiceListener(
            vc=vc,
            bot_user_id=self.bot.user.id,
            on_utterance=_handle_utterance,
            is_bot_speaking=lambda: vc.is_playing(),
        )
        listener.start()
        self._listeners[guild_id] = listener

    def _append_vc_turn(self, guild_id: int, role: str, content: str) -> None:
        hist = self._vc_history.setdefault(guild_id, [])
        if hist and hist[-1]["role"] == role:
            hist[-1]["content"] = f"{hist[-1]['content']}\n{content}"[-900:]
        else:
            hist.append({"role": role, "content": content})
        if len(hist) > 10:
            del hist[:-10]

    async def _on_vc_utterance(
        self,
        guild: discord.Guild,
        channel: discord.VoiceChannel,
        user_id: int,
        transcript: str,
    ) -> None:
        """Record spoken VC context and reply aloud if someone addressed Retep."""
        member = guild.get_member(user_id)
        display_name = member.display_name if member else "Friend"
        normalized = normalize_wake_word(transcript)
        triggered = matches_wake_word(transcript)

        logger.info("VC heard %s in #%s%s: %s", display_name, channel.name, " [WAKE]" if triggered else "", normalized)
        self._append_vc_turn(guild.id, "user", f"{display_name}: {normalized}")

        if not triggered:
            return
        if not self.is_listen_enabled(guild.id) or not Config.LLM_ENABLED:
            return

        now = time.monotonic()
        cooldown = max(5, Config.VOICE_COOLDOWN_SECONDS)
        if now - self._last_voice_reply.get(guild.id, 0.0) < cooldown:
            logger.info("VC wake ignored (cooldown %.0fs remaining)", cooldown - (now - self._last_voice_reply.get(guild.id, 0.0)))
            return

        lock = self._reply_locks.setdefault(guild.id, asyncio.Lock())
        if lock.locked():
            return

        async with lock:
            if time.monotonic() - self._last_voice_reply.get(guild.id, 0.0) < cooldown:
                return
            self._last_voice_reply[guild.id] = time.monotonic()
            # Snapshot multi-turn VC context
            turns = [dict(t) for t in self._vc_history.get(guild.id, [])]
            lore = []
            if Config.RAG_ENABLED:
                try:
                    lore = await rag.retrieve_lore(guild.id, normalized)
                except Exception:
                    lore = []
            # Keep spoken VC replies short & punchy (~1-2 sentences, faster CPU generation)
            reply = await llm.generate_reply(turns, lore_snippets=lore, max_tokens=55)
            if not reply:
                return
            self._append_vc_turn(guild.id, "assistant", reply)
            self.enqueue_reply(channel, reply)

    def enqueue_reply(self, voice_channel: discord.VoiceChannel, text: str) -> bool:
        """Queue a Retep text reply to be spoken in the user's voice channel (non-blocking)."""
        guild_id = voice_channel.guild.id
        if not self.is_enabled(guild_id):
            return False
        if not self._ffmpeg_exe:
            logger.warning("Skipping VC TTS — ffmpeg executable not found")
            return False

        speech = clean_for_tts(text)
        if not speech:
            return False

        q = self._queues.setdefault(guild_id, asyncio.Queue())
        q.put_nowait((voice_channel, speech))

        worker = self._workers.get(guild_id)
        if worker is None or worker.done():
            self._workers[guild_id] = asyncio.create_task(self._guild_worker(guild_id))
        return True

    async def _ensure_connected(self, channel: discord.VoiceChannel) -> discord.VoiceClient | None:
        vc = channel.guild.voice_client
        try:
            if vc is not None and vc.is_connected():
                if vc.channel != channel:
                    await vc.move_to(channel)
                    await self._wait_for_dave_ready(vc)
                self._start_listener_if_enabled(vc)
                return vc
            vc = await channel.connect(timeout=15.0, reconnect=True, cls=ListeningVoiceClient)
            await self._wait_for_dave_ready(vc)
            # Send a brief Opus silence burst so Discord's voice server routes inbound UDP audio right away
            try:
                for _ in range(5):
                    vc.send_audio_packet(b"\xf8\xff\xfe", encode=False)
            except Exception:
                pass
            self._start_listener_if_enabled(vc)
            return vc
        except Exception as e:
            logger.warning("Failed to join VC #%s: %s", channel.name, e)
            return None

    async def _wait_for_dave_ready(self, vc: discord.VoiceClient, max_wait: float = 2.0) -> None:
        """Wait briefly for Discord's DAVE E2EE voice handshake before playing the first syllable."""
        conn = getattr(vc, "_connection", None)
        if conn is None:
            return
        deadline = asyncio.get_running_loop().time() + max_wait
        while asyncio.get_running_loop().time() < deadline:
            if getattr(conn, "can_encrypt", False):
                return
            if getattr(conn, "dave_protocol_version", 0) == 0 and getattr(conn, "dave_session", None) is None:
                await asyncio.sleep(0.25)
                return
            await asyncio.sleep(0.05)

    def _synthesize_piper_sync(self, text: str, model_name: str = _DEFAULT_PIPER_MODEL) -> str:
        """Synthesize speech 100% locally via piper-tts (offline, uncensored, 0% GPU)."""
        onnx_path = _PIPER_VOICES_DIR / f"{model_name}.onnx"
        if not onnx_path.exists():
            raise FileNotFoundError(f"Piper voice model not found: {onnx_path}")

        with _piper_lock:
            voice_obj = _piper_cache.get(model_name)
            if voice_obj is None:
                try:
                    from piper_tts import PiperVoice
                except ImportError:
                    from piper import PiperVoice
                voice_obj = PiperVoice.load(str(onnx_path))
                _piper_cache[model_name] = voice_obj

        fd, tmp_path = tempfile.mkstemp(prefix="retep_piper_", suffix=".wav")
        os.close(fd)
        try:
            with wave.open(tmp_path, "wb") as wf:
                voice_obj.synthesize_wav(text, wf)
            return tmp_path
        except Exception:
            try:
                os.remove(tmp_path)
            except OSError:
                pass
            raise

    async def _synthesize_to_temp(self, text: str, voice: str) -> str:
        if voice.startswith("piper:"):
            model_name = voice.split(":", 1)[1] or _DEFAULT_PIPER_MODEL
            return await asyncio.to_thread(self._synthesize_piper_sync, text, model_name)

        import edge_tts

        fd, tmp_path = tempfile.mkstemp(prefix="retep_tts_", suffix=".mp3")
        os.close(fd)
        try:
            comm = edge_tts.Communicate(text, voice)
            await asyncio.wait_for(comm.save(tmp_path), timeout=4.5)
            if os.path.getsize(tmp_path) > 0:
                return tmp_path
            raise RuntimeError("edge-tts wrote empty audio file")
        except Exception as e:
            try:
                os.remove(tmp_path)
            except OSError:
                pass
            # Automatic local Piper fallback (handles Microsoft 1006 drops / profanity blocks!)
            logger.warning("edge-tts failed (%s) — falling back to local Piper voice", e)
            return await asyncio.to_thread(self._synthesize_piper_sync, text, _DEFAULT_PIPER_MODEL)

    async def _play_file(self, vc: discord.VoiceClient, audio_path: str) -> None:
        loop = asyncio.get_running_loop()
        done = asyncio.Event()

        def _after(err: Exception | None) -> None:
            if err:
                logger.warning("VC audio playback error: %s", err)
            loop.call_soon_threadsafe(done.set)

        source = discord.FFmpegPCMAudio(audio_path, executable=self._ffmpeg_exe)
        vc.play(source, after=_after)
        await done.wait()

    async def _guild_worker(self, guild_id: int) -> None:
        q = self._queues[guild_id]
        idle_timeout = max(30, Config.TTS_IDLE_TIMEOUT)
        try:
            while True:
                try:
                    channel, speech = await asyncio.wait_for(q.get(), timeout=idle_timeout)
                except asyncio.TimeoutError:
                    # Stay in VC as long as ANY human is still in the call
                    guild = self.bot.get_guild(guild_id)
                    vc = guild.voice_client if guild else None
                    if vc and vc.is_connected():
                        humans = [m for m in vc.channel.members if not m.bot]
                        if humans:
                            continue
                        if not vc.is_playing():
                            logger.info("Leaving empty VC #%s", vc.channel.name)
                            self._stop_listener(guild_id)
                            await vc.disconnect()
                    return

                tmp_path: str | None = None
                try:
                    vc = await self._ensure_connected(channel)
                    if vc is None:
                        continue
                    voice = self.get_voice(guild_id)
                    tmp_path = await self._synthesize_to_temp(speech, voice)
                    if vc.is_connected():
                        conn = getattr(vc, "_connection", None)
                        dave_v = getattr(conn, "dave_protocol_version", 0)
                        can_enc = getattr(conn, "can_encrypt", False)
                        logger.info(
                            "Speaking in VC #%s (%s, dave_v=%s, enc=%s): %s",
                            channel.name, voice, dave_v, can_enc, speech[:80],
                        )
                        await self._play_file(vc, tmp_path)
                except Exception as e:
                    logger.warning("VC TTS error in guild %s: %s", guild_id, e)
                finally:
                    if tmp_path:
                        try:
                            os.remove(tmp_path)
                        except OSError:
                            pass
                    q.task_done()
        except asyncio.CancelledError:
            return

    @commands.Cog.listener()
    async def on_voice_state_update(
        self,
        member: discord.Member,
        before: discord.VoiceState,
        after: discord.VoiceState,
    ) -> None:
        """Auto-leave the voice channel only when absolutely no humans remain."""
        vc = member.guild.voice_client
        if vc is None or not vc.is_connected():
            return
        humans = [m for m in vc.channel.members if not m.bot]
        if humans:
            return
        # Brief 5s grace period in case someone is dragging Retep or reconnecting
        await asyncio.sleep(5.0)
        vc = member.guild.voice_client
        if vc is None or not vc.is_connected():
            return
        if not [m for m in vc.channel.members if not m.bot]:
            logger.info("Everyone left VC #%s — disconnecting Retep", vc.channel.name)
            self._stop_listener(member.guild.id)
            try:
                await vc.disconnect()
            except Exception:
                pass

    # ── Slash Commands ───────────────────────────────────────────────────

    @app_commands.command(name="tts", description="Enable/disable Retep VC text-to-speech or pick a voice")
    @app_commands.describe(
        enabled="Turn automatic VC TTS on or off when you ping Retep in a call",
        voice="Pick Retep's neural TTS voice",
    )
    @app_commands.choices(
        voice=[app_commands.Choice(name=label, value=vid) for label, vid in VOICE_CHOICES]
    )
    async def tts_command(
        self,
        interaction: discord.Interaction,
        enabled: bool | None = None,
        voice: app_commands.Choice[str] | None = None,
    ):
        guild_id = interaction.guild_id
        if guild_id is None:
            await interaction.response.send_message("Use `/tts` inside a server!", ephemeral=True)
            return

        if enabled is not None:
            self._guild_enabled[guild_id] = enabled
        if voice is not None:
            self._guild_voice[guild_id] = voice.value

        status = "ON" if self.is_enabled(guild_id) else "OFF"
        listen_status = "ON" if self.is_listen_enabled(guild_id) else "OFF"
        active_voice = self.get_voice(guild_id)
        await interaction.response.send_message(
            f"**Retep VC TTS:** `{status}` • **Chill VC Listening:** `{listen_status}` ({Config.VOICE_COOLDOWN_SECONDS}s cooldown) • **Voice:** `{active_voice}`\n"
            f"Run `/join` (or `/listen true`) and say **\"Hey {Config.BOT_NAME}, ...\"** to chat in VC!",
            ephemeral=True,
        )

    @app_commands.command(name="listen", description="Turn voice-activated 'Hey Retep' listening on or off in VC")
    @app_commands.describe(enabled="Enable or disable Retep listening for its name in voice calls")
    async def listen_command(self, interaction: discord.Interaction, enabled: bool):
        guild_id = interaction.guild_id
        if guild_id is None:
            await interaction.response.send_message("Use `/listen` inside a server!", ephemeral=True)
            return

        self._guild_listen[guild_id] = enabled
        vc = interaction.guild.voice_client if interaction.guild else None
        if enabled:
            if vc and vc.is_connected():
                self._start_listener_if_enabled(vc)
            elif isinstance(interaction.user, discord.Member) and interaction.user.voice and interaction.user.voice.channel:
                await interaction.response.defer(ephemeral=True)
                joined = await self._ensure_connected(interaction.user.voice.channel)
                if joined:
                    await interaction.followup.send(
                        f"Joined **{interaction.user.voice.channel.name}** in Chill VC mode! Say **\"Hey {Config.BOT_NAME}, ...\"** or **\"Yo {Config.BOT_NAME}, ...\"** ({Config.VOICE_COOLDOWN_SECONDS}s cooldown).",
                        ephemeral=True,
                    )
                    return
                await interaction.followup.send("Couldn't join your VC!", ephemeral=True)
                return
            await interaction.response.send_message(
                f"Chill VC listening is **ON**! Say **\"Hey {Config.BOT_NAME}, ...\"** whenever I'm in VC ({Config.VOICE_COOLDOWN_SECONDS}s cooldown).",
                ephemeral=True,
            )
        else:
            self._stop_listener(guild_id)
            await interaction.response.send_message(
                "Voice-activated listening is **OFF** (I'll still speak when `@Retep` is pinged in chat).",
                ephemeral=True,
            )

    @app_commands.command(name="join", description="Bring Retep into your VC in Chill VC mode (listens for 'Hey Retep')")
    async def join_command(self, interaction: discord.Interaction):
        member = interaction.user
        if not isinstance(member, discord.Member) or not member.voice or not member.voice.channel:
            await interaction.response.send_message("Hop into a voice channel first!", ephemeral=True)
            return
        await interaction.response.defer(ephemeral=True)
        # Opt-in Chill VC listening for this voice session
        if interaction.guild_id is not None:
            self._guild_listen[interaction.guild_id] = True
        vc = await self._ensure_connected(member.voice.channel)
        if vc:
            await interaction.followup.send(
                f"Joined **{member.voice.channel.name}** in Chill VC mode! Say **\"Hey {Config.BOT_NAME}, ...\"** or **\"Yo {Config.BOT_NAME}, ...\"** to ask me something ({Config.VOICE_COOLDOWN_SECONDS}s cooldown).",
                ephemeral=True,
            )
        else:
            await interaction.followup.send(
                "Couldn't join your voice channel — make sure I have **Connect** and **Speak** permissions!",
                ephemeral=True,
            )

    @app_commands.command(name="leave", description="Disconnect Retep from voice chat")
    async def leave_command(self, interaction: discord.Interaction):
        vc = interaction.guild.voice_client if interaction.guild else None
        if interaction.guild_id is not None:
            self._stop_listener(interaction.guild_id)
            self._vc_history.pop(interaction.guild_id, None)
        if vc and vc.is_connected():
            q = self._queues.get(interaction.guild_id)
            if q:
                while not q.empty():
                    try:
                        q.get_nowait()
                        q.task_done()
                    except asyncio.QueueEmpty:
                        break
            await vc.disconnect()
            await interaction.response.send_message("Left voice chat!", ephemeral=True)
        else:
            await interaction.response.send_message("I'm not in a voice channel right now.", ephemeral=True)


async def setup(bot: commands.Bot):
    await bot.add_cog(VoiceCog(bot))
