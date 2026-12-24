from __future__ import annotations
"""Voice cog — joins the caller's VC and speaks Retep replies using edge-tts."""

import asyncio
import logging
import os
import re
import shutil
import tempfile
import discord
from discord import app_commands
from discord.ext import commands

from core.config import Config

logger = logging.getLogger(__name__)

# Curated natural Microsoft neural voices (free via edge-tts, 0% GPU)
VOICE_CHOICES: list[tuple[str, str]] = [
    ("Andrew (Natural Casual)", "en-US-AndrewNeural"),
    ("Guy (Classic Male)", "en-US-GuyNeural"),
    ("Brian (Chill Male)", "en-US-BrianNeural"),
    ("Christopher (Deep Male)", "en-US-ChristopherNeural"),
    ("Steffan (Dry / Deadpan)", "en-US-SteffanNeural"),
    ("Ryan (British Male)", "en-GB-RyanNeural"),
    ("Jenny (Friendly Female)", "en-US-JennyNeural"),
    ("Aria (Expressive Female)", "en-US-AriaNeural"),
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
    """Joins a user's voice channel and speaks Retep's replies via edge-tts."""

    def __init__(self, bot: commands.Bot):
        self.bot = bot
        self._ffmpeg_exe = _resolve_ffmpeg()
        self._guild_enabled: dict[int, bool] = {}
        self._guild_voice: dict[int, str] = {}
        self._queues: dict[int, asyncio.Queue[tuple[discord.VoiceChannel, str]]] = {}
        self._workers: dict[int, asyncio.Task] = {}

        if not self._ffmpeg_exe:
            logger.warning("ffmpeg not found — VC TTS playback will be unavailable")

    def is_enabled(self, guild_id: int) -> bool:
        return self._guild_enabled.get(guild_id, Config.TTS_ENABLED)

    def get_voice(self, guild_id: int) -> str:
        return self._guild_voice.get(guild_id, Config.TTS_VOICE)

    async def cog_unload(self) -> None:
        for task in self._workers.values():
            task.cancel()
        self._workers.clear()
        for vc in list(self.bot.voice_clients):
            try:
                await vc.disconnect(force=True)
            except Exception:
                pass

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
                return vc
            vc = await channel.connect(timeout=15.0, reconnect=True)
            await self._wait_for_dave_ready(vc)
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
                # Non-DAVE call — brief settle so Discord registers our join
                await asyncio.sleep(0.25)
                return
            await asyncio.sleep(0.05)

    async def _synthesize_to_temp(self, text: str, voice: str) -> str:
        import edge_tts

        fd, tmp_path = tempfile.mkstemp(prefix="retep_tts_", suffix=".mp3")
        os.close(fd)
        try:
            comm = edge_tts.Communicate(text, voice)
            await comm.save(tmp_path)
            return tmp_path
        except Exception:
            try:
                os.remove(tmp_path)
            except OSError:
                pass
            raise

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
                    # Disconnect cleanly after sitting idle
                    guild = self.bot.get_guild(guild_id)
                    vc = guild.voice_client if guild else None
                    if vc and vc.is_connected() and not vc.is_playing():
                        logger.info("Leaving VC #%s after %ds idle", vc.channel.name, idle_timeout)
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
        """Auto-leave the voice channel if everyone else leaves."""
        vc = member.guild.voice_client
        if vc is None or not vc.is_connected():
            return
        humans = [m for m in vc.channel.members if not m.bot]
        if not humans:
            logger.info("Everyone left VC #%s — disconnecting Retep", vc.channel.name)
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
        active_voice = self.get_voice(guild_id)
        await interaction.response.send_message(
            f"**Retep VC TTS:** `{status}` • **Voice:** `{active_voice}`\n"
            f"Ping `@Retep` (or `/ask`) while in a voice call and I'll hop in and read my reply out loud.",
            ephemeral=True,
        )

    @app_commands.command(name="join", description="Bring Retep into your current voice channel")
    async def join_command(self, interaction: discord.Interaction):
        member = interaction.user
        if not isinstance(member, discord.Member) or not member.voice or not member.voice.channel:
            await interaction.response.send_message("Hop into a voice channel first!", ephemeral=True)
            return
        await interaction.response.defer(ephemeral=True)
        vc = await self._ensure_connected(member.voice.channel)
        if vc:
            await interaction.followup.send(f"Joined **{member.voice.channel.name}**!", ephemeral=True)
        else:
            await interaction.followup.send(
                "Couldn't join your voice channel — make sure I have **Connect** and **Speak** permissions!",
                ephemeral=True,
            )

    @app_commands.command(name="leave", description="Disconnect Retep from voice chat")
    async def leave_command(self, interaction: discord.Interaction):
        vc = interaction.guild.voice_client if interaction.guild else None
        if vc and vc.is_connected():
            # Drain any pending speech in the queue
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
