from __future__ import annotations
"""Chat cog — handles @mentions, /ask, and /teams commands."""

import asyncio
import logging
import random
import discord
from discord.ext import commands
from discord import app_commands
from core import database, llm, rag
from core.config import Config
from core.markov import get_chain
from core.score import score

logger = logging.getLogger(__name__)

LOL_ROLES = ["Top", "Jungle", "Mid", "Bot", "Support"]


def strip_trailing_period(text: str) -> str:
    """Remove trailing period from Markov output to look natural."""
    if text.endswith(".") and not text.endswith(".."):
        return text[:-1]
    return text


class ChatCog(commands.Cog):
    """Responds when Retep is @mentioned or asked via /ask."""

    def __init__(self, bot: commands.Bot):
        self.bot = bot

    @commands.Cog.listener()
    async def on_message(self, message: discord.Message):
        """Listen for @mentions in chat-list channels."""
        # Ignore own messages
        if message.author == self.bot.user:
            return

        # Ignore DMs
        if not message.guild:
            return

        # Only respond if the bot is mentioned
        if self.bot.user not in message.mentions:
            return

        # Only respond in chat-list channels
        if not await database.is_chat_channel(message.channel.id):
            return

        logger.info(
            "Mentioned by %s in #%s: %s",
            message.author.name,
            message.channel.name,
            message.content[:100],
        )

        # Clean the mention (plain <@id> or legacy nickname <@!id> form) from the message to use as seed
        clean_content = (
            message.content
            .replace(f"<@{self.bot.user.id}>", "")
            .replace(f"<@!{self.bot.user.id}>", "")
            .strip()
        )

        # Try QLoRA LLM via Ollama first (with typing indicator); fall back to Markov if disabled/offline
        response = ""
        if Config.LLM_ENABLED:
            async with message.channel.typing():
                llm_reply = await self._generate_llm_reply(
                    channel=message.channel,
                    guild_id=message.guild.id,
                    prompt_query=clean_content,
                )
                if llm_reply:
                    response = llm_reply

        if not response:
            # Generate response using Markov chain fallback
            chain = await get_chain(message.guild.id)
            if chain.is_built:
                response = chain.generate_multi_sentence(
                    max_sentences=3,
                    seed_text=clean_content if clean_content else None,
                )
                response = strip_trailing_period(response)  # #2
            else:
                response = ""
        if not response:
            logger.warning("Empty response for mention in #%s", message.channel.name)
            return

        # Send reply IMMEDIATELY so Discord feels instant, then score & edit in the background
        sent_msg = await message.reply(response, mention_author=False)
        if clean_content:
            asyncio.create_task(
                self._score_and_append(
                    sent_msg=sent_msg,
                    base_text=response,
                    guild_id=message.guild.id,
                    channel_id=message.channel.id,
                    user=message.author,
                    question=clean_content,
                    raw_response=response,
                )
            )

    @app_commands.command(name="ask", description="Ask Retep a question")
    @app_commands.describe(question="What do you want to ask Retep?")
    async def ask_command(
        self, interaction: discord.Interaction, question: str
    ):
        """Slash command to ask Retep something."""
        # Only in chat-list channels. Checked before deferring: once a public defer is sent,
        # the first followup replaces it and can't be made ephemeral
        if not await database.is_chat_channel(interaction.channel_id):
            await interaction.response.send_message(
                "I'm not allowed to chat in this channel! An admin needs to add it with `/chatlist add`.",
                ephemeral=True,
            )
            return

        # Defer right away to avoid the 3-second interaction timeout
        await interaction.response.defer()

        # Try QLoRA LLM via Ollama first; fall back to Markov chain if disabled/offline
        messageScore = None
        raw_response = ""
        if Config.LLM_ENABLED:
            llm_reply = await self._generate_llm_reply(
                channel=interaction.channel,
                guild_id=interaction.guild_id,
                prompt_query=question,
                extra_user_line=f"{interaction.user.display_name}: {question}",
            )
            if llm_reply:
                raw_response = llm_reply

        if not raw_response:
            chain = await get_chain(interaction.guild_id)
            if chain.is_built:
                raw_response = strip_trailing_period(chain.generate_multi_sentence(
                    max_sentences=3,
                    seed_text=question,
                ))  # #2

        shown_question = question if len(question) <= 500 else question[:500] + "…"
        if raw_response:
            base_msg = f"**{interaction.user.display_name} asked:** {shown_question}\n\n{raw_response}"[:1950]
            sent_msg = await interaction.followup.send(base_msg, wait=True)
            asyncio.create_task(
                self._score_and_append(
                    sent_msg=sent_msg,
                    base_text=base_msg,
                    guild_id=interaction.guild_id,
                    channel_id=interaction.channel_id,
                    user=interaction.user,
                    question=question,
                    raw_response=raw_response,
                )
            )
        else:
            await interaction.followup.send(
                f"**{interaction.user.display_name} asked:** {shown_question}\n\nneed to /sync first so i have something to work with"[:2000]
            )

    async def _generate_llm_reply(
        self,
        channel: discord.abc.Messageable | None,
        guild_id: int,
        prompt_query: str,
        extra_user_line: str | None = None,
    ) -> str | None:
        """Build recent channel context + optional lore RAG and query Ollama."""
        recent_messages = []
        if channel is not None and hasattr(channel, "history"):
            try:
                limit = max(1, Config.LLM_CONTEXT_MESSAGES)
                if extra_user_line:
                    limit = max(1, limit - 2)
                recent_messages = [m async for m in channel.history(limit=limit)]
                recent_messages.reverse()
            except Exception as e:
                logger.warning("Could not fetch channel history for LLM context: %s", e)

        context_text = llm.format_discord_history(
            recent_messages,
            bot_user_id=self.bot.user.id if self.bot.user else None,
        )
        if extra_user_line:
            context_text = f"{context_text}\n{extra_user_line}".strip()
        if not context_text:
            return None

        lore_snippets = []
        if Config.RAG_ENABLED and prompt_query:
            lore_snippets = await rag.retrieve_lore(guild_id, prompt_query)

        return await llm.generate_reply(context_text, lore_snippets=lore_snippets)

    async def _score_and_append(
        self,
        sent_msg: discord.Message,
        base_text: str,
        guild_id: int,
        channel_id: int,
        user: discord.abc.User,
        question: str,
        raw_response: str,
    ) -> None:
        """Compute relevance score in the background, edit it onto the reply, and update leaderboard."""
        message_score = await self._safe_score(question, raw_response)
        if message_score is None:
            return
        try:
            updated = f"{base_text}\n\nmessage score: {message_score}"[:2000]
            await sent_msg.edit(content=updated)
        except Exception:
            logger.exception("Failed to edit message with score")
        await self._record_score(
            guild_id, channel_id, user, question, raw_response, message_score,
        )

    async def _safe_score(self, question: str, response: str) -> float | None:
        """Score in a worker thread so the models don't block the event loop.
        Returns None if scoring fails, so Retep still replies without a score."""
        try:
            return await asyncio.to_thread(score, question, response)
        except Exception:
            logger.exception("Failed to score response")
            return None

    async def _record_score(
        self,
        guild_id: int,
        channel_id: int,
        user: discord.abc.User,
        question: str,
        response: str,
        message_score: float,
    ) -> None:
        """Save a query's score and update the leaderboard. Never raises."""
        try:
            await database.record_score(
                guild_id, channel_id, user.id, user.display_name,
                question, response, message_score,
            )
            leaderboard = self.bot.get_cog("LeaderboardCog")
            if leaderboard:
                await leaderboard.on_new_score(guild_id, user.id, message_score)
        except Exception:
            logger.exception("Failed to record score for %s", user)

    # ── /teams — League of Legends custom game team maker ────────────────

    @app_commands.command(
        name="teams",
        description="Split players into two 5v5 League teams with random roles",
    )
    @app_commands.describe(
        players="Comma-separated player names (e.g. Alice, Bob, Charlie, ...)"
    )
    async def teams_command(
        self, interaction: discord.Interaction, players: str
    ):
        """Generate two random League of Legends teams with roles."""
        await interaction.response.defer()

        # Parse player names
        names = [n.strip() for n in players.split(",") if n.strip()]

        if len(names) < 2:
            await interaction.followup.send(
                "Need at least 2 players! Separate names with commas.\n"
                "Example: `/teams Alice, Bob, Charlie, Dave, Eve`",
                ephemeral=True,
            )
            return

        if len(names) > 10:
            await interaction.followup.send(
                f"Too many players ({len(names)})! Max is 10 for a 5v5.",
                ephemeral=True,
            )
            return

        if len(names) % 2 != 0:
            await interaction.followup.send(
                f"Need an even number of players for fair teams! Got {len(names)}.",
                ephemeral=True,
            )
            return

        team_size = len(names) // 2

        # Shuffle and split into two teams
        random.shuffle(names)
        team1_players = names[:team_size]
        team2_players = names[team_size:]

        # Assign roles (use as many as needed, up to 5)
        roles = LOL_ROLES[:team_size]
        random.shuffle(roles)
        team1_roles = list(roles)
        random.shuffle(roles)
        team2_roles = list(roles)

        # Generate team names from Markov chain
        team1_name, team2_name = await self._generate_team_names(interaction.guild_id)

        # Build the embed
        embed = discord.Embed(
            title="⚔️ CUSTOM GAME TEAMS ⚔️",
            color=discord.Color.gold(),
        )

        # Team 1
        team1_lines = []
        for i, player in enumerate(team1_players):
            role = team1_roles[i]
            emoji = _role_emoji(role)
            team1_lines.append(f"{emoji} **{role}:** {player}")
        embed.add_field(
            name=f"🔵 {team1_name}",
            value="\n".join(team1_lines),
            inline=True,
        )

        # Team 2
        team2_lines = []
        for i, player in enumerate(team2_players):
            role = team2_roles[i]
            emoji = _role_emoji(role)
            team2_lines.append(f"{emoji} **{role}:** {player}")
        embed.add_field(
            name=f"🔴 {team2_name}",
            value="\n".join(team2_lines),
            inline=True,
        )

        embed.set_footer(text="GL HF 🎮")

        await interaction.followup.send(embed=embed)
        logger.info(
            "Generated teams: %s vs %s (%d players)",
            team1_name, team2_name, len(names),
        )

    async def _generate_team_names(self, guild_id: int) -> tuple[str, str]:
        """Generate two unique team names using the Markov chain."""
        chain = await get_chain(guild_id)
        names = set()

        if chain.is_built:
            # Generate short Markov phrases as team names
            for _ in range(20):  # Try up to 20 times
                name = chain.generate(max_words=4)
                name = strip_trailing_period(name)
                # Clean it up — keep it short and punchy
                words = name.split()[:3]  # Max 3 words
                if words:
                    clean = " ".join(words).title()
                    names.add(clean)
                if len(names) >= 2:
                    break

        # Fallback names if Markov doesn't produce enough
        fallbacks = [
            "Team Diff", "GG Go Next", "FF 15", "Dragon Slayers",
            "Baron Bashers", "Rift Walkers", "Turret Divers",
            "Flash On D", "Flash On F", "Jungle Diff",
        ]

        while len(names) < 2:
            names.add(random.choice(fallbacks))

        result = list(names)[:2]
        return result[0], result[1]


def _role_emoji(role: str) -> str:
    """Get an emoji for a League role."""
    return {
        "Top": "🛡️",
        "Jungle": "🌿",
        "Mid": "⚡",
        "Bot": "🏹",
        "Support": "💚",
    }.get(role, "🎮")


async def setup(bot: commands.Bot):
    await bot.add_cog(ChatCog(bot))

