import asyncio
import contextlib
import io
import json
import logging
import re
import time
from datetime import datetime, timezone

import aiohttp
import discord
from redbot.core import commands, Config
from redbot.core.utils.mod import is_admin_or_superior

from .history import (
    CHARS_PER_TOKEN, COMPACTION_AT, CONTEXT_FILL, DEFAULT_CACHE_TTL, HISTORY_MAX_CHARS,
    HISTORY_MAX_TOKENS, History, clip_fields, session_label,
)
from .llm_chat import ChatEngine, ChatError, IncomingMessage, MAX_SESSIONS
from .llm_compress import Compressor
from .mcp_manager import MCPManager
from .memory import Memory
from .music import SongManager
from .pages import paginate
from .polls import PollManager
from .providers import DEFAULT_PROVIDER, PROVIDERS, provider_for, provider_named
from .providers.base import error_detail, request_log_text
from .providers.venice import (
    credit_ratio, next_refill
  , VENICE_CREDIT_ROUTING_FLOOR, VENICE_EDIT_MODELS, VENICE_IMAGE_MODELS, VENICE_MUSIC_MODELS,
)
from .providers.venice.audio import queue_song, retrieve_song
from .stats import MEDIA_DISABLE_AT, MEDIA_LIMIT_AT, MEDIA_LIMIT_FLOOR, Scope, ScopeStats, cost_ceiling, media_windows, month_key
from .tools import HarnessOptions, HarnessTools, MESSAGE_TIME_FORMAT
from .tools.base import TRANSCRIBE_MAX_BYTES, is_audio_attachment, speech_embed
from .tools.files import channel_post_count
from .workspace import Workspace

log = logging.getLogger("red.agenteliza")

USER_AGENT = "RedBot Chat Cog"
USAGE_CACHE_SECONDS = 300
DEFAULT_GUILD_RULES = (
    "Be respectful. Follow the Discord rules. "
    "Do not generate illegal, harmful, or explicit content."
)
DEFAULT_DM_RULES = "Be respectful. Do not generate illegal, harmful, or explicit content."
# Cap of the rules text an admin can set. It joins the system message of every context.
RULES_MAX_CHARS = 4000
# MCP server names become tool names `<name>__<tool>`: the API accepts only these characters.
MCP_SERVER_NAME_RE = re.compile(r"^[a-zA-Z0-9_-]{1,32}$")
# The timeout of a user whose exchange trips the provider content filter.
FILTER_TIMEOUT = 1800
# The least time between two presence sends of the sweep: the Discord
# gateway caps a bot at five presence updates a minute, one a minute stays
# safely under.
PRESENCE_MIN_SECONDS = 60.0
# The text cap of a custom status: the server refuses a longer one (an
# undocumented limit, the client enforces the same number).
PRESENCE_TEXT_MAX = 128
# The activity word of a session that never reported one: the presence
# line names it beside the session label.
PRESENCE_DEFAULT_ACTIVITY = "Chatting"
# The session separator of the custom status: the Discord client renders
# a status single-line (a newline collapses), the bullet splits the
# sessions on that one line.
PRESENCE_SEPARATOR = " • "
# An extremely long answer must not flood the channel: past
# LONG_REPLY_MAX_PAGES inline pages the rest of the text rides in a file
# on a closing message.
LONG_REPLY_MAX_PAGES = 4
# The snippet cap of the on_message log line: longer messages clip.
MESSAGE_LOG_MAX_CHARS = 200
# The clip cap of each part of an error notice: the exception text and the
# raw provider answer. Both parts with their snippet markers, the code
# fence, and the timeout line stay under the Discord content cap of 2000.
ERROR_NOTICE_MAX_CHARS = 900


def _log_snippet(text: str, limit: int = MESSAGE_LOG_MAX_CHARS) -> str:
    """The snippet of a log line or a notice: the full text, or its clipped
    start with the dropped count when it runs long."""
    if len(text) <= limit:
        return text
    dropped = len(text) - limit
    return f"{text[:limit]}... [{dropped} characters dropped]"


def _error_message(data) -> str | None:
    """The error text of an API error body, or None.

    The OpenAI envelope holds an object ({"error": {"message": ...}}),
    the Venice StandardError holds a plain string ({"error": "..."}).
    """
    if not isinstance(data, dict):
        return None
    error = data.get("error")
    if isinstance(error, dict):
        return error.get("message")
    if isinstance(error, str):
        return error
    return None


class Eliza(commands.Cog):
    """AgentEliza Cog - Harness that connects AI agents to Discord through an OpenAI-compatible chat API."""

    __author__ = "Madrang"
    __version__ = "0.0.1"

    def __init__(self, bot):
        self.bot = bot
        self.session: aiohttp.ClientSession | None = None
        # When closed, the agent ignores every message until the cog is reloaded.
        self._closed = False
        # Users timed out after a content filter rejection: user id -> monotonic expiry.
        self._filter_timeouts = {}
        # The Discord presence this cog set last: the (status, text) pair
        # and the monotonic moment of the send. The sweep drives the
        # update, one change a minute at most.
        self._presence_state = None
        self._presence_at = 0.0
        # Usage endpoint cache: (monotonic timestamp, rows) or None.
        self._usage_cache = None
        # The derived bundled credit balance: (read time, balance).
        self._credit_cache = (0.0, None)
        # Init config. The identifier must stay unique and stable.
        self.config = Config.get_conf(self, identifier="agenteliza", force_registration=True)
        self.config.register_global(
            api_key=None
            , base_url=None
            , model_name=None
            , mcp_servers={}
            , usage_threshold=90
            , limit_user=20
            , limit_channel=100
            , limit_server=500
            # The day of the month the Venice bundled credit cycle restarts
            # (1-31, the shorter months clamp to their end). 0 = unset, the
            # guild song gate stays off. Set with `eliza setcycleday`.
            , credit_cycle_day=0
            , dm_rules=DEFAULT_DM_RULES
            # The guilds whose members may talk to the agent in direct
            # messages, set with `eliza dmguilds`. Empty: the owner alone.
            , dm_guilds=[]
            , polls={}
            , music={}
        )
        self.config.register_guild(rules=DEFAULT_GUILD_RULES)
        # Live MCP state lives in the manager, in memory only.
        self.mcp = MCPManager(self.config)
        # The live status resource of the harness set reads the cog state at call time.
        self.mcp.harness.status_getter = self._harness_status
        # The provider documents of the harness set: the active provider
        # answers with its resources, the ratio rides the context.
        self.mcp.harness.provider_getter = self._provider_resources
        # Long-term memory lives in Config. The harness tools let the agent control it.
        self.memory = Memory(self.config)
        # The interactive votes: a button view first, a native poll after an idle time.
        self.polls = PollManager(self._get_channel, self._discord_call, self.config)
        # The song requests: an approval embed with buttons, then the paid generation.
        self.music = SongManager(self._get_channel, self._discord_call, self.config)
        # The workspace: one folder per session in the OS temp dir, for the file tools.
        self.workspace = Workspace()
        tool_options = HarnessOptions(memory=self.memory, session_getter=self._get_session)
        tool_options.guild_getter = bot.get_guild
        tool_options.channel_getter = self._get_channel
        tool_options.bot_id_getter = lambda: bot.user.id if bot.user else None
        tool_options.bot_token_getter = lambda: bot.http.token
        tool_options.polls = self.polls
        tool_options.workspace = self.workspace
        tool_options.mcp = self.mcp
        self.harness_tools = HarnessTools(tool_options)
        # Usage stats and rate windows per scope, in Config.
        self.scope_stats = ScopeStats(self.config)
        # Conversation sessions: one per guild, one per user in DMs. Verbatim turns in memory only.
        self.history = History(self.memory)
        # Compaction and the reply engine. The cog is their provider surface
        # (chat_request, usage, model getters) until the client splits out.
        self.compactor = Compressor(self.config, self.history, self.memory, self)
        self.engine = ChatEngine(
            bot, self.config, self.history, self.memory, self.mcp, self.harness_tools, self.scope_stats,
            self.compactor, self, polls=self.polls,
        )
        # A poll event without a user message (a vote close, an idle
        # conversion) wakes the agent through the engine.
        self.polls.on_event = self._poll_trigger
        # The majority rule of a guild poll counts the speakers of the session.
        self.polls.participants_getter = self._poll_participants
        # A song event without a user message (a vote close, a generation
        # outcome) wakes the agent the same way.
        self.music.on_event = self._poll_trigger
        # The majority rule of a guild song vote counts the speakers of the session.
        self.music.participants_getter = self._poll_participants
        # The poll and song logs name a session: the same label as the
        # sessions list.
        self.polls.label_getter = self.session_label_of
        self.music.label_getter = self.session_label_of

        async def song_api_post(path, *, json_body=None, data=None, binary=False, timeout=120):
            api_key = await self.config.api_key()
            if not api_key:
                raise ChatError("auth", "The API key is not set. An admin can set it with the `eliza setkey` command.")
            return await self.provider_post(api_key, path, json_body=json_body, data=data, binary=binary, timeout=timeout)

        # The generation flow of the Venice audio API rides the cog provider surface.
        self.music.queuer = lambda body: queue_song(song_api_post, body)
        self.music.retriever = lambda model, queue_id: retrieve_song(song_api_post, model, queue_id)
        # A paid song joins the scope stats cost totals.
        self.music.cost_recorder = self._record_song_cost

    async def _poll_participants(self, session_id: int):
        """The active users of a poll session: the speakers of the current context."""
        session = self.history.sessions.get(session_id)
        return set(session.seen_users) if session is not None else set()

    async def cog_load(self) -> None:
        self.session = self._new_session()
        self.mcp.start()
        self.compactor.sweep.start()
        await self.polls.restore(self.bot.add_view)
        await self.music.restore(self.bot.add_view)
        # The janitor: folders untouched past the age cap die here and in the sweep.
        await asyncio.to_thread(self.workspace.sweep)

    async def cog_unload(self) -> None:
        self.compactor.sweep.cancel()
        self.polls.close()
        self.music.close()
        try:
            # Persist every session before the RAM state dies.
            await self.compactor.compact_all()
        finally:
            await self.mcp.close()
            if self.session:
                await self.session.close()

    #
    # Red methods
    #

    def format_help_for_context(self, ctx: commands.Context) -> str:
        """Show version in help."""
        pre_processed = super().format_help_for_context(ctx)
        return f"{pre_processed}\n\nCog Version: {self.__version__}"

    async def red_get_data_for_user(self, *, user_id: int):
        """All data stored about a user: memory, summary, stats, and rate window of the user scope."""
        return await self.config.user_from_id(user_id).all()

    async def red_delete_data_for_user(self, *, requester: str, user_id: int) -> None:
        """Delete the user scope: memory, summary, stats, rate window. Also drops the live DM session, the votes, and the workspace."""
        await self.config.user_from_id(user_id).clear()
        self.history.sessions.pop(user_id, None)
        await self.polls.drop_user(user_id)
        await self.music.drop_user(user_id)
        await asyncio.to_thread(self.workspace.drop, user_id)

    #
    # Chat API
    #

    def _new_session(self) -> aiohttp.ClientSession:
        return aiohttp.ClientSession(headers={"User-Agent": f"{USER_AGENT} v{self.__version__}"})

    def _get_session(self) -> aiohttp.ClientSession:
        """The shared HTTP session, recreated when closed."""
        if self.session is None or self.session.closed:
            self.session = self._new_session()
        return self.session

    async def _get_channel(self, channel_id: int):
        """The channel of an id: the cache first, the API on a miss. A direct message channel can be absent from the cache."""
        channel = self.bot.get_channel(channel_id)
        if channel is None:
            with contextlib.suppress(discord.NotFound, discord.Forbidden, discord.HTTPException):
                channel = await self.bot.fetch_channel(channel_id)
        return channel

    async def _user_name(self, user_id: int) -> str | None:
        """The display name of a user id: the cache first, the API on a miss, None when neither answers."""
        user = self.bot.get_user(user_id)
        if user is None:
            with contextlib.suppress(discord.NotFound, discord.Forbidden, discord.HTTPException):
                user = await self.bot.fetch_user(user_id)
        return user.display_name if user is not None else None

    async def session_label_of(self, session_id: int) -> str:
        """The readable name of a session id, for the poll and song logs.
        A live session names its scope, an unloaded id probes the channel
        first, then the user. The id stands in when neither resolves."""
        session = self.history.sessions.get(session_id)
        if session is not None and session.scope == "user":
            return session_label("user", session_id, user_name=await self._user_name(session_id))
        channel = await self._get_channel(session_id)
        if session is not None or channel is not None:
            return session_label("channel", session_id, channel=channel)
        name = await self._user_name(session_id)
        return session_label("user", session_id, user_name=name) if name else str(session_id)

    async def update_presence(self) -> None:
        """Point the Discord presence at the live sessions: the custom
        status renders one line, the sessions split by a bullet, each with
        its label, a colon, and its activity (a session that never
        reported one reads the default word). The fields share the 128
        characters of a custom status fairly — an equal set of six fields
        reads about 21 a field, and a short field hands its rest to the
        longer ones (`clip_fields`). The status turns to do-not-disturb
        once every session slot runs. The send fires only when the
        desired presence differs from the last one this cog set and a
        minute passed since that send, under the gateway presence
        limit."""
        cache_ttl = DEFAULT_CACHE_TTL
        preset = await self.current_preset()
        if preset is not None:
            cache_ttl = getattr(preset, "cache_ttl", None) or DEFAULT_CACHE_TTL
        live = [
            (session_id, session) for session_id, session in self.history.sessions.items()
            if session.idle() < cache_ttl
        ]
        status = discord.Status.dnd if len(live) >= MAX_SESSIONS else discord.Status.online
        labels = await asyncio.gather(*(self.session_label_of(session_id) for session_id, _session in live))
        # One bullet-split entry a session: the label with the activity
        # behind a colon. The fields share the text budget with the
        # separators removed first.
        fields = []
        layout = []
        for label, (_session_id, session) in zip(labels, live):
            layout.append((len(fields), len(fields) + 1))
            fields.append(label)
            fields.append(session.activity or PRESENCE_DEFAULT_ACTIVITY)
        overhead = 2 * len(layout) + len(PRESENCE_SEPARATOR) * max(len(layout) - 1, 0)
        clipped = clip_fields(fields, PRESENCE_TEXT_MAX - overhead)
        lines = [f"{clipped[name]}: {clipped[activity]}" for name, activity in layout]
        names = PRESENCE_SEPARATOR.join(lines)
        if time.monotonic() - self._presence_at < PRESENCE_MIN_SECONDS:
            return
        if self._presence_state == (status, names):
            return
        activity = discord.CustomActivity(name=names) if names else None
        await self.bot.change_presence(status=status, activity=activity)
        self._presence_state = (status, names)
        self._presence_at = time.monotonic()

    async def _rate_limits(self) -> dict:
        """The configured interaction limits per scope, 0 for unlimited."""
        return {
            "user": await self.config.limit_user()
            , "channel": await self.config.limit_channel()
            , "guild": await self.config.limit_server()
        }

    async def _base_url(self) -> str:
        return (await self.config.base_url()) or DEFAULT_PROVIDER.base_url

    async def model_name(self) -> str:
        """The configured model string. A cleared configuration falls back
        to the default of the ACTIVE provider, not the global one — a
        preset name resolves per request on providers that carry presets."""
        stored = await self.config.model_name()
        if stored:
            return stored
        preset = await self.current_preset()
        return preset.default_model() if preset is not None else DEFAULT_PROVIDER.models[0]

    async def current_preset(self):
        """The provider matching the configured base URL, or None for a custom provider."""
        return provider_for(await self._base_url())

    async def display_model(self, preset=None) -> str:
        """The configured model for display: the short preset name when the
        provider carries one for the id, else the raw id."""
        model = await self.model_name()
        if preset is None:
            preset = await self.current_preset()
        if preset is None:
            return model
        return preset.preset_name(model) or model

    async def context_length(self, preset, model: str | None = None) -> int | None:
        """The context size of a request model in tokens, None when unknown.
        model is the conversation's request model (a session override
        included); None reads the configured model."""
        if preset is None:
            return None
        return preset.context_length(model or await self.model_name())

    async def _fetch_usage(self):
        """Query the active provider usage endpoint. Return (rows, error_message)."""
        provider = provider_for(await self._base_url())
        if provider is None:
            return None, "The current provider has no known usage endpoint."
        api_key = await self.config.api_key()
        if not api_key:
            return None, "The API key is not set. Use the `eliza setkey` command first."
        if self.session is None or self.session.closed:
            self.session = self._new_session()
        rows, error = await provider.fetch_usage(self.session, api_key)
        return rows, error

    async def bundled_credits(self):
        """The bundled credit balance in credits of the Venice key, at most USAGE_CACHE_SECONDS old (the rate-limits endpoint reports it live).
           None while the provider reports no balance, the key is unset, or no answer was ever read; a failed read keeps the last value.
        """
        provider = provider_for(await self._base_url())
        getter = getattr(provider, "bundled_credits", None)
        if getter is None:
            return None
        now = time.monotonic()
        if self._credit_cache[0] and now - self._credit_cache[0] < USAGE_CACHE_SECONDS:
            return self._credit_cache[1]
        api_key = await self.config.api_key()
        if not api_key:
            return self._credit_cache[1]
        if self.session is None or self.session.closed:
            self.session = self._new_session()
        balance = await getter(self.session, api_key)
        if balance is None:
            return self._credit_cache[1]
        self._credit_cache = (now, balance)
        return balance

    async def request_song(self, session_id: int, channel_id: int, request: dict) -> str:
        """Post one song request of a native tool for approval, through the song manager."""
        return await self.music.request(session_id, channel_id, request)

    async def _record_song_cost(self, channel, user_id: int | None, cost: float) -> None:
        """Add the quoted price of one paid song generation to the scope
        stats of its conversation: the record carries no interaction, the
        request ran on a vote."""
        guild = getattr(channel, "guild", None)
        scope = Scope(channel_id=channel.id, guild_id=guild.id if guild is not None else None, user_id=user_id)
        await self.scope_stats.record_cost(scope, cost)

    async def credit_ratio_now(self):
        """The credit ratio of the bundled balance over the cycle rest:
        None while the balance or the cycle day reads unknown."""
        balance = await self.bundled_credits()
        cycle_day = await self.config.credit_cycle_day()
        if balance is None or not cycle_day:
            return None
        return credit_ratio(cycle_day, balance)

    async def media_limits(self):
        """The hourly media windows of the bundled credit ratio: the full
        windows on a healthy balance, a slide toward one generation as the
        balance runs down, and None (the tools off) under the disable band.
        A missing cycle day or an unread balance keeps the full windows:
        an unknown ratio never blocks the media tools."""
        return media_windows(await self.credit_ratio_now())

    async def media_ceilings(self):
        """The render price ceilings of the bundled credit ratio: the image
        and the edit catalog each slide from their priciest entry to their
        cheapest between the top band and the floor band of the ratio, and
        hold the cheapest under it. The song catalog rides the same slide:
        its ceiling bounds the live quote of a song request, so a low ratio
        holds the cheapest preset at its shortest song. None names no
        ceiling: a healthy balance or an unread ratio."""
        ratio = await self.credit_ratio_now()

        def ceiling(catalog: dict):
            costs = [entry["cost"] for entry in catalog.values()]
            return cost_ceiling(ratio, min(costs), max(costs))

        return {
            "image": ceiling(VENICE_IMAGE_MODELS)
          , "edit": ceiling(VENICE_EDIT_MODELS)
          , "music": ceiling(VENICE_MUSIC_MODELS)
        }

    async def decide_session_model(self, state_text: str, nsfw_allowed: bool = False) -> tuple[str | None, str | None] | None:
        """The chat preset the decision model of the active provider picks for a new
           conversation (the Venice Jev router, POST /decisions).
           None when the provider ships no routing, the key is unset, or a model
           is fixed through `setmodel`: the fixed model answers every session.
           The credit ratio scales the cost pressure of the selection (the
           balance over the paced cycle rest), and under the routing floor the
           routing stops: the configured model answers a balance that cannot
           cover the rest. The return is the pair (preset, activity): the pick
           rides the model override, the reported choice seeds the presence
           label of the session."""
        provider = provider_for(await self._base_url())
        decider = getattr(provider, "decide_model", None)
        if decider is None:
            return None
        api_key = await self.config.api_key()
        if not api_key:
            return None
        if await self.config.model_name():
            # A model fixed by the operator answers every session. The
            # environment tool still switches a conversation on its own.
            return None
        ratio = None
        cycle_day = await self.config.credit_cycle_day()
        balance = await self.bundled_credits()
        if cycle_day and balance is not None:
            ratio = credit_ratio(cycle_day, balance)
            if ratio is not None and ratio < VENICE_CREDIT_ROUTING_FLOOR:
                log.info(
                    "The chat model routing skipped: the bundled balance %.0f credits reads the ratio %.2f, under the routing floor %.2f."
                    , balance, ratio, VENICE_CREDIT_ROUTING_FLOOR,
                )
                return None
        if self.session is None or self.session.closed:
            self.session = self._new_session()
        return await decider(self.session, api_key, state_text, ratio, nsfw_allowed)

    async def _usage_rows(self):
        """The provider usage rows, cached. None when the check fails: never block on a failure."""
        now = time.monotonic()
        if self._usage_cache and now - self._usage_cache[0] < USAGE_CACHE_SECONDS:
            return self._usage_cache[1]
        rows, error = await self._fetch_usage()
        if error:
            return None
        self._usage_cache = (now, rows)
        return rows

    async def usage_exhausted(self) -> bool:
        """True only on a hard exhaustion report.

        The threshold stops new conversations before the plan is spent.
        Maintenance calls (sweep, unload compaction) keep working past the
        threshold, so sessions still compact cleanly. They stop here.
        """
        rows = await self._usage_rows()
        if not rows:
            return False
        return any(row.get("exhausted") for row in rows)

    async def usage_blocked(self):
        """Return a notice when the provider usage is over the threshold, else None."""
        threshold = await self.config.usage_threshold()
        if not threshold:
            return None
        rows = await self._usage_rows()
        if not rows:
            return None
        for row in rows:
            if row.get("exhausted"):
                return "The provider balance is exhausted. An admin can check with the `eliza usage` command."
            percent = row.get("percent")
            if percent is not None and percent >= threshold:
                return (
                    f"The provider usage is at {percent:.0f}% ({row['name']}), over the {threshold}% threshold. "
                    f"I will not use more of the allowance. An admin can check with the `eliza usage` command."
                )
        return None

    async def chat_request(self, api_key: str, payload: dict) -> dict:
        """One POST to the chat API. Return the answer data. Raise ChatError on any failure.

        A stalled connect (flaky DNS, dead route) raises a ClientError or a
        TimeoutError. Retry those like the Discord calls: 4 attempts, 4/8/16 s
        backoff. The total time budget is not one of them: a request that
        runs past it fails at once, the generation may have run (and billed)
        server-side and a retry would run it again. An HTTP error answer is
        a real reply of the API: not retried.
        The error body follows the OpenAI-style envelope `error: {code,
        message}` with an optional `contentFilter` array. The presence of
        `contentFilter` marks a provider content filter rejection, whatever
        the status code.
        A 413 raises the kind payload_too_large: a proxy refused the
        request body before the API read it.
        A 400 logs the refused request on the line after the answer.
        The request rides as JSON, and an inline image keeps its type, its size, and its hash.
        """
        if self.session is None or self.session.closed:
            self.session = self._new_session()
        base_url = await self._base_url()
        delay = 4
        for attempt in range(4):
            # The total budget rides the asyncio scope, not aiohttp: only a
            # scope expiry marks itself (expired), so the except below
            # separates the total — a request that already ran and may have
            # billed — from the sock_connect stall that retries. The scope
            # caps the whole request: a long generation on a large context
            # needs several minutes.
            scope = asyncio.timeout(900)
            try:
                async with scope, self.session.post(
                    f"{base_url}/chat/completions",
                    headers={"Authorization": f"Bearer {api_key}"},
                    json=payload,
                    # sock_connect fails a stalled connect fast so the
                    # retry probes again sooner.
                    timeout=aiohttp.ClientTimeout(total=None, sock_connect=15),
                ) as response:
                    body = await response.text()
                    try:
                        data = json.loads(body)
                    except ValueError:
                        # A 200 with a non-JSON body is opaque without the text.
                        log.warning("The API answer is not JSON (HTTP %s): %s", response.status, body[:500])
                        data = None
                    if isinstance(data, dict) and data.get("contentFilter"):
                        log.info(
                            "The API content filter rejected the request (HTTP %s): %s",
                            response.status, _error_message(data),
                        )
                        raise ChatError(
                            "content_filter",
                            "The provider content filter rejected this exchange.",
                            raw=data,
                        )
                    if response.status == 400:
                        log.warning("The API rejected the request as invalid (400) on model %s: %s", payload.get("model"), data)
                        log.warning("The request the API refused (400): %s", request_log_text(payload))
                        detail = _error_message(data) or data
                        raise ChatError(
                            "bad_request"
                            , f"The API rejected the request (400) on model {payload.get('model')}: {detail}"
                            , raw=data,
                        )
                    if response.status == 401:
                        log.warning("The API rejected the API key (401).")
                        raise ChatError(
                            "auth",
                            "The API rejected the API key (401). An admin can check it with the `eliza status` command.",
                            raw=data,
                        )
                    if response.status == 429:
                        log.warning("The API rate limit is reached (429): %s", data)
                        raise ChatError("rate_limit", "The API rate limit is reached. Try again later.", raw=data)
                    if response.status == 413:
                        # A proxy in front of the API answers the status with
                        # a page, not the JSON envelope: the body text names
                        # the cause when the envelope is absent.
                        detail = _error_message(data) or data or body[:200]
                        log.warning("The API refused the request as too large (413) on model %s: %s", payload.get("model"), detail)
                        raise ChatError(
                            "payload_too_large"
                            , f"The API refused the request as too large (HTTP 413): {detail}"
                            , raw=data,
                        )
                    if response.status != 200 or not data:
                        log.warning("The API request failed (HTTP %s): %s", response.status, data if data is not None else body[:500])
                        detail = _error_message(data) or data or body[:200]
                        raise ChatError("http", f"The API returned an error (HTTP {response.status}): {detail}", raw=data)
                    return data
            except (aiohttp.ClientError, asyncio.TimeoutError) as e:
                if isinstance(e, asyncio.TimeoutError) and scope.expired():
                    log.warning("The API request ran past its 900 s time budget.")
                    raise ChatError(
                        "connection"
                        , "The request ran past its 900 s time budget without an answer."
                        , raw=e,
                    ) from e
                if attempt == 3:
                    log.warning("The API request failed after %d attempts: %s: %s", attempt + 1, type(e).__name__, e)
                    raise ChatError("connection", f"The connection to the API failed: {type(e).__name__}: {e}", raw=e) from e
                log.info("The API request failed, attempt %d: %s: %s", attempt + 1, type(e).__name__, e)
                await asyncio.sleep(delay)
                delay *= 2

    async def provider_post(self, api_key: str, path: str, *, json_body=None, data=None, binary=False, timeout=120) -> tuple[dict | bytes, dict]:
        """One POST to a REST path of the chat provider, for the native tools
        of a provider (the Venice augment set). Return the JSON answer and
        the response headers (a case-insensitive mapping) as a tuple; with
        binary=True a non-JSON 200 answer returns the raw bytes instead
        (an image endpoint). timeout is the total cap of one attempt: the
        120 s default fits the augment scrape, an image render passes the
        inference-grade cap of chat_request. Raise ChatError on any
        failure: the caller owns the error text. Connect-level failures
        retry like chat_request; the total time budget does not — the call
        may have run and billed server-side, a retry would run it again."""
        if self.session is None or self.session.closed:
            self.session = self._new_session()
        base_url = await self._base_url()
        delay = 4
        for attempt in range(4):
            # The total budget rides the asyncio scope, not aiohttp: only a
            # scope expiry marks itself (expired), so the except below
            # separates the total — a call that already ran and may have
            # billed — from the sock_connect stall that retries.
            scope = asyncio.timeout(timeout)
            try:
                async with scope, self.session.post(
                    f"{base_url}{path}",
                    headers={"Authorization": f"Bearer {api_key}"},
                    json=json_body,
                    data=data,
                    # sock_connect fails a stalled connect fast so the
                    # retry probes again sooner.
                    timeout=aiohttp.ClientTimeout(total=None, sock_connect=15),
                ) as response:
                    raw = await response.read()
                    body = raw.decode("utf-8", "replace")
                    try:
                        parsed = json.loads(body)
                    except ValueError:
                        parsed = None
                    if response.status == 200:
                        if binary and parsed is None:
                            # A binary answer (an image endpoint): the bytes
                            # and the headers carry everything.
                            return raw, response.headers
                        if isinstance(parsed, dict):
                            return parsed, response.headers
                    detail = error_detail(parsed, body)
                    if response.status == 401:
                        log.warning("The provider rejected the API key (401) at %s.", path)
                        raise ChatError(
                            "auth",
                            "The API rejected the API key (401). An admin can check it with the `eliza status` command.",
                            raw=parsed,
                        )
                    if response.status == 429:
                        raise ChatError("rate_limit", "The API rate limit is reached. Try again later.", raw=parsed)
                    if response.status == 402:
                        raise ChatError(
                            "http",
                            "The provider balance is insufficient for this call (HTTP 402). An admin can check with the `eliza usage` command.",
                            raw=parsed,
                        )
                    log.warning("The provider endpoint %s failed (HTTP %s): %s", path, response.status, detail)
                    raise ChatError(
                        "http",
                        f"The provider endpoint {path} returned an error (HTTP {response.status}): {detail}",
                        raw=parsed,
                    )
            except (aiohttp.ClientError, asyncio.TimeoutError) as e:
                if isinstance(e, asyncio.TimeoutError) and scope.expired():
                    log.warning("The provider endpoint %s ran past its %d s time budget.", path, timeout)
                    raise ChatError(
                        "connection"
                        , f"The request ran past its {timeout} s time budget without an answer."
                        , raw=e,
                    ) from e
                if attempt == 3:
                    log.warning("The provider endpoint %s failed after %d attempts: %s: %s", path, attempt + 1, type(e).__name__, e)
                    raise ChatError("connection", f"The connection to the API failed: {type(e).__name__}: {e}", raw=e) from e
                log.info("The provider endpoint %s failed, attempt %d: %s: %s", path, attempt + 1, type(e).__name__, e)
                await asyncio.sleep(delay)
                delay *= 2

    @staticmethod
    def message_of(data: dict) -> dict | None:
        """The message of the first choice, or None on a non-standard answer."""
        choices = data.get("choices") or []
        if not choices:
            return None
        return choices[0].get("message")

    async def _provider_resources(self, session_id: int | None = None):
        """The active provider and the live context of its resource builds:
        the credit ratio drives the enable states of the render catalogs."""
        provider = await self.current_preset()
        if provider is None:
            return None
        return provider, {"ratio": await self.credit_ratio_now()}

    async def _harness_status(self, session_id: int | None = None) -> str:
        """The body of the `harness:///status.md` resource: the live harness status.

        Every value is read at call time, so the resource answers with the
        state of the moment. session_id is the session that reads: the
        context section reports it, the session counts cover every live one.
        The status holds no session labels: a speaker of one server must not
        read the channel names of another.
        """
        preset = await self.current_preset()
        reading = self.history.sessions.get(session_id) if session_id is not None else None
        # The size budget of the reading conversation, its override included:
        # the same window the compaction trigger uses.
        context_tokens = await self.context_length(
            preset, reading.model_override if reading is not None else None
        )
        cache_ttl = getattr(preset, "cache_ttl", None) or DEFAULT_CACHE_TTL
        stamp = f"{datetime.now(timezone.utc):{MESSAGE_TIME_FORMAT}}"
        if context_tokens:
            budget = int(context_tokens * CONTEXT_FILL)
            context_line = (
                f"- Context: {context_tokens:,} tokens, known for this model. "
                f"The history compacts at {budget:,} tokens."
            )
        else:
            budget = HISTORY_MAX_TOKENS
            context_line = (
                f"- Context: unknown for this model. The harness budgets the history at "
                f"{HISTORY_MAX_TOKENS:,} tokens, about {HISTORY_MAX_CHARS:,} characters."
            )
        vision_model = getattr(preset, "vision_model", None)
        # A conversation model with vision sees the images itself: the
        # reading session's model decides the vision line, an override
        # included.
        request_model = (reading.model_override if reading is not None and reading.model_override else None) or await self.model_name()
        sees_images = (
            preset is not None
            and preset.resolve_model(request_model) in (getattr(preset, "vision_models", None) or set())
        )
        model_display = (preset.preset_name(await self.model_name()) or await self.model_name()) if preset is not None else await self.model_name()
        fixed = bool(await self.config.model_name())
        router = getattr(preset, "decide_model", None) is not None if preset is not None else False
        mode = (
            "fixed" if fixed
            else "auto: the decision routing picks each conversation" if router
            else "auto: the provider default"
        )
        if reading is not None and reading.model_override:
            override = (preset.preset_name(reading.model_override) or reading.model_override) if preset is not None else reading.model_override
            model_display = f"{model_display} (this conversation: {override})"
        lines = [
            "# Harness status"
            , f"Read at {stamp}. The values change with the next exchange."
            , ""
            , "## Provider"
            , f"- Provider: {preset.name if preset is not None else 'custom'} — {await self._base_url()}"
            , f"- Model: {model_display} ({mode})"
            , context_line
        ]
        if sees_images:
            lines.append(
                "- Vision: this conversation's model sees the images itself. "
                "Message attachments join the context as images, and `analyze_image` reads an image "
                "straight into the conversation: no other model answers between."
            )
        elif vision_model:
            lines.append(f"- Vision: available. `analyze_image` answers through the model `{vision_model}`.")
        else:
            lines.append("- Vision: not available. This provider ships no `analyze_image` tool.")
        lines.append(
            f"- Context expiry: a context idle for {cache_ttl} s or more rebuilds on the next message. "
            f"Idle compaction starts at {int(cache_ttl * COMPACTION_AT)} s."
        )
        session = reading
        if session is not None:
            turns = max(len(session.messages) - 1, 0)
            estimate = session.size // CHARS_PER_TOKEN
            used = session.last_prompt_tokens or estimate
            basis = "measured" if session.last_prompt_tokens else "estimated from the characters"
            lines += [
                ""
                , "## Context of this conversation"
                , f"- Turns kept verbatim: {turns}. Context size: {session.size:,} characters, about {estimate:,} tokens."
                , f"- About {used / budget:.1%} of the {budget:,}-token compaction budget ({basis})."
                , f"- Idle: {int(session.idle())} s."
            ]
        active = sum(1 for other in self.history.sessions.values() if other.idle() < cache_ttl)
        idle = len(self.history.sessions) - active
        lines += [
            ""
            , "## Sessions"
            , f"- Live sessions: {len(self.history.sessions)} of {MAX_SESSIONS}, {active} active, {idle} idle."
        ]
        threshold = await self.config.usage_threshold()
        lines += ["", "## Usage allowance"]
        if threshold:
            lines.append(f"- The throttle stops new replies at {threshold}% of a provider limit.")
        else:
            lines.append("- The usage throttle is off.")
        rows = await self._usage_rows()
        if not rows:
            lines.append("- No usage data: the provider has no known usage endpoint, or the check failed.")
        else:
            for row in rows:
                if row.get("properties"):
                    joined = ", ".join(f"{label} {value}" for label, value in row["properties"].items())
                    lines.append(f"- {row['name']}: {joined}")
                    continue
                parts = []
                if row.get("used") is not None and row.get("limit"):
                    parts.append(f"{row['used']:,} of {row['limit']:,}")
                if row.get("percent") is not None:
                    parts.append(f"{row['percent']:.1f}% used")
                if row.get("reset"):
                    reset = row["reset"]
                    if isinstance(reset, (int, float)):
                        parts.append(f"resets {datetime.fromtimestamp(reset, timezone.utc):{MESSAGE_TIME_FORMAT}}")
                    else:
                        parts.append(f"resets {reset}")
                if row.get("text"):
                    parts.append(row["text"])
                if threshold and row.get("percent") is not None and row["percent"] >= threshold:
                    parts.append("over the throttle")
                lines.append(f"- {row['name']}: " + ", ".join(parts) if parts else f"- {row['name']}")
            cycle_day = await self.config.credit_cycle_day()
            if hasattr(preset, "bundled_credits") and cycle_day:
                # The fixed cycle day names the next refill of the bundled allowance.
                lines.append(f"- The bundled allowance resets {next_refill(cycle_day):{MESSAGE_TIME_FORMAT}}.")
        limits = await self._rate_limits()
        lines += [
            ""
            , "## Limits"
            , f"- Interactions per hour: user {limits['user']}, channel {limits['channel']}, server {limits['guild']}. "
              "A limit of 0 is off. The bot owner is unlimited."
        ]
        if preset is not None and hasattr(preset, "bundled_credits"):
            # The media windows ride the bundled credits of the provider: an
            # active provider without them carries no media policy to report.
            windows = await self.media_limits()
            ratio = await self.credit_ratio_now()
            if windows is None:
                lines.append(
                    f"- Media generations: off. The credit ratio {ratio:.2f} sits under {MEDIA_DISABLE_AT}."
                )
            else:
                lines.append(f"- Media generations per hour: user {windows['user']}, channel {windows['channel']}.")
                if ratio is None:
                    lines.append("- The credit ratio reads unknown, the full windows hold.")
                else:
                    lines.append(
                        f"- The windows derive from the bundled credit ratio: {ratio:.2f} now "
                        f"(the balance over the cycle rest). The full windows hold at {MEDIA_LIMIT_AT} and above, "
                        f"they slide to one generation at {MEDIA_LIMIT_FLOOR}, one per hour holds "
                        f"to {MEDIA_DISABLE_AT}, and under it they turn off."
                    )
        if session is not None:
            stats = await self.scope_stats.get(session.scope, session_id)
            rate = await self.scope_stats.rate(session.scope, session_id)
            limit = limits.get(session.scope) or 0
            window = f"{rate.get('count', 0)} of {limit} this hour" if limit else "unlimited"
            lines.append(
                f"- This {'channel' if session.scope == 'channel' else 'user'} scope: "
                f"{stats.get('messages', 0):,} messages, {stats.get('prompt_tokens', 0):,} input tokens, "
                f"{stats.get('completion_tokens', 0):,} output tokens, {stats.get('cached_tokens', 0):,} cached. "
                f"Interactions: {window}."
            )
        servers = await self.config.mcp_servers()
        lines += [
            ""
            , "## MCP"
            , f"- Servers: {len(servers)} configured, {len(self.mcp.extra_servers)} from the provider, "
              f"{self.mcp.connected_count()} connected, {self.mcp.tool_count()} tools."
        ]
        return "\n".join(lines)

    #
    # Listener
    #

    async def _discord_call(self, action, what: str):
        """Run one Discord API call, retrying transient failures (DNS, connection, 5xx).

        discord.py already retries a 5xx answer a few times: a failure that
        reaches the cog exhausted them, so the retry waits longer. Returns
        None when every attempt fails. Permanent errors (4xx) raise.
        """
        delay = 4
        for attempt in range(4):
            try:
                return await action()
            except (aiohttp.ClientError, asyncio.TimeoutError, discord.DiscordServerError) as e:
                if attempt == 3:
                    log.warning("%s failed after %d attempts: %s", what, attempt + 1, e)
                    return None
                await asyncio.sleep(delay)
                delay *= 2

    async def _speech_transcription(self, message: discord.Message, incoming: IncomingMessage) -> None:
        """Turn the audio of a textless message into speech for the reply.

        The transcription endpoint of the active provider reads every audio
        attachment under the size cap. The answer posts as an embed reply:
        a bot reply keeps the message it answers out of the history views,
        so the audio leaves no empty poke, and the embed itself carries the
        speech back with its speaker (speech_embed_line of tools.base).
        The text then rides the reply in place of the audio. A message with
        text of its own keeps the audio as a plain attachment, and so does
        every audio the provider cannot read (no endpoint, over the size
        cap). A failed call posts the failure as a notice reply and leaves
        the message as it was.
        """
        raw = message.content
        if self.bot.user is not None:
            for form in (f"<@{self.bot.user.id}>", f"<@!{self.bot.user.id}>"):
                raw = raw.replace(form, " ")
        if raw.strip():
            # Text of its own: the audio stays a plain attachment.
            return
        provider = provider_for(await self._base_url())
        if provider is None or provider.speech_model is None:
            return
        audios = [
            a for a in message.attachments
            if is_audio_attachment(a) and a.size <= TRANSCRIBE_MAX_BYTES
        ]
        if not audios:
            return
        api_key = await self.config.api_key()
        texts = []
        duration = 0.0
        try:
            for attachment in audios:
                request = provider.speech_request(
                    await attachment.read(), attachment.filename, attachment.content_type
                )
                if request is None:
                    continue
                path, form = request
                data, _headers = await self.provider_post(api_key, path, data=form, timeout=300)
                texts.append(str(data.get("text") or "").strip())
                if isinstance(data.get("duration"), (int, float)):
                    duration += data["duration"]
        except (ChatError, aiohttp.ClientError, asyncio.TimeoutError, discord.DiscordServerError, discord.HTTPException) as e:
            log.warning("The audio transcription failed: %s", e)
            await self._discord_call(
                lambda: message.reply(
                    f"⚠️ The audio transcription failed: {e}",
                    mention_author=False, allowed_mentions=discord.AllowedMentions.none(),
                )
                , "The transcription failure notice"
            )
            return
        speech = "\n".join(texts).strip() or "(no speech detected)"
        await self._discord_call(
            lambda: message.reply(
                embed=speech_embed(message.author, message.created_at, speech, duration, provider.speech_model)
                , mention_author=False, allowed_mentions=discord.AllowedMentions.none(),
            )
            , "The speech transcription"
        )
        # The speech replaces the audio: the model reads the text, and the
        # transcribed files leave the attachment list.
        incoming.content = speech
        transcribed = {a.id for a in audios}
        incoming.attachments = [
            (a.filename, a.content_type, a.url)
            for a in message.attachments if a.id not in transcribed
        ]

    async def _dm_allowed(self, user) -> bool:
        """Whether a direct message author may reach the agent: a member of
        at least one guild of the enabled list. The owner needs no guild, the
        caller holds that bypass. The member lookup reads the guild caches,
        which hold the members through the startup chunking of Red."""
        for guild_id in await self.config.dm_guilds() or ():
            guild = self.bot.get_guild(int(guild_id))
            if guild is not None and guild.get_member(user.id) is not None:
                return True
        return False

    @commands.Cog.listener()
    async def on_message(self, message: discord.Message) -> None:
        if self.bot.user is not None and message.author.id == self.bot.user.id:
            return
        is_dm = message.guild is None
        # Direct user mention only: mentioned_in also matches @everyone pings.
        mentioned = self.bot.user is not None and self.bot.user in message.mentions
        if message.author.bot:
            # Another bot reaches the agent in a server only: a direct
            # mention, or a reply to a message of the agent.
            if is_dm:
                return
            resolved = message.reference.resolved if message.type == discord.MessageType.reply and message.reference else None
            answered = (
                isinstance(resolved, discord.Message)
                and self.bot.user is not None
                and resolved.author.id == self.bot.user.id
            )
            if not (mentioned or answered):
                return
        elif not (is_dm or mentioned):
            return
        # Skip real commands only. get_valid_prefixes contains the mention forms
        # with a trailing space, so "@Bot hello" looks like a prefix match. Only
        # get_context knows whether a command name follows the prefix.
        ctx = await self.bot.get_context(message)
        if ctx.valid:
            return
        is_owner = await self.bot.is_owner(message.author)
        if is_dm and not is_owner and not await self._dm_allowed(message.author):
            # A direct message of a stranger never reaches the agent: the
            # reply says so, the log names the reason.
            log.info(
                "The direct message of %s was refused: no enabled guild holds the user."
                , message.author.display_name
            )
            await self._discord_call(
                lambda: message.reply(
                    "🔒 I only talk in direct messages with the members of a server my owner enabled. "
                    "Speak to me in a server instead."
                    , mention_author=False, allowed_mentions=discord.AllowedMentions.none(),
                )
                , "The direct message gate notice",
            )
            return
        if self._closed:
            # Closed for maintenance: the messages the agent would answer get
            # the notice as a direct reply, everything else stays ignored.
            await self._discord_call(
                lambda: message.reply(
                    "🛠️ The agent is currently under maintenance. Sorry — it will be back shortly.",
                    mention_author=False, allowed_mentions=discord.AllowedMentions.none(),
                ),
                "The maintenance notice",
            )
            return
        expiry = self._filter_timeouts.get(message.author.id, 0)
        if expiry > time.monotonic():
            # The message is not processed. The reply tells the user and marks
            # the message: the backfill keeps a message the bot answered out
            # of the context.
            left = int((expiry - time.monotonic() + 59) // 60)
            await self._discord_call(
                lambda: message.reply(
                    f"⏳ You are timed out after a content filter rejection. {left} minutes left.",
                    mention_author=False, allowed_mentions=discord.AllowedMentions.none(),
                ),
                "The timeout notice",
            )
            return
        content = message.content
        # The name users address the bot by: the guild nickname when set, else the account name.
        bot_name = self.bot.user.name if self.bot.user else "Eliza"
        if message.guild is not None and message.guild.me is not None:
            bot_name = message.guild.me.display_name
        # Replace the bot mention with the bot name: removing it would leave a hole in the sentence.
        # `<@!id>` is the legacy nickname-mention form. Replace covers every occurrence, not only a leading one.
        bare_mention = False
        if self.bot.user is not None:
            # Test on the raw content: after the replace, a bare mention and a typed bot name look the same.
            bare_mention = content.strip() in (f"<@{self.bot.user.id}>", f"<@!{self.bot.user.id}>")
            for form in (f"<@{self.bot.user.id}>", f"<@!{self.bot.user.id}>"):
                content = content.replace(form, bot_name)
        content = content.strip()
        attachments = [(a.filename, a.content_type, a.url) for a in message.attachments]
        if (not content or bare_mention) and not attachments:
            # An empty poke still reaches the agent: history and memory give it meaning.
            content = "(poke: the user sent an empty message)"
        guild_id = message.guild.id if message.guild else None
        # The arrival line of the log: the message and its conversation.
        # The decision line of a fresh session names the same label.
        label = (
            session_label("channel", message.channel.id, channel=message.channel)
            if guild_id is not None
            else session_label("user", message.author.id, user_name=message.author.display_name)
        )
        log.info("on_message -> %s in %s: %s", message.author.display_name, label, _log_snippet(content))
        incoming = IncomingMessage(
            channel_id=message.channel.id
            , content=content
            , guild_id=guild_id
            , user_id=message.author.id
            , bot_name=bot_name
            , user_name=message.author.display_name
            , is_owner=is_owner
            , message_id=message.id
            , attachments=attachments
        )
        # A reply to a bot never pings: a mention-reactive bot would loop with the agent.
        mentions = discord.AllowedMentions.none() if message.author.bot else discord.AllowedMentions.all()
        # The bot owner is unlimited. Every other user counts against the per-scope limits.
        if not is_owner:
            refused = await self.scope_stats.check_and_count(
                incoming.scope
                , limits=await self._rate_limits()
            )
            if refused:
                await self._discord_call(
                    lambda: message.channel.send(refused, allowed_mentions=discord.AllowedMentions.none()), "The rate-limit notice"
                )
                return
        async with contextlib.AsyncExitStack() as stack:
            # The typing indicator is cosmetic: a transient Discord failure
            # on it must not skip the reply. Answer without the indicator then.
            with contextlib.suppress(aiohttp.ClientError, asyncio.TimeoutError, discord.HTTPException):
                await stack.enter_async_context(message.channel.typing())
            # The speech of a textless audio message joins before the reply
            # builds, under the typing indicator: the model answers the
            # text, not the file it cannot hear.
            await self._speech_transcription(message, incoming)
            try:
                await self._stream_reply(
                    message.channel
                    , self.engine.generate_reply(incoming)
                    , mentions
                    , tag=str(message.id)
                )
            except ChatError as e:
                # The API error reaches the user as a notice, the raw provider answer in a code block.
                # Both parts clip: a giant error body never kills the notice itself.
                raw = e.raw
                if isinstance(raw, (dict, list)):
                    raw = json.dumps(raw, ensure_ascii=False)
                detail = f"\n```\n{_log_snippet(str(raw), ERROR_NOTICE_MAX_CHARS)}\n```" if raw else ""
                notice = f"⚠️ {_log_snippet(str(e), ERROR_NOTICE_MAX_CHARS)}{detail}"
                if e.kind == "content_filter" and not is_owner:
                    now = time.monotonic()
                    self._filter_timeouts = {uid: expiry for uid, expiry in self._filter_timeouts.items() if expiry > now}
                    self._filter_timeouts[message.author.id] = now + FILTER_TIMEOUT
                    notice += f"\nYou are on a {FILTER_TIMEOUT // 60}-minute timeout."
                # The notice answers the message directly: the agent only posts
                # plainly, so a bot reply marks a filtered exchange. The backfill
                # keeps the notice and the message it answers out of the context.
                await self._discord_call(
                    lambda: message.reply(notice, mention_author=False, allowed_mentions=discord.AllowedMentions.none()),
                    "The error notice",
                )
                return
            except Exception:
                # An unexpected failure still answers: discord.py only logs a
                # listener exception, the user would see silence otherwise.
                log.exception("The reply failed for message %s:", message.id)
                await self._discord_call(
                    lambda: message.reply(
                        "⚠️ The reply failed with an internal error. The bot log has the traceback.",
                        mention_author=False, allowed_mentions=discord.AllowedMentions.none(),
                    ),
                    "The failure notice",
                )
                return

    async def _sync_pages(self, channel, sent: list, text: str, previous: str, mentions: discord.AllowedMentions, *, final: bool, base: int = 0) -> tuple[bool, bool]:
        """Edit or send the pages that changed since previous. Caps the inline pages.

        base is the index of the first message of the current block: a
        file posted mid-reply seals the messages before it, and the next
        block maps its pages to the messages after base. Returns (alive,
        overflow): alive False on a permanent send failure, overflow True
        when the text has more pages than the inline cap. A sealed page
        never changes, so in practice only the last page is edited and
        the rest are sends.
        """
        pages = paginate(text, old_content=previous or None, final=final)
        overflow = len(pages) > LONG_REPLY_MAX_PAGES
        for index, page in enumerate(pages[:LONG_REPLY_MAX_PAGES]):
            if not page.updated:
                continue
            # The agent may mention: its answer is the sender's intent.
            slot = base + index
            try:
                if slot < len(sent):
                    result = await self._discord_call(
                        lambda: sent[slot].edit(content=page.content, allowed_mentions=mentions),
                        "The reply page edit",
                    )
                else:
                    result = await self._discord_call(
                        lambda: channel.send(page.content, allowed_mentions=mentions),
                        "The reply page send",
                    )
            except discord.HTTPException as e:
                log.warning("The reply page post failed permanently: %s", e)
                return False, overflow
            if result is None:
                return False, overflow
            if slot >= len(sent):
                sent.append(result)
        return True, overflow

    async def _post_overflow_file(self, channel, text: str, tag: str, mentions: discord.AllowedMentions, part: int) -> bool:
        """The overflow file of one spilled text block. True when the file
        reached the channel, False after the failure note."""
        name = f"eliza-reply-{tag}.txt" if part <= 1 else f"eliza-reply-{tag}-{part}.txt"
        file = discord.File(io.BytesIO(text.encode("utf-8")), filename=name)
        try:
            result = await self._discord_call(
                lambda: channel.send("[...] the answer continues in the attached file", file=file, allowed_mentions=mentions),
                "The reply file send",
            )
        except discord.HTTPException as e:
            log.warning("The reply file send failed permanently: %s", e)
            result = None
        if result is not None:
            return True
        with contextlib.suppress(discord.HTTPException):
            await self._discord_call(
                lambda: channel.send("[...] the answer continues, but the file upload failed", allowed_mentions=mentions),
                "The reply page send",
            )
        return False

    async def _stream_reply(self, channel, segments, mentions: discord.AllowedMentions, *, tag: str) -> tuple[bool, bool]:
        """Post the segments of a reply as they arrive: the open page is edited, full pages stay.

        A file a tool posts mid-reply seals the open block: Discord
        renders the attachments of a message under its text, so an edit
        after the file would move the newer text above it. The next text
        starts a fresh block of messages below the file. A block that
        spills past the inline cap closes with its own text file at its
        place in the reply. Returns
        (yielded, posted): yielded when the agent produced any text,
        posted when at least one message reached the channel. A
        permanent send failure stops the posting, but the segments are
        drained to the end: the session record and the lock need the
        full run.
        """
        sent: list[discord.Message] = []
        block: list[str] = []
        previous = ""
        base = 0
        posts = channel_post_count(channel.id)
        alive = True
        spilled = False
        overflow_files = 0
        posted = False
        yielded = False

        async def close_block() -> None:
            """Close the open block: flush its held-back fences into the
            pages, post its overflow file, reset for the next block."""
            nonlocal alive, base, previous, block, spilled, overflow_files, posted
            if block and alive:
                text = "\n\n".join(block)
                alive, spilled_now = await self._sync_pages(channel, sent, text, previous, mentions, final=True, base=base)
                if alive and (spilled or spilled_now):
                    overflow_files += 1
                    if await self._post_overflow_file(channel, text, tag, mentions, overflow_files):
                        posted = True
            base = len(sent)
            previous = ""
            block = []
            spilled = False

        async for segment in segments:
            yielded = True
            media = channel_post_count(channel.id)
            if media != posts:
                # A tool posted a file below the open block: the block
                # closes here, the next text starts below the file.
                posts = media
                await close_block()
            block.append(segment)
            if alive:
                text = "\n\n".join(block)
                alive, spilled_now = await self._sync_pages(channel, sent, text, previous, mentions, final=False, base=base)
                spilled = spilled or spilled_now
                if alive:
                    previous = text
        if not yielded:
            return False, False
        await close_block()
        return True, posted or bool(sent)

    @commands.Cog.listener()
    async def on_raw_poll_vote_add(self, payload: discord.RawPollVoteActionEvent) -> None:
        """A vote on a native poll: the majority rule can end it early."""
        await self.polls.native_vote(payload.message_id, payload.user_id, True)

    @commands.Cog.listener()
    async def on_raw_poll_vote_remove(self, payload: discord.RawPollVoteActionEvent) -> None:
        """A retracted native poll vote updates the tracked voters."""
        await self.polls.native_vote(payload.message_id, payload.user_id, False)

    async def _poll_trigger(self, session_id: int, channel, harness_text: str, *, tag: str | None = None) -> tuple[bool, bool] | None:
        """
        A harness event without a user message (a poll close, a song outcome, a poke) wakes the agent: the harness text in, the reply posted.
        The tag names the overflow file of the reply, and None reads the poll tag.
        Returns (yielded, posted) of the reply, or None when the maintenance state or a failure stopped it.
        """
        if self._closed:
            return None
        guild = getattr(channel, "guild", None)
        user = getattr(channel, "recipient", None) if guild is None else None
        async with contextlib.AsyncExitStack() as stack:
            # The typing indicator is cosmetic: its failure must not skip the reply.
            with contextlib.suppress(aiohttp.ClientError, asyncio.TimeoutError, discord.HTTPException):
                await stack.enter_async_context(channel.typing())
            try:
                yielded, posted = await self._stream_reply(
                    channel
                    , self.engine.generate_reply(IncomingMessage(
                        channel_id=channel.id
                        , content=harness_text
                        , guild_id=guild.id if guild is not None else None
                        , user_id=user.id if user is not None else None
                        , bot_name=self.bot.user.name if self.bot.user else "Eliza"
                        , user_name=user.display_name if user is not None else None
                        , is_owner=user is not None and await self.bot.is_owner(user)
                    ))
                    , discord.AllowedMentions.all()
                    , tag=tag or f"poll-{session_id}"
                )
            except Exception:
                log.exception("The harness trigger reply failed for channel %s:", channel.id)
                return None
        if not yielded:
            # The agent chose the no-reply tag on a harness event.
            log.info("The harness trigger of session %s got a no-reply answer.", session_id)
            return False, False
        return True, posted

    async def _command_reply(self, ctx: commands.Context, text: str) -> None:
        """
        Answer a command as a reply to its message, with no mention.
        The agent only posts plainly, so the backfill keeps a bot reply out of the context.
        """
        await ctx.reply(text, mention_author=False, allowed_mentions=discord.AllowedMentions.none())

    #
    # Admin commands
    #

    @commands.group(name="eliza", invoke_without_command=True)
    async def eliza_group(self, ctx: commands.Context) -> None:
        """AgentEliza settings."""
        await ctx.send_help()

    @eliza_group.command(name="setkey")
    @commands.admin()
    async def eliza_setkey(self, ctx: commands.Context, api_key: str) -> None:
        """Set the API key of the chat provider. The command message is deleted to protect the key."""
        await self.config.api_key.set(api_key)
        with contextlib.suppress(discord.HTTPException):
            await ctx.message.delete()
        await ctx.send("The API key has been set. Check it with the `eliza status` command.")

    @eliza_group.command(name="seturl")
    @commands.admin()
    async def eliza_seturl(self, ctx: commands.Context, *, target: str) -> None:
        """Set the chat API: a provider name from `eliza providers`, or a base URL. Use `clear` to reset."""
        if target.lower() == "clear":
            await self.config.base_url.clear()
            await self.config.model_name.clear()
            await ctx.send(f"The provider has been reset to the default: `{DEFAULT_PROVIDER.base_url}`, model `{DEFAULT_PROVIDER.models[0]}`.")
            return
        preset = provider_named(target)
        if preset is not None:
            await self.config.base_url.set(preset.base_url)
            # The provider switch clears the model: the default of the new
            # provider resolves per request, and the decision routing runs.
            default = preset.default_model()
            await self.config.model_name.clear()
            await ctx.send(
                f"Provider set to **{preset.name}**: `{preset.base_url}`, model `{preset.preset_name(default) or default}` (the default, auto). "
                f"Check it with the `eliza status` command."
            )
            return
        base_url = target.rstrip("/")
        await self.config.base_url.set(base_url)
        await ctx.send(f"The API base URL has been set to `{base_url}`. Check it with the `eliza status` command.")

    @eliza_group.command(name="providers")
    @commands.admin()
    async def eliza_providers(self, ctx: commands.Context) -> None:
        """List the known provider presets. The first model of each list is the default.
        Models marked (vision) accept image input."""
        lines = []
        for p in PROVIDERS:
            vision = set(getattr(p, "vision_models", None) or ())
            names = [f"`{m}` (vision)" if m in vision else f"`{m}`" for m in p.models]
            line = f"**{p.name}** — `{p.base_url}`\nModels: {', '.join(names)}"
            presets = p.preset_menu()
            if presets:
                line += f"\nPresets: {', '.join(presets)}"
            lines.append(line)
        embed = discord.Embed(
            title="Providers",
            description="\n".join(lines),
            color=await ctx.embed_colour(),
        )
        await ctx.send(embed=embed)

    @eliza_group.command(name="setmodel")
    @commands.admin()
    async def eliza_setmodel(self, ctx: commands.Context, model_name: str) -> None:
        """Set the model the agent uses: every conversation answers on it, the decision routing stays off. Known names come from the provider list, others are allowed. Use `clear` to reset."""
        if model_name.lower() == "clear":
            await self.config.model_name.clear()
            # The default of the ACTIVE provider, not the global one.
            preset = await self.current_preset()
            default = preset.default_model() if preset is not None else DEFAULT_PROVIDER.models[0]
            display = preset.preset_name(default) or default if preset is not None else default
            await ctx.send(
                f"The model has been reset to the default: `{display}`. "
                "The decision routing is back on: a fresh conversation asks for its preset again."
            )
            return
        preset = await self.current_preset()
        # A preset name of the provider stores as the name itself: the
        # request-time resolution maps it to the model id, and to the 18+
        # variant of the preset behind the gate.
        if preset is not None and preset.resolve_model(model_name) != model_name:
            await self.config.model_name.set(model_name)
            variant = " It loads its 18+ variant in conversations behind the 18+ gate." if preset.request_model(model_name, nsfw=True) != preset.request_model(model_name) else ""
            await ctx.send(
                f"The model has been fixed to the preset `{model_name}`.{variant} "
                "The decision routing stays off until `eliza setmodel clear`. "
                "Check it with the `eliza status` command."
            )
            return
        await self.config.model_name.set(model_name)
        if preset is not None and model_name not in preset.models:
            known = ", ".join(f"`{m}`" for m in preset.models)
            await ctx.send(
                f"The model has been fixed to `{model_name}`. It is not in the known list for this provider: {known}. "
                f"The API decides if it works. The decision routing stays off until `eliza setmodel clear`."
            )
            return
        await ctx.send(
            f"The model has been fixed to `{model_name}`. "
            "The decision routing stays off until `eliza setmodel clear`. "
            "Check it with the `eliza status` command."
        )

    @eliza_group.command(name="status")
    @commands.admin()
    async def eliza_status(self, ctx: commands.Context) -> None:
        """Check the connection to the chat API with the configured key."""
        preset = await self.current_preset()
        api_key = await self.config.api_key()
        if not api_key:
            await ctx.send("The API key is not set. Use the `eliza setkey` command first.")
            return
        if self.session is None or self.session.closed:
            self.session = self._new_session()
        base_url = await self._base_url()
        model_name = await self.model_name()
        await ctx.channel.typing()
        try:
            async with self.session.get(
                f"{base_url}/models",
                headers={"Authorization": f"Bearer {api_key}"},
                timeout=aiohttp.ClientTimeout(total=30),
            ) as response:
                try:
                    data = await response.json(content_type=None)
                except Exception:
                    data = None
        except (aiohttp.ClientError, asyncio.TimeoutError) as e:
            embed = discord.Embed(
                title="Chat API status",
                description=f"Connection failed: {e}",
                color=discord.Color.red(),
            )
            await ctx.send(embed=embed)
            return
        if response.status == 200 and data:
            models = [entry.get("id", "?") for entry in data.get("data", [])]
            # A preset name resolves to its model id for the list check.
            check = preset.request_model(model_name) if preset is not None else model_name
            description = (
                f"Connection OK. {len(models)} models available.\n"
                f"Configured model: `{preset.preset_name(check) or model_name}` "
                f"({'available' if check in models else 'NOT in the model list'})"
            )
            color = discord.Color.green() if check in models else discord.Color.orange()
        elif response.status == 401:
            description = "The API key was rejected (401). Set a valid key with the `eliza setkey` command."
            color = discord.Color.red()
        else:
            description = f"Unexpected answer (HTTP {response.status}): {data}"
            color = discord.Color.orange()
        servers = await self.config.mcp_servers()
        description += (
            f"\nMCP servers: {len(servers)} configured, "
            f"{self.mcp.connected_count()} connected, {self.mcp.tool_count()} tools."
        )
        if self._closed:
            description += "\n**The agent is closed.** Reload the cog to start Eliza again."
        cache_ttl = getattr(preset, "cache_ttl", None) or DEFAULT_CACHE_TTL
        active = sum(1 for session in self.history.sessions.values() if session.idle() < cache_ttl)
        description += f"\nActive sessions: {active} of {MAX_SESSIONS}"
        idle = len(self.history.sessions) - active
        if idle:
            description += f", {idle} idle"
        description += "."
        errored = sum(1 for session in self.history.sessions.values() if session.error)
        if errored:
            description += f"\nSessions with a compaction error: {errored}."
        embed = discord.Embed(title="Chat API status", description=description, color=color)
        embed.set_footer(text=f"Endpoint: {base_url} | Model: {preset.preset_name(model_name) or model_name if preset is not None else model_name}")
        await ctx.send(embed=embed)

    @eliza_group.command(name="usage")
    @commands.admin()
    async def eliza_usage(self, ctx: commands.Context) -> None:
        """Show the remaining quota of the current provider, when it has a usage endpoint."""
        await ctx.channel.typing()
        rows, error = await self._fetch_usage()
        if error:
            await ctx.send(error)
            return
        if not rows:
            await ctx.send("The usage endpoint returned no data.")
            return
        embed = discord.Embed(title="Provider usage", color=await ctx.embed_colour())
        for row in rows:
            # One labeled property per line: the provider properties first,
            # the generic window fields after, the flat text as a fallback.
            entries = [f"{label}: {value}" for label, value in (row.get("properties") or {}).items()]
            if row.get("used") is not None and row.get("limit"):
                entries.append(f"used: {row['used']:,} / {row['limit']:,}")
            if row.get("percent") is not None:
                entries.append(f"{row['percent']:.1f}% used")
            if row.get("reset"):
                reset = row["reset"]
                entries.append(f"resets <t:{reset}:R>" if isinstance(reset, int) else f"resets {reset}")
            if not entries and row.get("text"):
                entries.append(row["text"])
            embed.add_field(name=row["name"], value="\n".join(entries) if entries else "—", inline=False)
        cycle_day = await self.config.credit_cycle_day()
        if hasattr(provider_for(await self._base_url()), "bundled_credits") and cycle_day:
            # The ratio and the next refill read against the fixed cycle day.
            ratio = await self.credit_ratio_now()
            if ratio is None:
                reading = "unknown (no balance read)"
            elif ratio < 1.0:
                reading = f"{ratio:.2f} (short by {1.0 - ratio:.2f})"
            else:
                reading = f"{ratio:.2f} (+{ratio - 1.0:.2f} surplus)"
            embed.add_field(name="Credit ratio", value=reading, inline=False)
            refill = int(next_refill(cycle_day).timestamp())
            embed.add_field(name="Bundled refill", value=f"<t:{refill}:F> (<t:{refill}:R>)", inline=False)
        await ctx.send(embed=embed)

    @eliza_group.command(name="setthreshold")
    @commands.admin()
    async def eliza_setthreshold(self, ctx: commands.Context, percent: int) -> None:
        """Set the usage percent where the cog stops answering. 0 disables the throttle."""
        if not 0 <= percent <= 100:
            await ctx.send("Give a percent between 0 and 100. 0 disables the throttle.")
            return
        await self.config.usage_threshold.set(percent)
        if percent == 0:
            await ctx.send("The usage throttle is disabled.")
        else:
            await ctx.send(f"The cog stops answering when a provider limit reaches {percent}%.")

    @eliza_group.command(name="setcycleday")
    @commands.admin()
    async def eliza_setcycleday(self, ctx: commands.Context, value: str) -> None:
        """Set the day of the month the Venice bundled credit cycle restarts: a number from 1 to 31.
           The shorter months clamp the day to their end. The guild song gate paces the live balance of the rate-limits endpoint against the cycle,
           and `eliza usage` names the next refill. `setcycleday clear` removes it.
        """
        if value.lower() == "clear":
            await self.config.credit_cycle_day.set(0)
            await ctx.send("The credit cycle day is removed. The guild song gate stays off.")
            return
        if not value.strip().isdigit() or not 1 <= int(value) <= 31:
            await ctx.send("Give the day of the month as a number from 1 to 31. Example: `setcycleday 3`.")
            return
        cycle_day = int(value)
        await self.config.credit_cycle_day.set(cycle_day)
        refill = int(next_refill(cycle_day).timestamp())
        await ctx.send(
            f"The bundled credit cycle restarts on day {cycle_day} of each month. "
            f"The next reset lands <t:{refill}:F> (<t:{refill}:R>)."
        )

    @eliza_group.group(name="dmguilds")
    @commands.is_owner()
    async def dmguilds_group(self, ctx: commands.Context) -> None:
        """Manage the guilds whose members may talk to the agent in direct messages."""
        await ctx.send_help()

    @dmguilds_group.command(name="add")
    async def dmguilds_add(self, ctx: commands.Context, guild_id: int | None = None) -> None:
        """Enable direct message access for the members of one guild.
           Run the command inside the guild, or pass the guild id anywhere."""
        target = self.bot.get_guild(guild_id) if guild_id is not None else ctx.guild
        if target is None:
            await ctx.send("The bot joined no guild with that id. Run the command in the guild, or pass the id of a joined guild.")
            return
        guilds = list(await self.config.dm_guilds())
        if target.id in guilds:
            await ctx.send(f"The members of {target.name} already talk to the agent in direct messages.")
            return
        guilds.append(target.id)
        await self.config.dm_guilds.set(guilds)
        await ctx.send(f"The members of {target.name} may now talk to the agent in direct messages.")

    @dmguilds_group.command(name="remove")
    async def dmguilds_remove(self, ctx: commands.Context, guild_id: int | None = None) -> None:
        """Disable direct message access for one guild.
           Run the command inside the guild, or pass the guild id anywhere."""
        target_id = guild_id if guild_id is not None else (ctx.guild.id if ctx.guild is not None else None)
        if target_id is None:
            await ctx.send("Run the command in a guild, or pass the guild id.")
            return
        guilds = list(await self.config.dm_guilds())
        if target_id not in guilds:
            await ctx.send(f"The guild {target_id} carries no direct message access.")
            return
        guilds.remove(target_id)
        await self.config.dm_guilds.set(guilds)
        guild = self.bot.get_guild(target_id)
        name = guild.name if guild is not None else str(target_id)
        await ctx.send(f"The members of {name} no longer talk to the agent in direct messages.")

    @dmguilds_group.command(name="clear")
    async def dmguilds_clear(self, ctx: commands.Context) -> None:
        """Empty the list: only the owner talks to the agent in direct messages."""
        await self.config.dm_guilds.set([])
        await ctx.send("The direct message guild list is empty. Only the owner talks to the agent in direct messages.")

    @dmguilds_group.command(name="list")
    async def dmguilds_list(self, ctx: commands.Context) -> None:
        """Show the guilds whose members may talk to the agent in direct messages."""
        guilds = list(await self.config.dm_guilds())
        if not guilds:
            await ctx.send("No guild is enabled. Only the owner talks to the agent in direct messages.")
            return
        lines = []
        for gid in guilds:
            guild = self.bot.get_guild(int(gid))
            lines.append(f"- {guild.name} (`{gid}`)" if guild is not None else f"- `{gid}` (the bot left this guild)")
        await ctx.send("The members of these guilds may talk to the agent in direct messages:\n" + "\n".join(lines))

    @eliza_group.command(name="forgetme")
    async def eliza_forgetme(self, ctx: commands.Context) -> None:
        """Delete your own user memory and summary, and drop your direct-message session.

        Touches only your user scope. Facts about you inside the shared
        server or channel memory stay, and your messages inside a server
        session stay until its next compaction.
        """
        await self.memory.clear("user", ctx.author.id)
        await self.memory.store_summary("user", ctx.author.id, "")
        self.history.sessions.pop(ctx.author.id, None)
        await asyncio.to_thread(self.workspace.drop, ctx.author.id)
        await ctx.send("Your user memory and summary are cleared, and your direct-message session was dropped.")

    @eliza_group.command(name="getrules")
    async def eliza_getrules(self, ctx: commands.Context) -> None:
        """Print the rules text included in the system prompt of this context: the server rules in a server, the direct-message rules in a direct message.

        Open to every user: the rules join the system prompt of every answer.
        """
        if ctx.guild is None:
            header = "Direct-message rules:"
            text = await self.config.dm_rules()
        else:
            header = "Server rules:"
            text = await self.config.guild(ctx.guild).rules()
        for page in paginate(f"{header}\n{text}"):
            await ctx.send(page.content, allowed_mentions=discord.AllowedMentions.none())

    @eliza_group.command(name="setrules")
    @commands.admin()
    async def eliza_setrules(self, ctx: commands.Context, *, text: str) -> None:
        """Set the server rules included in the system prompt of this server. `clear` resets to the default.

        The rules load at the start of the next context of the server session.
        """
        if ctx.guild is None:
            await ctx.send("Use this command in a server. The direct-message rules are owner-only: `setdmrules`.")
            return
        if text.lower() == "clear":
            await self.config.guild(ctx.guild).rules.clear()
            await ctx.send("The server rules are reset to the default.")
            return
        if len(text) > RULES_MAX_CHARS:
            await ctx.send(f"The rules are too long: {len(text)} characters, over the {RULES_MAX_CHARS} limit.")
            return
        await self.config.guild(ctx.guild).rules.set(text)
        await ctx.send("The server rules are set. They load at the start of the next context.")

    @eliza_group.command(name="setdmrules")
    @commands.is_owner()
    async def eliza_setdmrules(self, ctx: commands.Context, *, text: str) -> None:
        """Set the user rules of the direct-message system prompt. `clear` resets to the default. Owner only."""
        if text.lower() == "clear":
            await self.config.dm_rules.clear()
            await ctx.send("The direct-message rules are reset to the default.")
            return
        if len(text) > RULES_MAX_CHARS:
            await ctx.send(f"The rules are too long: {len(text)} characters, over the {RULES_MAX_CHARS} limit.")
            return
        await self.config.dm_rules.set(text)
        await ctx.send("The direct-message rules are set. They load at the start of the next context.")

    @eliza_group.group(name="sessions", invoke_without_command=True)
    @commands.admin()
    async def eliza_sessions(self, ctx: commands.Context) -> None:
        """List and close the live conversation sessions."""
        await ctx.send_help()

    @eliza_sessions.command(name="list")
    async def sessions_list(self, ctx: commands.Context) -> None:
        """List the live sessions: server and channel in a guild, the user of a direct message, with the usage stats of the scope."""
        if not self.history.sessions:
            note = "No live sessions."
            if self._closed:
                note += " The agent is closed. Reload the cog to start Eliza again."
            await ctx.send(note)
            return
        preset = await self.current_preset()
        cache_ttl = getattr(preset, "cache_ttl", None) or DEFAULT_CACHE_TTL
        limits = await self._rate_limits()
        lines = []
        recent_first = sorted(self.history.sessions.items(), key=lambda item: item[1].last_active, reverse=True)
        for session_id, session in recent_first:
            if session.scope == "channel":
                channel = await self._get_channel(session_id)
                label = session_label(session.scope, session_id, channel=channel)
                scope = "channel"
            else:
                label = session_label(session.scope, session_id, user_name=await self._user_name(session_id))
                scope = "user"
            idle = session.idle()
            state = "active" if idle < cache_ttl else f"idle {int(idle // 60)} min"
            stats = await self.scope_stats.get(scope, session_id)
            rate = await self.scope_stats.rate(scope, session_id)
            limit = limits.get(scope) or 0
            window = f"{rate.get('count', 0)}/{limit} this hour" if limit else "unlimited"
            lines.append(
                f"**{label}** ({state}) — {stats.get('messages', 0)} messages, "
                f"{stats.get('prompt_tokens', 0):,} input tokens, "
                f"{stats.get('completion_tokens', 0):,} output tokens, "
                f"{stats.get('cached_tokens', 0):,} cached. Interactions: {window}."
            )
        embed = discord.Embed(
            title="Sessions",
            description="\n".join(lines),
            color=await ctx.embed_colour(),
        )
        await ctx.send(embed=embed)

    @eliza_sessions.command(name="close")
    async def sessions_close(self, ctx: commands.Context) -> None:
        """Close the agent: compact and drop every session, then hold for maintenance until the cog is reloaded.

        Every session is summarized and the summary persists, like on a cog
        unload. The agent then starts no new session: a message it would
        answer gets the maintenance notice as a direct reply. A cog reload
        starts the agent again.
        """
        if self._closed:
            await ctx.send("The agent is already closed. Reload the cog to start it again.")
            return
        # Closed first: no new reply starts while the compaction runs.
        self._closed = True
        count = len(self.history.sessions)
        await self.compactor.compact_all()
        self.history.sessions.clear()
        await asyncio.to_thread(self.workspace.drop_all)
        await ctx.send(
            f"The agent is closed. {count} session(s) compacted and dropped. "
            "Messages get the maintenance notice until the cog is reloaded."
        )

    @eliza_group.command(name="poke")
    @commands.is_owner()
    async def eliza_poke(self, ctx: commands.Context, channel_or_user: discord.TextChannel | discord.User, *, message: str) -> None:
        """Wake the agent of a channel or of a direct-message conversation with a harness instruction. Owner only.

        The message reaches the agent as a `[harness]` block, with no user message, and the reply posts in the conversation of the target.
        A channel reads its id, its mention, or its exact name.
        A user reads a mention, an id, a username, or a global name, and the agent answers in the direct messages of that user.
        """
        if self._closed:
            await self._command_reply(ctx, "The agent is closed. Reload the cog to start it again.")
            return
        if isinstance(channel_or_user, discord.TextChannel):
            # A channel target rides the session of the channel.
            place = channel_or_user
            session_id = channel_or_user.id
            where = channel_or_user.mention
            label = session_label("channel", session_id, channel=channel_or_user)
        else:
            # A user target rides the direct-message session of that user.
            # The conversation opens when the bot holds no channel with the user.
            user = channel_or_user
            try:
                place = user.dm_channel or await user.create_dm()
            except discord.HTTPException:
                log.warning("The direct message conversation with user %s did not open.", user.id, exc_info=True)
                await self._command_reply(ctx, f"The direct message conversation with {user.display_name} did not open. The bot log has the details.")
                return
            session_id = user.id
            where = f"the direct messages of {user.display_name}"
            label = session_label("user", session_id, user_name=user.display_name)
        log.info("poke -> %s: %s", label, _log_snippet(message))
        await self._command_reply(ctx, f"The agent in {where} wakes with the instruction.")
        result = await self._poll_trigger(
            session_id, place, f"[harness] {message.strip()} [/harness]", tag=f"poke-{ctx.message.id}"
        )
        if result is None:
            # A failure: the harness trigger logged its traceback.
            note = f"The agent in {where} did not run the instruction. The bot log has the details."
        elif not result[0]:
            note = f"The agent in {where} read the instruction and chose to stay silent."
        elif not result[1]:
            note = f"The agent in {where} answered, but no message reached the conversation."
        else:
            return
        await self._command_reply(ctx, note)

    @eliza_group.group(name="memory", invoke_without_command=True)
    async def eliza_memory(self, ctx: commands.Context) -> None:
        """Inspect and clear the long-term memory and summaries per scope.

        `show` is open to every user: admins see every scope, other users
        see only their own user scope. `clear` is admin-only.
        """
        await ctx.send_help()

    @eliza_memory.command(name="show")
    async def memory_show(self, ctx: commands.Context, scope: str = "all", member: discord.Member = None) -> None:
        """Show the memory and summary of a scope: server, channel, user, or all (the default).

        Admins see every scope and every member. Other users see only their
        own user scope.
        """
        scope = scope.lower()
        if scope not in ("server", "channel", "user", "all"):
            await ctx.send("Give a scope: `server`, `channel`, `user`, or `all`.")
            return
        if isinstance(ctx.author, discord.Member):
            admin = await is_admin_or_superior(self.bot, ctx.author)
        else:
            # A direct message has a User: only the owner sees more than the user scope.
            admin = await self.bot.is_owner(ctx.author)
        if not admin:
            if (member is not None and member != ctx.author) or scope not in ("user", "all"):
                await ctx.send("You can only see your own user memory. Use `eliza memory show user`.")
                return
            scope = "user"
        targets = []
        if scope in ("server", "all") and ctx.guild is not None:
            targets.append(("guild", ctx.guild.id, "Server"))
        if scope in ("channel", "all"):
            targets.append(("channel", ctx.channel.id, "Channel"))
        if scope in ("user", "all"):
            user = member or ctx.author
            targets.append(("user", user.id, f"User {user}"))
        if not targets:
            await ctx.send("No matching scope here. A direct message has only the channel and user scopes.")
            return
        lines = []
        for internal, scope_id, label in targets:
            memory = await self.memory.read(internal, scope_id)
            summary = await self.memory.read_summary(internal, scope_id)
            updated = await self.memory.last_updated(internal, scope_id)
            stamp = f" (updated <t:{updated}:R>)" if updated else ""
            lines.append(f"## {label} memory{stamp}\n{memory or '(empty)'}")
            lines.append(f"## {label} summary\n{summary or '(empty)'}")
        for page in paginate("\n\n".join(lines)):
            await ctx.send(page.content, allowed_mentions=discord.AllowedMentions.none())

    @eliza_memory.command(name="clear")
    @commands.admin()
    async def memory_clear(self, ctx: commands.Context, scope: str, member: discord.Member = None) -> None:
        """Clear the memory and the summary of one scope, and drop its live session."""
        internal = {"server": "guild", "channel": "channel", "user": "user"}.get(scope.lower())
        if internal is None:
            await ctx.send("Give a scope: `server`, `channel`, or `user`.")
            return
        if internal == "guild":
            if ctx.guild is None:
                await ctx.send("No server in a direct message.")
                return
            scope_id = ctx.guild.id
        elif internal == "channel":
            scope_id = ctx.channel.id
        else:
            scope_id = (member or ctx.author).id
        await self.memory.clear(internal, scope_id)
        await self.memory.store_summary(internal, scope_id, "")
        # Snowflakes are unique across Discord entities: a live session under this id can only
        # belong to this scope. Dropping it starts the next reply with a fresh context.
        self.history.sessions.pop(scope_id, None)
        if internal == "guild":
            # Sessions live per channel: drop every live session of this server.
            for channel in [*ctx.guild.text_channels, *ctx.guild.threads]:
                self.history.sessions.pop(channel.id, None)
        await ctx.send(f"The {scope.lower()} memory and summary are cleared.")

    @eliza_group.command(name="setlimit")
    @commands.admin()
    async def eliza_setlimit(self, ctx: commands.Context, scope: str, count: int) -> None:
        """Set the interaction limit per hour of a scope: user, channel, or server. 0 for unlimited."""
        setting = {
            "user": self.config.limit_user,
            "channel": self.config.limit_channel,
            "server": self.config.limit_server,
        }.get(scope.lower())
        if setting is None:
            await ctx.send("Give a scope: `user`, `channel`, or `server`.")
            return
        if count < 0:
            await ctx.send("Give a count of 0 or more. 0 disables the limit.")
            return
        await setting.set(count)
        if count == 0:
            await ctx.send(f"The {scope.lower()} interaction limit is disabled.")
        else:
            await ctx.send(f"The {scope.lower()} interaction limit is now {count} per hour.")

    @eliza_group.command(name="stats")
    @commands.admin()
    async def eliza_stats(self, ctx: commands.Context, member: discord.Member = None) -> None:
        """Show the usage stats and rate windows of the current server, channel, and user.

        The bot owner also sees the top known costs across every server and user scope."""
        targets = [("channel", ctx.channel.id, "Channel")]
        if ctx.guild is not None:
            targets.insert(0, ("guild", ctx.guild.id, "Server"))
        user = member or ctx.author
        targets.append(("user", user.id, f"User {user}"))
        limits = await self._rate_limits()
        lines = []
        for internal, scope_id, label in targets:
            stats = await self.scope_stats.get(internal, scope_id)
            rate = await self.scope_stats.rate(internal, scope_id)
            limit = limits.get(internal) or 0
            window = f"{rate.get('count', 0)}/{limit} this hour" if limit else "unlimited"
            cost = stats.get("cost") or 0
            cost_text = ""
            if cost:
                month_cost = (stats.get("cost_months") or {}).get(month_key(), 0)
                cost_text = f" Cost: {cost:.2f} total, {month_cost:.2f} this month."
            media_bits = []
            for key, word in (("images", "image"), ("inpaints", "inpaint"), ("music", "song")):
                count = stats.get(key) or 0
                if count:
                    media_bits.append(f"{count:,} {word}{'s' if count != 1 else ''}")
            media_text = f" Media: {', '.join(media_bits)}." if media_bits else ""
            calls = stats.get("tool_calls") or 0
            calls_text = f" Tool calls: {calls:,}." if calls else ""
            lines.append(
                f"**{label}** — {stats.get('messages', 0)} messages, "
                f"{stats.get('prompt_tokens', 0):,} input tokens, "
                f"{stats.get('completion_tokens', 0):,} output tokens, "
                f"{stats.get('cached_tokens', 0):,} cached.{media_text}{calls_text}{cost_text} Interactions: {window}."
            )
        if await self.bot.is_owner(ctx.author):
            top = await self.scope_stats.top_costs()
            if top:
                lines.append("")
                lines.append("**Top known costs** — servers and users across the bot:")
                for place, (scope, scope_id, cost) in enumerate(top, 1):
                    if scope == "guild":
                        guild = self.bot.get_guild(scope_id)
                        label = f"Server {guild.name}" if guild else f"Server {scope_id}"
                    else:
                        known = self.bot.get_user(scope_id)
                        label = f"User {known}" if known else f"User <@{scope_id}>"
                    lines.append(f"{place}. {label} — {cost:.2f}")
        embed = discord.Embed(
            title="Usage stats",
            description="\n".join(lines),
            color=await ctx.embed_colour(),
        )
        await ctx.send(embed=embed)

    @eliza_group.group(name="mcp", invoke_without_command=True)
    @commands.admin()
    async def eliza_mcp(self, ctx: commands.Context) -> None:
        """Manage the MCP servers the agent can use."""
        await ctx.send_help()

    @eliza_mcp.command(name="add")
    async def mcp_add(self, ctx: commands.Context, name: str, target: str, *headers: str) -> None:
        """Add an MCP server. The target must be an http(s) URL of a remote server. Local commands are not allowed.
        Extra `Header: value` arguments ride every request to the server. The command message is
        deleted when headers are given, to protect the values."""
        if not self.mcp.available:
            await ctx.send("The `mcp` package is not installed. Reinstall the cog so its requirements are installed.")
            return
        if not MCP_SERVER_NAME_RE.match(name):
            await ctx.send(
                "The name must match `^[a-zA-Z0-9_-]{1,32}$`. "
                "Tools are exposed as `<name>__<tool>` and the API limits tool names."
            )
            return
        if not target.startswith(("http://", "https://")):
            await ctx.send("Only web-based MCP servers are allowed: the target must be an http(s) URL.")
            return
        parsed = {}
        for header in headers:
            head, sep, value = header.partition(":")
            head, value = head.strip(), value.strip()
            if not sep or not head or not value:
                await ctx.send("Each header must be a `Header: value` pair, quoted so it stays one argument.")
                return
            if "\r" in header or "\n" in header:
                await ctx.send("A header must fit on one line.")
                return
            parsed[head] = value
        spec = {"transport": "http", "url": target, "command": "", "args": []}
        if parsed:
            spec["headers"] = parsed
        await self.mcp.close_server(name)
        async with self.config.mcp_servers() as servers:
            servers[name] = spec
        if parsed:
            with contextlib.suppress(discord.HTTPException):
                await ctx.message.delete()
        await ctx.send(
            f"MCP server `{name}` saved ({spec['transport']}"
            + (f", {len(parsed)} headers" if parsed else "")
            + f"). It connects on first use. Check it with `{ctx.prefix}eliza mcp list`."
        )

    @eliza_mcp.command(name="remove")
    async def mcp_remove(self, ctx: commands.Context, name: str) -> None:
        """Remove an MCP server and close its session."""
        async with self.config.mcp_servers() as servers:
            if name not in servers:
                await ctx.send(f"No MCP server named `{name}`.")
                return
            del servers[name]
        await self.mcp.close_server(name)
        await ctx.send(f"MCP server `{name}` removed.")

    @eliza_mcp.command(name="list")
    async def mcp_list(self, ctx: commands.Context) -> None:
        """List the configured MCP servers and their state."""
        servers = await self.config.mcp_servers()
        if not servers:
            await ctx.send(f"No MCP servers configured. Add one with `{ctx.prefix}eliza mcp add`.")
            return
        lines = []
        for name, spec in servers.items():
            if spec["transport"] == "http":
                target = spec["url"]
            else:
                target = " ".join([spec["command"], *spec.get("args", [])])
            connection = self.mcp.connections.get(name)
            state = connection.state if connection else "idle"
            extra = f", {len(spec['headers'])} headers" if spec.get("headers") else ""
            lines.append(f"**{name}** ({spec['transport']}{extra}) `{target}` — {state}")
        embed = discord.Embed(
            title="MCP servers",
            description="\n".join(lines),
            color=await ctx.embed_colour(),
        )
        await ctx.send(embed=embed)
