import asyncio
import contextlib
import time

# Assumed provider prompt-cache lifetime when the provider documents none.
# 5 minutes gives a user time to type a reply. A provider overrides this
# with its `cache_ttl` class attribute once the real value is known.
DEFAULT_CACHE_TTL = 300
# The sweeper compacts a session at this fraction of the cache lifetime,
# while the provider prompt cache is still warm for the summarization call.
# 0.8 of 5 minutes is 4 minutes.
COMPACTION_AT = 0.8
# Fallback context assumption for a model with no known context size:
# 256K tokens, of which the history gets about half. A known context size
# (provider context_lengths) replaces this with the CONTEXT_FILL fraction.
CONTEXT_TOKENS = 256_000
CHARS_PER_TOKEN = 4
# The real token count is the trigger when the API reports one. The
# character count is the fallback.
HISTORY_MAX_TOKENS = CONTEXT_TOKENS // 2
HISTORY_MAX_CHARS = CONTEXT_TOKENS // 2 * CHARS_PER_TOKEN
# Fraction of a known model context the session may fill before compaction.
CONTEXT_FILL = 0.8
# Cap of the rolling summary text.
SUMMARY_MAX_CHARS = 4000
# The char-estimate weight of one image part of a vision turn: about 2000
# tokens at the 4-chars-per-token convention. It stands in only when the
# provider reports no token counts.
HISTORY_IMAGE_CHARS = 8_000

# The harness request that asks for the summary. The summarization call
# sends it to the API as its last user message. It never rides the context
# of a reply: the stored summary enters as the compaction exchange below.
# Harness messages use the same square-bracket tags as the memory notes.
COMPACT_REQUEST = (
    "[harness] condense this conversation into a short summary. "
    "Keep names, facts, decisions, and open questions. Drop small talk. "
    "Keep the character of the exchange too: the tone, the mood of each person, "
    "the state of the relationship, and the shared references that give the conversation continuity. "
    "When the conversation holds a summary from an earlier condense, merge its content into the new summary. [/harness]"
)
# The user turn that opens the compaction exchange. The agent answer that
# follows is the stored summary. It is a record of the past exchange, never
# a task to run.
SUMMARY_NOTE = (
    "[harness] The conversation resumes an earlier session. "
    "The answer below is your summary of it. "
    "Read it as your own record of what was already said and done, "
    "and continue the conversation from it. [/harness]"
)
# Context backfill target of a fresh session: recent channel messages from
# Discord. eliza.py scans the channel history for them.
BACKFILL_MESSAGES = 16
# Cap of the wait for the session lock. 30 minutes is far above the
# longest reply or compaction: a wait that long means something is
# seriously wrong, and the waiter fails with TimeoutError instead of
# deadlocking.
LOCK_ACQUIRE_TIMEOUT = 1800


@contextlib.asynccontextmanager
async def _acquire(lock: asyncio.Lock):
    """One lock acquisition with the timeout. The held section is not timed."""
    async with asyncio.timeout(LOCK_ACQUIRE_TIMEOUT):
        await lock.acquire()
    try:
        yield
    finally:
        lock.release()
# Recent turns kept verbatim through a compaction: as many as the backfill
# restores on a fresh session.
COMPACTION_KEEP_TURNS = BACKFILL_MESSAGES


def session_label(scope: str, session_id: int, *, channel=None, user_name: str | None = None) -> str:
    """The readable name of a session: the channel of a guild conversation,
    the user of a direct message. The id stands in when no name resolves.
    The sessions list and the log lines share this one format."""
    if scope == "channel":
        if channel is not None and getattr(channel, "guild", None) is not None:
            return f"#{channel.name} — {channel.guild.name}"
        return f"channel {session_id}"
    if user_name:
        return f"DM — {user_name}"
    return f"DM — user {session_id}"


async def session_log_label(getter, session_id: int) -> str:
    """The readable session name of a log line, through the getter of the
    cog: the id until the cog wires the getter, and the id again when the
    getter fails or answers empty."""
    if getter is None:
        return str(session_id)
    try:
        return await getter(session_id) or str(session_id)
    except Exception:
        return str(session_id)


def clip_fields(fields: list, budget: int) -> list:
    """The fields cut to share one character budget fairly: fields of an
    equal length read the equal share (the budget over their count, the
    128 of a presence over six fields lands near 21 a field), and a field
    shorter than its share hands the rest to the longer ones. A set that
    fits the budget returns unchanged."""
    if sum(len(field) for field in fields) <= budget:
        return list(fields)
    kept = [None] * len(fields)
    remaining = max(budget, 0)
    order = sorted(range(len(fields)), key=lambda index: len(fields[index]))
    pending = len(order)
    for index in order:
        fair = remaining // pending if pending else 0
        take = min(len(fields[index]), fair)
        kept[index] = fields[index][:take]
        remaining -= take
        pending -= 1
    return kept


class Session:
    """One conversation context: a guild session, or the DM session of a user.

    messages[0] is the system message of the context: the system prompt
    and the memory blocks. It is written when the context starts and
    rebuilt only when the context expires (idle past the cache lifetime)
    or after a compaction. The rest of messages holds the turns kept
    verbatim. Tool exchanges (the assistant calls and the tool results) and
    the reasoning fields stay in the turns until a compaction summarizes
    them. The summary joins the context as a turn, not in the system
    message: inject_summary places it after the system message as the
    compaction exchange, so a rebuilt context keeps it without repeating it. size counts the characters of
    all messages, not their number: many small messages and a few giant
    ones do not cost the same context. scope is the Memory scope the
    session belongs to: guild, or user for a DM. summary is the condensed
    form of the compacted turns; it persists in the Memory store of the
    scope, so a reboot loses only the verbatim turns, never the summary.
    seen_users tracks the users with an injected memory note in this
    context, so the note appears once per user per context. last_prompt_tokens
    is the real prompt size of the last API answer, 0 when unknown.
    reroute marks a capacity compaction: the next message asks the decision
    routing for its preset again, the fresh summary moves with no condense.
    """

    def __init__(self, scope: str):
        self.scope = scope
        self.messages = []
        self.size = 0
        self.last_active = 0.0
        self.summary = ""
        self.seen_users = set()
        # The real prompt size of the last API answer, 0 when unknown.
        self.last_prompt_tokens = 0
        # One chat request per session at a time: replies, compactions, and the sweeper queue on it.
        self.lock = asyncio.Lock()
        # Stamp of the last compaction, so the sweeper does not re-fire on an idle session.
        self.last_compaction = 0.0
        # True after a capacity compaction: the next message re-routes the model.
        self.reroute = False
        # The last compaction error, None when the last compaction worked.
        self.error = None
        # Consecutive compaction failures and the monotonic time the sweeper
        # may retry: a failed compaction backs off instead of firing each loop.
        self.compaction_failures = 0
        self.compaction_retry_at = 0.0
        # A temporary chat model override for this conversation, set by a
        # native provider tool. None answers with the configured model. The
        # override survives a context restart and dies with the session.
        self.model_override = None
        # The activity name the agent reports through the set_activity
        # tool, None before the first report. The Discord presence names it
        # beside the session label.
        self.activity = None
        # The render price ceilings the media tool descriptors froze at the
        # context start, None before the first freeze. The descriptors hold
        # them for the context lifetime, so the tool list stays stable and
        # the prompt cache holds. The handlers check the live ceiling.
        self.render_ceilings = None

    def acquire(self):
        """The session lock with a timeout on the wait.

        The wait caps at LOCK_ACQUIRE_TIMEOUT (30 minutes), far above the
        longest reply or compaction: a timeout means something is
        seriously wrong, and the waiter fails with TimeoutError instead of
        deadlocking. The held section is not timed.
        """
        return _acquire(self.lock)

    def start_context(self, system_text: str) -> None:
        """Open or refresh the context: replace the system message, keep the turns."""
        turns = self.messages[1:] if self.messages else []
        self.messages = [{"role": "system", "content": system_text}, *turns]
        self.size = len(system_text) + sum(self._size_of(message) for message in turns)
        self.seen_users.clear()
        self.touch()

    def append(self, role: str, content) -> None:
        """Store one simple turn. The content may hold parts (a vision turn:
        text and image parts), so the size routes through _size_of."""
        message = {"role": role, "content": content}
        self.messages.append(message)
        self.size += self._size_of(message)
        self.touch()

    @staticmethod
    def _size_of(message: dict) -> int:
        """The size of one turn: the content, plus the reasoning when the turn
        keeps it. A content array (a vision turn) counts the text parts by
        length and each image part at HISTORY_IMAGE_CHARS: an image bills the
        provider as image tokens, not characters, so a fixed stand-in keeps
        the fallback trigger honest. The real prompt token count of the API
        answer takes precedence when the provider reports one."""
        content = message.get("content") or ""
        if isinstance(content, list):
            size = sum(
                (len(part.get("text") or "") if part.get("type") == "text" else HISTORY_IMAGE_CHARS)
                for part in content if isinstance(part, dict)
            )
        else:
            size = len(content)
        return size + len(message.get("reasoning_content") or "") + len(message.get("reasoning") or "")

    def append_message(self, message: dict) -> None:
        """Store one turn as the API sent it: role, content, and the extra fields (tool calls, reasoning)."""
        self.messages.append(message)
        self.size += self._size_of(message)
        self.touch()

    def touch(self) -> None:
        self.last_active = time.monotonic()

    def idle(self) -> float:
        """Seconds since the last activity."""
        return time.monotonic() - self.last_active

    def plan_compaction(self, keep: int = COMPACTION_KEEP_TURNS):
        """The block a compaction unloads: the turns after the system message, minus the recent tail.

        The compaction request still holds the whole session, so the summary
        covers the kept tail too: a kept turn can leave later without another
        compaction. The boundary never splits a tool exchange: a tool result
        without its call breaks the next request. The boundary moves back to
        the exchange start.
        """
        if len(self.messages) <= 1 + keep:
            return []
        cut = len(self.messages) - keep
        # The turn at the cut is the first kept one: a tool result there
        # would lose its call. keep 0 cuts at the end, where no turn sits.
        while cut > 1 and cut < len(self.messages) and self.messages[cut].get("role") == "tool":
            cut -= 1
        if cut <= 1:
            return []
        return self.messages[1:cut]

    def inject_summary(self) -> None:
        """Place the summary into the turns as the compaction exchange, after the system message."""
        trace = [
            {"role": "user", "content": SUMMARY_NOTE},
            {"role": "assistant", "content": self.summary},
        ]
        self.messages[1:1] = trace
        self.size += sum(self._size_of(turn) for turn in trace)

    def apply_compaction(self, summary: str, dropped: int) -> None:
        """Drop the summarized turns and store the summary.

        Turns that arrived after the plan stay in the session. The real
        prompt token count is unknown again until the next answer. The
        compaction is activity too: the idle clock restarts from it.
        """
        dropped = min(dropped, len(self.messages) - 1)
        self.messages = self.messages[:1] + self.messages[1 + dropped:]
        self.size = sum(self._size_of(message) for message in self.messages)
        self.summary = summary
        self.seen_users.clear()
        self.last_compaction = self.last_active = time.monotonic()
        self.last_prompt_tokens = 0

    def drop_turns(self) -> None:
        """Drop every turn of the context and keep the system message.

        The provider refused the whole context as too large, so no condense of it can run.
        The stored summary stays: the caller injects it as on a fresh session.
        The real prompt size reads unknown again, and the memory notes of the users join the next context.
        """
        self.messages = self.messages[:1]
        self.size = self._size_of(self.messages[0]) if self.messages else 0
        self.seen_users.clear()
        self.last_prompt_tokens = 0
        self.touch()


class History:
    """The conversation sessions of the AgentEliza cog, in memory only.

    Holds the Memory reference so a new session reads back its persisted
    summary on creation.
    """

    def __init__(self, memory):
        self.sessions: dict[int, Session] = {}
        self.memory = memory

    async def get(self, session_id: int, scope: str) -> Session:
        """The session of an id, creating it empty. scope: guild, or user for a DM."""
        session = self.sessions.get(session_id)
        if session is None:
            session = Session(scope)
            self.sessions[session_id] = session
            # A reboot loses the RAM session, not the summary: read it back on creation.
            session.summary = await self.memory.read_summary(scope, session_id)
        return session

    def needs_compaction(self, session: Session, cache_ttl: int, context_tokens: int | None = None, fill: float = 1.0) -> bool:
        """True when the session should be compacted.

        Size trigger: the real prompt token count of the last answer when
        the API reports one, the character estimate otherwise. The budget is
        CONTEXT_FILL of the model context when context_tokens is known, the
        HISTORY_MAX fallback otherwise. fill scales the budget down for a
        pre-emptive pass: the reply path compacts at the full budget, the
        sweeper just below it. Idle trigger: the session went idle past
        COMPACTION_AT of the provider cache lifetime, so compacting still
        hits the warm prompt cache for the summarization call. Used by the
        reply path and by the background sweeper.
        """
        if len(session.messages) <= 1:
            return False
        if context_tokens:
            max_tokens = int(context_tokens * CONTEXT_FILL * fill)
            max_chars = max_tokens * CHARS_PER_TOKEN
        else:
            max_tokens = int(HISTORY_MAX_TOKENS * fill)
            max_chars = int(HISTORY_MAX_CHARS * fill)
        if session.last_prompt_tokens:
            if session.last_prompt_tokens >= max_tokens:
                return True
        elif session.size >= max_chars:
            return True
        return session.idle() >= cache_ttl * COMPACTION_AT
