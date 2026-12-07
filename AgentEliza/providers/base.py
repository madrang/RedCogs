import asyncio
import base64
import hashlib
import json
import logging
from urllib.parse import urlparse

import aiohttp

from ..tools import TOOL_RESULT_MAX_CHARS
from ..tools.base import DISCORD_FILE_HOSTS

log = logging.getLogger("red.agenteliza.providers")


async def analyze_image_impl(arguments: dict, call_api, fetch_url, *, model: str, validate=None, vision_chat: bool = False, show_image=None) -> str:
    """The shared analyze_image flow. A conversation model with vision
    takes the image itself: show_image hands its bytes to the engine,
    which joins them as image parts of the next request — no second model
    answers between. Any other conversation gets one vision chat call
    with the image URL, through the provider's vision model.

    validate(body, content_type) returns an error text, or None to accept.
    """
    url = str(arguments.get("url") or "").strip()
    if not url.startswith(("http://", "https://")):
        return "Error: the url must be the http(s) URL of an image."
    log.info("analyze_image called with url %r", url[:150])
    question = str(arguments.get("question") or "").strip() or "Describe this image."
    # The bytes download when a flow needs them: a Discord host always
    # (the token fetch feeds the vision call), any host when the
    # conversation takes the image itself (the harness note rides a data
    # URI, so the bytes must exist).
    discord_host = urlparse(url).netloc.lower() in DISCORD_FILE_HOSTS
    body = None
    content_type = None
    if fetch_url is not None and (discord_host or vision_chat):
        fetched = await fetch_url(url)
        if fetched is not None:
            body, content_type = fetched
            if validate is not None:
                error = validate(body, content_type)
                if error:
                    return error
        elif discord_host:
            return "Error: the download of the Discord file failed."
    if vision_chat and show_image is not None and body is not None:
        name = url.rsplit("/", 1)[-1].split("?")[0] or "image"
        if await show_image(name, body, content_type):
            return (
                "The image joined this conversation: a harness note carries it "
                "as an image part beside this result. Answer from the image itself."
            )
    image_part = {"type": "image_url", "image_url": {"url": url}}
    if body is not None:
        image_part["image_url"] = {"url": f"data:{content_type};base64,{base64.b64encode(body).decode('ascii')}"}
    payload = {
        "model": model
        , "messages": [{
            "role": "user"
            , "content": [image_part, {"type": "text", "text": question}]
        }]
        , "stream": False
    }
    # Log the exact shape sent: a live provider error means the wire differs.
    sent = image_part["image_url"]["url"]
    log.info("analyze_image sends an image of %d chars, sha256 %s, prefix %r", len(sent), hashlib.sha256(sent.encode()).hexdigest()[:16], sent[:80])
    data = await call_api(payload)
    choices = data.get("choices") or []
    content = (choices[0].get("message") or {}).get("content") if choices else None
    if isinstance(content, list):
        content = "".join(part.get("text") or "" for part in content if isinstance(part, dict))
    if not content:
        return "Error: the vision model returned no answer."
    if len(content) > TOOL_RESULT_MAX_CHARS:
        dropped = len(content) - TOOL_RESULT_MAX_CHARS
        content = content[:TOOL_RESULT_MAX_CHARS] + f"\n[truncated: {dropped} characters dropped]"
    return content


def analyze_image_tool(model: str, validate=None) -> dict:
    """The analyze_image native tool entry: the schema and the handler."""

    async def handler(arguments, engine):
        return await analyze_image_impl(
            arguments, engine.call_api, engine.fetch_url
            , model=model, validate=validate
            , vision_chat=engine.vision_chat, show_image=engine.show_image
        )

    return {
        "name": "analyze_image"
        , "description": (
            "Analyze an image at an http(s) URL: describe it, read its text, or answer "
            "a question about it. The attachments of a message carry usable URLs. "
            "A conversation model with vision sees the image itself."
        )
        , "parameters": {
            "type": "object"
            , "properties": {
                "url": {"type": "string", "description": "The http(s) URL of the image."}
                , "question": {"type": "string", "default": "Describe this image.", "description": "What to answer about the image."}
            }
            , "required": ["url"]
        }
        , "handler": handler
    }


# The cap of the refused-field lines that follow the error string of a REST error body.
ERROR_DETAIL_MAX_CHARS = 500


def _refusal_lines(node, path: str = "") -> list:
    """The `_errors` lines of a details object, each under its key path."""
    lines = []
    if not isinstance(node, dict):
        return lines
    for error in node.get("_errors") or ():
        lines.append(f"{path}: {error}" if path else str(error))
    for key, value in node.items():
        if key != "_errors":
            lines.extend(_refusal_lines(value, f"{path}.{key}" if path else str(key)))
    return lines


def error_detail(parsed, body: str) -> str:
    """The cause text of a REST error body for the log and the caller.
    The Venice DetailedError pairs the `error` string with the fields it refuses:
    `issues` carries the path and the message of each refusal, and `details`
    carries an `_errors` line under the key of each.
    The lines follow the error string, one line per refusal.
    A body without the error string clips to its first 500 characters."""
    if not isinstance(parsed, dict) or not isinstance(parsed.get("error"), str):
        return body[:500]
    error = parsed["error"]
    lines = []
    for issue in parsed.get("issues") or ():
        if isinstance(issue, dict) and issue.get("message"):
            path = ".".join(str(step) for step in issue.get("path") or ())
            lines.append(f"{path}: {issue['message']}" if path else str(issue["message"]))
    lines.extend(_refusal_lines(parsed.get("details")))
    # The two sources name the same fields, and a line can repeat the error string.
    lines = list(dict.fromkeys(line for line in lines if line and line != error))
    if not lines:
        return error
    return f"{error}: {'; '.join(lines)[:ERROR_DETAIL_MAX_CHARS]}"


# The character cap of a refused chat request in the log.
REQUEST_LOG_MAX_CHARS = 100_000


def _logged_part(part):
    """The log form of one content part.
       An inline image keeps its type, its size, and its hash.
       Its bytes say nothing in a log line, and one image runs to megabytes.
    """
    if not isinstance(part, dict) or part.get("type") != "image_url":
        return part
    holder = part.get("image_url")
    url = str(holder.get("url") or "") if isinstance(holder, dict) else str(holder or "")
    header, separator, data = url.partition(",")
    if not separator or not header.startswith("data:"):
        return part
    digest = hashlib.sha256(data.encode()).hexdigest()[:16]
    return {**part, "image_url": {"url": f"{header},[{len(data)} characters, sha256 {digest}]"}}


def request_log_text(payload: dict) -> str:
    """The text of a refused chat request for the log.
       The request renders as JSON, and the given payload stays as it is.
       An inline image keeps its type, its size, and its hash.
       A text over REQUEST_LOG_MAX_CHARS keeps its start and names the dropped count.
    """
    reduced = dict(payload)
    messages = payload.get("messages")
    if isinstance(messages, list):
        reduced["messages"] = [
            {**message, "content": [_logged_part(part) for part in message["content"]]}
            if isinstance(message, dict) and isinstance(message.get("content"), list)
            else message
            for message in messages
        ]
    text = json.dumps(reduced, ensure_ascii=False)
    if len(text) <= REQUEST_LOG_MAX_CHARS:
        return text
    return f"{text[:REQUEST_LOG_MAX_CHARS]}... [{len(text) - REQUEST_LOG_MAX_CHARS} characters dropped]"


class Provider:
    """Base class for one chat provider.

    Subclasses set the preset data (name, base_url, models) and override
    the custom behavior: payload extras and usage endpoint parsing.
    A handler normalizes its usage answer into rows of
    {name, used, limit, percent, reset, text, exhausted}.
    """

    name = ""
    base_url = ""
    models = []
    usage_url: str | None = None
    # Documented prompt-cache lifetime in seconds. None: undocumented, the
    # harness assumes DEFAULT_CACHE_TTL from history.py instead.
    cache_ttl: int | None = None
    # Context size in tokens per model. A model without an entry is unknown:
    # the harness falls back to its default budget (CONTEXT_TOKENS in
    # history.py, of which the history uses half).
    context_lengths: dict = {}
    # Model ids that accept image input through the chat contract. The
    # `eliza providers` command marks them.
    vision_models: set = set()
    # The model id of the provider's speech-to-text endpoint, None when the
    # provider offers no audio transcription.
    speech_model: str | None = None

    def context_length(self, model_name: str) -> int | None:
        """The context size of a model in tokens, None when unknown."""
        return self.context_lengths.get(model_name)

    def preset_name(self, model_id: str) -> str | None:
        """The short display name of a chat model id, None to keep the id."""
        return None

    def cost_of(self, data: dict) -> float:
        """The cost of one chat-completions answer, as the provider's own
        generic metric (its currency, or its compute units). 0 when the
        provider names no cost."""
        return 0.0

    def default_model(self) -> str:
        """The model of a cleared configuration: the first entry of the
        list. A provider may return a preset name instead, so the default
        resolves per request like any preset."""
        return self.models[0]

    def preset_fallback(self, model: str) -> str | None:
        """The preset one step up in cost from the preset of the model, for
        an overload fallback. None when the provider ranks no presets or
        the model sits in none."""
        return None

    def tool_filter(self, model: str) -> frozenset | None:
        """The names of the only tools a request model may carry, None when
        the model takes the full set."""
        return None

    def vision_image_limit(self, model: str) -> int | None:
        """The image ceiling of one request on the model, None when the
        provider names none."""
        return None

    def negative_traits(self, model: str) -> tuple:
        """The negative traits of the request model, empty when the provider
        names none. A trait may bar rules from the system prompt."""
        return ()

    def mcp_tools_allowed(self, model: str) -> bool:
        """Whether the request model may carry the tools of the configured MCP
        servers. False bars the MCP tools alone: the harness and provider
        tools stay."""
        return True

    def resolve_model(self, name: str) -> str:
        """Map a display name to its model id, pass anything else through."""
        return name

    def preset_menu(self) -> list:
        """One line per named chat preset, empty when the provider has none."""
        return []

    def extra_payload(self, session_id: int, model: str = "", nsfw: bool = False) -> dict:
        """Extra fields for the chat completions payload, merged over the
        payload at every request. model carries the request's model string
        (the session override or the configured name): a provider that
        resolves display names to ids may return a "model" key here to
        rewrite it, picking a variant by nsfw (the conversation sits behind
        the 18+ gate). An empty model leaves the payload model alone — the
        native tool payloads set their own model."""
        return {}

    def agent_resources(self, context: dict | None = None) -> list:
        """Live resources the provider serves the agent under the harness
        scheme. Each entry: uri (the path under harness:///), name,
        description, mime, and build — a callable that renders the text at
        read time. context carries the live values of the cog (for example
        the credit ratio); a provider that needs none ignores it. An empty
        list: a provider without agent resources."""
        return []

    def native_tools(self, ceilings: dict | None = None) -> list:
        """Tool definitions the provider implements itself, live while it is active.

        Each entry: {"name", "description", "parameters", "handler"}. The
        handler is an async callable (arguments, engine) returning text.
        engine is the ToolContext of the reply (llm_chat): the engine
        builds one per reply, and a new capability is a field on it.
        ceilings names the render price ceilings of the credit ratio (the
        "image" and "edit" floats, None for no ceiling), frozen at the
        context start so the tool list stays prompt-cache stable: a media
        catalog tool offers only the entries at or under its ceiling, and
        its handler checks the live ceiling at call time instead.
        call_api posts one chat-completions payload to the provider.
        fetch_url downloads one URL to (bytes, content_type), or None on
        failure. api_post sends one POST to a REST path of the provider,
        returns the JSON answer and the response headers (case-insensitive)
        as a tuple, and raises ChatError on failure. send_file posts one
        binary file to the current channel and returns the result text.
        channel_nsfw reports whether the current channel sits behind the
        Discord 18+ gate (a direct message of the bot owner counts).
        set_conversation_model overrides the chat model of the current
        conversation (None restores the configured model). vision_chat
        reports whether the conversation model accepts image parts in the
        chat contract. show_image hands one image to the conversation. It
        takes (name, bytes, content type). It answers True when the image
        joined (a harness note carries it in the next round). It answers
        False when the tool must answer another way. A native tool takes
        the place of a harness tool of the same name.
        """
        return []

    def speech_request(self, payload: bytes, filename: str, content_type: str):
        """The (REST path, multipart form) of one audio transcription POST,
        None when the provider offers no transcription. The listener posts
        the form through provider_post and reads the `text` field of the
        JSON answer."""
        return None

    def mcp_servers(self, api_key: str) -> dict:
        """MCP server definitions of the provider, live only while the provider is active.

        The shape matches the Config `mcp_servers` entries, plus two
        optional keys: `headers` (HTTP headers of the connection) and
        `replaces` (a harness tool name -> the provider tool that takes
        its place).
        """
        return {}

    async def fetch_usage(self, session: aiohttp.ClientSession, api_key: str):
        """Query the usage endpoint. Return (rows, error_message)."""
        if self.usage_url is None:
            return None, "The current provider has no known usage endpoint."
        try:
            async with session.get(
                self.usage_url,
                headers={"Authorization": f"Bearer {api_key}"},
                timeout=aiohttp.ClientTimeout(total=15),
            ) as response:
                try:
                    data = await response.json(content_type=None)
                except Exception:
                    data = None
                if response.status != 200 or not isinstance(data, dict):
                    return None, f"The usage endpoint returned an error (HTTP {response.status})."
        except (aiohttp.ClientError, asyncio.TimeoutError) as e:
            return None, f"The connection to the usage endpoint failed: {e}"
        try:
            # A malformed answer degrades to a failed check: a provider parse
            # bug must never break the reply path.
            return self.parse_usage(data), None
        except Exception as e:
            log.warning("The usage answer of %s could not be parsed: %s: %s", self.name or self.usage_url, type(e).__name__, e)
            return None, "The usage endpoint returned an unreadable answer."

    def parse_usage(self, data: dict) -> list:
        raise NotImplementedError

    @staticmethod
    def _num(value):
        try:
            return int(float(value))
        except (TypeError, ValueError):
            return None

    @classmethod
    def _fill_percent(cls, rows: list) -> list:
        for row in rows:
            if row["percent"] is None and row["used"] is not None and row["limit"]:
                row["percent"] = row["used"] / row["limit"] * 100
        return rows
