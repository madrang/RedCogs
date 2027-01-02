"""The Venice provider over HTTP: the usage endpoint, the credit fetch, the song tool, the audio flow."""

import base64
from types import SimpleNamespace

import pytest
from aiohttp import ClientConnectionError

import AgentEliza.providers.venice.audio as audio_flow
import AgentEliza.providers.venice.decisions as routing_decisions
import AgentEliza.providers.venice.provider as venice_provider_module
from AgentEliza.providers.venice.catalog import JEV_MODEL_ID, VENICE_CHAT_COMPLETION_TOKENS, VENICE_IMAGE_QUALITY_MODELS
from AgentEliza.llm_chat import ChatError, MediaGate, reads_images
from AgentEliza.providers.venice import (
    VeniceApiProvider, VENICE_BACKGROUND_COST, VENICE_CHAT_PRESETS, VENICE_EDIT_MODELS, VENICE_EDIT_MODEL_RESOLUTIONS, VENICE_EDIT_QUALITY_MODELS, VENICE_EDIT_TIER_MODELS, VENICE_FIXED_TOOLS, VENICE_IMAGE_DIALECTS, VENICE_IMAGE_MODELS, VENICE_IMAGE_PROMPT_LIMITS, VENICE_IMAGE_QUALITY, VENICE_IMAGE_RESOLUTION, VENICE_MUSIC_MODELS, VENICE_PIXEL_RATIOS, VENICE_PROMPT_MAX_CHARS, VENICE_ROUTING_COST_CEILING, VENICE_ROUTING_INTELLIGENCE_SPAN, VENICE_ROUTING_QUIRK_MALUS, VENICE_ROUTING_TRAIT_AT, _activity_tool, _background_remove_tool, _edit_tool, _image_tool
  , activity_pick, best_value_preset, longest_song, model_decision_request, routing_cost_bar, select_preset, selectable_presets, song_menu, trait_strengths,
)
from tests.AgentEliza.fakes import FakeResponse, FakeSession

def _ceiling_of(ceilings: dict):
    """An async media_ceiling stand-in answering a fixed dict."""
    async def getter(kind):
        return ceilings.get(kind)
    return getter


def _song_tool(ceiling: float | None = None) -> dict:
    """The song tool of the provider, its catalog bounded by a ceiling."""
    tools = {tool["name"]: tool for tool in VeniceApiProvider().native_tools({"music": ceiling})}
    return tools["generate_song"]


USAGE_ANSWER = {
    "data": {
        "accessPermitted": True
        , "apiTier": {"id": "paid", "isCharged": True}
        , "balances": {"USD": 1.5, "DIEM": 2, "BUNDLED_CREDITS": 1.5}
        , "rateLimits": [
            {"apiModelId": "a", "rateLimits": [{"amount": 150, "type": "RPM"}, {"amount": 3000000, "type": "TPM"}]}
          , {"apiModelId": "b", "rateLimits": [{"amount": 60, "type": "RPM"}]}
        ]
        , "nextEpochBegins": "2026-09-07T00:00:00.000Z"
    }
}


def test_parse_usage_builds_the_balance_row() -> None:
    row = VeniceApiProvider().parse_usage(USAGE_ANSWER)[0]
    assert row["name"] == "Balance"
    assert row["exhausted"] is False
    assert row["used"] is None and row["limit"] is None and row["percent"] is None
    properties = row["properties"]
    # The settled labels: a caller renders the ones it wants.
    assert properties["tier"] == "paid"
    assert properties["usd"] == "$1.5"
    assert properties["diem"] == "2"
    # The endpoint names USD: the credits ride at 100 a dollar.
    assert properties["bundled credits"] == "150 of 22,500"
    # The highest amount of each type stands for the whole key.
    assert properties["requests/min"] == "150"
    assert properties["tokens/min"] == "3,000,000"
    assert len(properties) == 6


def test_parse_usage_flags_a_refused_key() -> None:
    row = VeniceApiProvider().parse_usage({"data": {"accessPermitted": False}})[0]
    assert row["exhausted"] is True


def test_parse_usage_flags_a_spent_charged_key() -> None:
    data = {"data": {
        "accessPermitted": True
        , "apiTier": {"id": "paid", "isCharged": True}
        , "balances": {"USD": 0, "DIEM": 0}
    }}
    assert VeniceApiProvider().parse_usage(data)[0]["exhausted"] is True


def test_parse_usage_degrades_on_an_empty_answer() -> None:
    row = VeniceApiProvider().parse_usage({})[0]
    assert row["properties"] == {"tier": "unknown"}
    # The exhausted flag reads None here, a type drift the row carries:
    # every reader treats falsy as not exhausted.
    assert not row["exhausted"]


async def test_fetch_usage_parses_a_200_answer() -> None:
    session = FakeSession(FakeResponse(200, USAGE_ANSWER))
    rows, error = await VeniceApiProvider().fetch_usage(session, "test-key")
    assert error is None
    assert rows[0]["name"] == "Balance"
    url, kwargs = session.calls[0]
    assert url == "https://api.venice.ai/api/v1/api_keys/rate_limits"
    assert kwargs["headers"]["Authorization"] == "Bearer test-key"


async def test_fetch_usage_reports_an_http_error() -> None:
    rows, error = await VeniceApiProvider().fetch_usage(
        FakeSession(FakeResponse(503, {"error": "unavailable"})), "test-key"
    )
    assert rows is None
    assert error == "The usage endpoint returned an error (HTTP 503)."


async def test_fetch_usage_reports_a_connection_failure() -> None:
    rows, error = await VeniceApiProvider().fetch_usage(
        FakeSession(ClientConnectionError("boom")), "test-key"
    )
    assert rows is None
    assert "The connection to the usage endpoint failed" in error


async def test_fetch_usage_degrades_on_a_malformed_body() -> None:
    rows, error = await VeniceApiProvider().fetch_usage(
        FakeSession(FakeResponse(200, ValueError("not json"))), "test-key"
    )
    assert rows is None
    assert error == "The usage endpoint returned an error (HTTP 200)."


async def test_bundled_credits_reads_the_rate_limits_balance() -> None:
    session = FakeSession(FakeResponse(200, USAGE_ANSWER))
    balance = await VeniceApiProvider().bundled_credits(session, "test-key")
    assert balance == 150.0
    url, kwargs = session.calls[0]
    assert url == "https://api.venice.ai/api/v1/api_keys/rate_limits"
    assert kwargs["headers"]["Authorization"] == "Bearer test-key"


async def test_bundled_credits_keeps_a_zero_balance() -> None:
    data = {"data": {"balances": {"BUNDLED_CREDITS": 0}}}
    session = FakeSession(FakeResponse(200, data))
    assert await VeniceApiProvider().bundled_credits(session, "test-key") == 0.0


async def test_bundled_credits_answers_none_on_failures() -> None:
    provider = VeniceApiProvider()
    assert await provider.bundled_credits(FakeSession(FakeResponse(500, {})), "test-key") is None
    assert await provider.bundled_credits(FakeSession(FakeResponse(200, ValueError("not json"))), "test-key") is None
    assert await provider.bundled_credits(FakeSession(ClientConnectionError("boom")), "test-key") is None
    # An answer that names no bundled balance reads as unknown.
    data = {"data": {"balances": {"USD": 1.5}}}
    assert await provider.bundled_credits(FakeSession(FakeResponse(200, data)), "test-key") is None


def test_preset_fallback_steps_onto_a_smaller_window() -> None:
    # The ladder ranks cost alone under the cost ceiling: the move from
    # DeepSeek Pro steps up to Gemini Helium (the name breaks the tie with
    # Hydrogen at the same price), and the move from GLM 1M, the costliest
    # preset under the ceiling, cycles to the cheapest enabled preset.
    assert VeniceApiProvider().preset_fallback("deepseek-v4-pro-0813") == "Gemini Helium"
    assert VeniceApiProvider().preset_fallback("z-ai-glm-5-3") == "Qwen 4 Lite"
    assert VeniceApiProvider().preset_fallback("aion-labs-aion-3-5") == "Qwen 4 Lite"
    # Hydrogen steps up to Gemini since its price doubled, and Gemini onto Qwen
    # Max. Grok, Neon, Carbon, and Aion read over the cost ceiling: an
    # overloaded session on one moves to the cheapest enabled preset.
    assert VeniceApiProvider().preset_fallback("gemini-4-hydrogen") == "Gemini"
    assert VeniceApiProvider().preset_fallback("gemini-3-8-flash") == "Qwen Max"
    assert VeniceApiProvider().preset_fallback("grok-4-7") == "Qwen 4 Lite"
    assert VeniceApiProvider().preset_fallback("gemini-4-neon") == "Qwen 4 Lite"
    assert VeniceApiProvider().preset_fallback("gemini-4-carbon") == "Qwen 4 Lite"
    # Qwen at its halved price steps onto Kimi Flash, and Muse Glimmer, Hy4,
    # Ergo, and MiniMax hold the ladder places in price order up to DeepSeek
    # Pro. Gemini follows DeepSeek Pro at its doubled price.
    assert VeniceApiProvider().preset_fallback("z-ai-glm-5-3-flash") == "Qwen"
    assert VeniceApiProvider().preset_fallback("qwen-3-8-27b") == "Kimi Flash"
    assert VeniceApiProvider().preset_fallback("kimi-k3-2-flash") == "Muse Glimmer"
    assert VeniceApiProvider().preset_fallback("muse-glimmer-1-5") == "Hy4"
    assert VeniceApiProvider().preset_fallback("hy4") == "Ergo"
    assert VeniceApiProvider().preset_fallback("amazon-ergo-1-0") == "MiniMax"
    assert VeniceApiProvider().preset_fallback("minimax-m4") == "DeepSeek Pro"


def test_the_aion_pair_reads_no_images() -> None:
    # The live model list flags neither build for vision: the preset names
    # and both ids sit outside the vision set of the provider.
    provider = VeniceApiProvider()
    assert reads_images(provider, "Aion") is False
    assert reads_images(provider, "Aion Mini") is False
    assert reads_images(provider, "aion-labs-aion-3-5") is False


async def test_the_activity_tool_moves_only_on_a_different_set() -> None:
    # The report stores the activity and resolves the requested traits: the
    # running preset answers unchanged, a different carrier moves once.
    switches: list = []
    activities: list = []
    current = ["Kimi Pro"]

    async def switch(model_id):
        switches.append(model_id)
        return None

    async def set_activity(name):
        activities.append(name)

    async def conversation_preset():
        return current[0]

    engine = SimpleNamespace(
        channel_nsfw=None, set_conversation_model=switch, set_activity=set_activity
      , conversation_preset=conversation_preset,
    )
    entry = _activity_tool()
    # The set that already runs keeps everything in place.
    answer = await entry["handler"]({"activity": "a dark story", "capabilities": ["writing"]}, engine)
    assert answer.startswith("The activity is 'a dark story'. The current environment already provides")
    assert switches == []
    assert activities == ["a dark story"]
    # A report without capabilities names the rule: the traits never stay
    # unspecified.
    answer = await entry["handler"]({"activity": "chatting"}, engine)
    assert answer == "Error: state at least one capability."
    assert switches == []
    # A different set moves the conversation onto the routed carrier.
    answer = await entry["handler"]({"activity": "debugging", "capabilities": ["coding"]}, engine)
    assert answer.startswith("The activity is 'debugging'. Active preset: DeepSeek Flash.")
    assert switches == ["DeepSeek Flash"]
    current[0] = "DeepSeek Flash"


async def test_the_activity_tool_rides_the_credit_ratio() -> None:
    # The tool follows the session-start routing: the floor closes every
    # switch, and a tight balance scales the pressure onto the cheaper
    # carrier.
    switches: list = []
    activities: list = []
    ratios = [0.8]
    current = ["Gemini"]

    async def switch(model_id):
        switches.append(model_id)
        return None

    async def set_activity(name):
        activities.append(name)

    async def conversation_preset():
        return current[0]

    async def credit_ratio():
        return ratios[0]

    engine = SimpleNamespace(
        channel_nsfw=None, set_conversation_model=switch, set_activity=set_activity
      , conversation_preset=conversation_preset, credit_ratio=credit_ratio,
    )
    entry = _activity_tool()
    # Under the routing floor the switch stays closed, the report lands.
    answer = await entry["handler"]({"activity": "a scene", "capabilities": ["roleplay"]}, engine)
    assert answer == "The activity is 'a scene'. The bundled balance runs low, the environment stays as it is."
    assert switches == []
    assert activities == ["a scene"]
    # A drawn balance keeps the costly carriers out: the vision with writing
    # pair frees from ratio 1.701, and Kimi Pro takes the switch. The roleplay
    # need reads no carrier at any ratio: Aion sits over the cost ceiling, so
    # the report names the missing carrier and the conversation stays.
    ratios[0] = 1.71
    answer = await entry["handler"]({"activity": "a scene", "capabilities": ["vision", "writing"]}, engine)
    assert answer.startswith("The activity is 'a scene'. Active preset: Kimi Pro.")
    assert switches == ["Kimi Pro"]
    current[0] = "Kimi Pro"
    ratios[0] = 2.0
    answer = await entry["handler"]({"activity": "a scene", "capabilities": ["roleplay"]}, engine)
    assert answer.startswith("Error: no environment preset provides: roleplay.")
    assert switches == ["Kimi Pro"]


async def test_the_activity_tool_validates_and_restores() -> None:
    switches: list = []

    async def switch(model_id):
        switches.append(model_id)
        return "Error: the condense before the move failed."

    async def set_activity(name):
        return None

    async def conversation_preset():
        return "DeepSeek Lite"

    engine = SimpleNamespace(
        channel_nsfw=None, set_conversation_model=switch, set_activity=set_activity
      , conversation_preset=conversation_preset,
    )
    entry = _activity_tool()
    assert (await entry["handler"]({"capabilities": ["roleplay"]}, engine)).startswith("Error: the activity must be")
    assert (await entry["handler"]({"activity": "x"}, engine)) == "Error: state at least one capability."
    assert (await entry["handler"]({"activity": "x", "capabilities": ["telepathy"]}, engine)).startswith(
        "Error: unknown capability: telepathy."
    )
    assert (await entry["handler"]({"activity": "x", "capabilities": ["nsfw"]}, engine)).startswith(
        "Error: the nsfw capability needs a conversation behind the 18+ gate."
    )
    # A refused switch names its target.
    answer = await entry["handler"]({"activity": "art", "capabilities": ["imagination"]}, engine)
    assert answer.startswith("Error: the switch to")
    assert "was refused" in answer


def test_the_render_catalogs_bound_by_the_cost_ceiling() -> None:
    # A tight ceiling keeps the cheapest entries alone: the 0.01 tier of
    # generate, the cheapest edit alone.
    generate = _image_tool(0.01)
    enum = generate["parameters"]["properties"]["model"]["enum"]
    assert set(enum) == {"Lustify", "Chroma", "Z Turbo", "Venice SD", "WAI Illustrious"}
    edit = _edit_tool(0.02)
    assert edit["parameters"]["properties"]["model"]["enum"] == ["Muse"]
    # No ceiling serves the full catalogs.
    assert len(_image_tool(None)["parameters"]["properties"]["model"]["enum"]) == len(VENICE_IMAGE_MODELS)
    assert len(_edit_tool(None)["parameters"]["properties"]["model"]["enum"]) == len(VENICE_EDIT_MODELS)


async def test_the_render_tools_refuse_a_preset_over_the_live_ceiling() -> None:
    # The descriptors hold the full catalog: only the live ceiling disables.
    engine = SimpleNamespace(media_ceiling=_ceiling_of({"image": 0.02, "edit": 0.02}))
    generate = _image_tool()
    answer = await generate["handler"]({"prompt": "a cat", "model": "Nano Banana"}, engine)
    assert answer.startswith(
        "Error: the image preset Nano Banana still exists but sits temporarily disabled: the bundled credit allowance runs low."
    )
    assert "Valid models: Muse" in answer
    # The refusal names the harness document of the catalog.
    assert "harness:///provider/images.md" in answer
    edit = _edit_tool()
    answer = await edit["handler"]({"image": "https://x/y.png", "prompt": "a hat", "model": "GPT Image"}, engine)
    assert answer.startswith(
        "Error: the edit preset GPT Image still exists but sits temporarily disabled: the bundled credit allowance runs low."
    )
    assert "harness:///provider/edits.md" in answer
    # A model outside the catalog entirely stays an unknown model, the
    # answer names the document too.
    answer = await generate["handler"]({"prompt": "a cat", "model": "no-such-model"}, engine)
    assert answer.startswith("Error: unknown image model no-such-model.")
    assert "harness:///provider/images.md" in answer


async def test_a_remembered_preset_resolves_and_runs_under_no_live_ceiling() -> None:
    # The descriptors froze tight, the agent remembers a pricier preset,
    # and the live ceiling reads None: the remembered preset runs.
    posts: list = []

    async def api_post(path, *, json_body=None, data=None, binary=False, timeout=120):
        posts.append(json_body)
        return {"images": [base64.b64encode(b"png").decode()]}, {}

    async def send_file(name, raw):
        return f"posted {name}"

    engine = SimpleNamespace(media_ceiling=None, api_post=api_post, send_file=send_file, channel_nsfw=None)
    generate = _image_tool(0.01)
    answer = await generate["handler"]({"prompt": "a cat", "model": "Muse"}, engine)
    assert not answer.startswith("Error")
    assert posts[0]["model"] == "muse-image-2"


async def test_the_media_gate_serves_one_call_a_reply() -> None:
    # The gate opens the reply, closes on the first request that goes
    # out, and refuses every later media call. An error that stays
    # before the request leaves the gate open.
    gate = MediaGate()
    posts: list = []

    async def api_post(path, *, json_body=None, data=None, binary=False, timeout=120):
        posts.append(json_body)
        return {"images": [base64.b64encode(b"png").decode()]}, {}

    async def send_file(name, raw):
        return f"posted {name}"

    engine = SimpleNamespace(api_post=api_post, send_file=send_file, channel_nsfw=None, media_gate=gate)
    generate = _image_tool()
    # An unknown model stays before the request: the gate stays open.
    answer = await generate["handler"]({"prompt": "a cat", "model": "no such"}, engine)
    assert answer.startswith("Error: unknown image model")
    assert gate.refusal() is None
    # The first request goes out and the gate closes.
    answer = await generate["handler"]({"prompt": "a cat", "model": "Muse"}, engine)
    assert not answer.startswith("Error")
    assert gate.refusal() is not None
    assert "a media was already generated this turn" in gate.refusal()
    # Every later media call of the reply reads the refusal, and no
    # further request goes out.
    assert await generate["handler"]({"prompt": "a cat", "model": "Muse"}, engine) == gate.refusal()
    edit = _edit_tool()
    assert await edit["handler"]({"image": "https://x/y.png", "prompt": "a hat"}, engine) == gate.refusal()
    removal = _background_remove_tool()
    assert await removal["handler"]({"image": "https://x/y.png"}, engine) == gate.refusal()
    assert len(posts) == 1


async def test_the_media_gate_counts_every_sent_request() -> None:
    # The claim rides the send, not the outcome: a flagged content
    # denial billed like a render, so it closes the gate the same.
    gate = MediaGate()
    headers = {"x-venice-is-content-violation": "true"}

    async def api_post(path, *, json_body=None, data=None, binary=False, timeout=120):
        return {"images": [base64.b64encode(b"png").decode()]}, headers

    async def send_file(name, raw):
        return f"posted {name}"

    engine = SimpleNamespace(api_post=api_post, send_file=send_file, channel_nsfw=None, media_gate=gate)
    generate = _image_tool()
    answer = await generate["handler"]({"prompt": "a name", "model": "Muse"}, engine)
    assert "[venice] content violation: yes" in answer
    assert gate.refusal() is not None
    assert await generate["handler"]({"prompt": "a name", "model": "Muse"}, engine) == gate.refusal()


async def test_the_render_tools_report_their_price_on_every_answer() -> None:
    # The price rides every answered render: a refusal bills the same, so
    # the report sits ahead of every check of the answer. An HTTP failure
    # bills nothing.
    billed: list = []

    async def api_post(path, *, json_body=None, data=None, binary=False, timeout=120):
        if binary:
            return b"png", {"content-type": "image/png"}
        return {"images": [base64.b64encode(b"png").decode()]}, {}

    async def add_media_cost(amount):
        billed.append(amount)

    async def send_file(name, raw):
        return f"posted {name}"

    engine = SimpleNamespace(api_post=api_post, send_file=send_file, channel_nsfw=None, add_media_cost=add_media_cost)
    generate = _image_tool()
    answer = await generate["handler"]({"prompt": "a cat", "model": "Recraft"}, engine)
    assert not answer.startswith("Error")
    assert billed == [VENICE_IMAGE_MODELS["Recraft"]["cost"]]
    billed.clear()
    edit = _edit_tool()
    answer = await edit["handler"]({"image": "https://x/y.png", "prompt": "a hat", "model": "GPT Image"}, engine)
    assert not answer.startswith("Error")
    assert billed == [VENICE_EDIT_MODELS["GPT Image"]["cost"]]
    billed.clear()
    removal = _background_remove_tool()
    answer = await removal["handler"]({"image": "https://x/y.png"}, engine)
    assert not answer.startswith("Error")
    assert billed == [VENICE_BACKGROUND_COST]
    billed.clear()

    async def failing_post(path, **kwargs):
        raise ChatError("http", "The provider endpoint returned an error (HTTP 500): boom")

    engine = SimpleNamespace(api_post=failing_post, send_file=send_file, channel_nsfw=None, add_media_cost=add_media_cost)
    answer = await generate["handler"]({"prompt": "a cat", "model": "Recraft"}, engine)
    assert answer.startswith("Error")
    assert billed == []


async def test_the_edit_tool_sends_the_2k_preset_and_no_quality() -> None:
    posts: list = []

    async def api_post(path, *, json_body=None, data=None, binary=False, timeout=120):
        posts.append(json_body)
        return b"pngdata", {"content-type": "image/png"}

    async def send_file(name, raw):
        return f"The file {name} has been sent."

    engine = SimpleNamespace(fetch_url=None, api_post=api_post, send_file=send_file, channel_nsfw=None)
    tools = {tool["name"]: tool for tool in VeniceApiProvider().native_tools()}
    ask = {"image": "https://example.com/pic.png", "prompt": "add a red dot"}
    await tools["edit_image"]["handler"]({**ask, "model": "GPT Image"}, engine)
    # No model rides the resolution override: every tier model renders at
    # the 2K preset, and the quality field reaches no edit model.
    assert posts[0]["resolution"] == "2K"
    assert "quality" not in posts[0]
    await tools["edit_image"]["handler"]({**ask, "model": "Nano Banana"}, engine)
    assert posts[1]["resolution"] == "2K"


async def test_the_edit_tool_composites_extra_images_through_multi_edit() -> None:
    posts: list = []
    fetches: list = []

    async def api_post(path, *, json_body=None, data=None, binary=False, timeout=120):
        posts.append((path, json_body))
        return b"pngdata", {"content-type": "image/png"}

    async def fetch_url(url):
        fetches.append(url)
        return (b"img", "image/png")

    async def send_file(name, raw):
        return f"The file {name} has been sent."

    engine = SimpleNamespace(fetch_url=fetch_url, api_post=api_post, send_file=send_file, channel_nsfw=None)
    tools = {tool["name"]: tool for tool in VeniceApiProvider().native_tools()}
    entry = tools["edit_image"]
    ask = {
        "image": "https://cdn.discordapp.com/attachments/1/2/base.png"
      , "extra_images": ["https://example.com/layer.png"]
      , "prompt": "put the hat on the person"
    }
    # The blank model takes the default preset, the head of the catalog.
    # The head composites extra images.
    head = VENICE_EDIT_MODELS[next(iter(VENICE_EDIT_MODELS))]
    assert "max_images" in head
    answer = await entry["handler"](ask, engine)
    path, body = posts[0]
    # Extra images route the call to the multi-edit endpoint, whose model
    # field is modelId: the base image rides as base64 (a Discord
    # download), the extra as the foreign URL.
    assert path == "/image/multi-edit"
    assert body["modelId"] == head["model"]
    assert body["images"][0] == base64.b64encode(b"img").decode("ascii")
    assert body["images"][1] == "https://example.com/layer.png"
    assert "model" not in body and "image" not in body
    assert fetches == ["https://cdn.discordapp.com/attachments/1/2/base.png"]
    assert answer.startswith(f"The file {head['model']}-")
    # One image stays on the edit endpoint, whose model field is model.
    ask.pop("extra_images")
    await entry["handler"](ask, engine)
    assert posts[1][0] == "/image/edit"
    assert posts[1][1]["model"] == head["model"]
    assert posts[1][1]["image"] == base64.b64encode(b"img").decode("ascii")


async def test_the_edit_tool_refuses_extra_images_the_model_takes_not() -> None:
    posts: list = []

    async def api_post(path, *, json_body=None, data=None, binary=False, timeout=120):
        posts.append((path, json_body))
        return b"pngdata", {"content-type": "image/png"}

    async def send_file(name, raw):
        return f"The file {name} has been sent."

    engine = SimpleNamespace(fetch_url=None, api_post=api_post, send_file=send_file, channel_nsfw=None)
    tools = {tool["name"]: tool for tool in VeniceApiProvider().native_tools()}
    ask = {"image": "https://example.com/pic.png", "prompt": "blend them", "extra_images": ["https://example.com/other.png"]}
    # Luma carries no max_images key: the model composites no extra image.
    answer = await tools["edit_image"]["handler"]({**ask, "model": "Luma"}, engine)
    assert answer.startswith("Error: the model Luma composites no extra image.")
    # The refusal names every compositing model, in catalog order.
    compositing = [name for name, other in VENICE_EDIT_MODELS.items() if "max_images" in other]
    assert f"Models that composite: {', '.join(compositing)}." in answer
    # The capped model refuses one image over its ceiling, and the ceiling
    # reads the catalog.
    cap = VENICE_EDIT_MODELS["Muse"]["max_images"]
    answer = await tools["edit_image"]["handler"]({**ask, "model": "Muse", "extra_images": [f"https://example.com/{i}.png" for i in range(cap)]}, engine)
    assert answer == f"Error: the model Muse takes at most {cap} input images ({cap + 1} asked)."
    # No call left the tool on either refusal.
    assert posts == []


def test_the_edit_model_enum_names_the_compositing_models() -> None:
    tools = {tool["name"]: tool for tool in VeniceApiProvider().native_tools()}
    model = tools["edit_image"]["parameters"]["properties"]["model"]
    description = model["description"]
    # The compositing group names every model that takes extra images, so
    # Luma (no compositing) stays out of it.
    compositing = [name for name, entry in VENICE_EDIT_MODELS.items() if "max_images" in entry]
    assert f"Composites extra images: {', '.join(compositing)}." in description
    # The Qwen and Seedream editors carry the uncensored flag of the live list.
    assert "Uncensored: Qwen, Seedream." in description


async def test_the_background_remove_tool_passes_the_url_or_the_bytes() -> None:
    posts: list = []
    fetches: list = []

    async def api_post(path, *, json_body=None, data=None, binary=False, timeout=120):
        posts.append((path, json_body))
        return b"pngdata", {"content-type": "image/png"}

    async def fetch_url(url):
        fetches.append(url)
        return (b"img", "image/png")

    async def send_file(name, raw):
        return f"The file {name} has been sent."

    engine = SimpleNamespace(fetch_url=fetch_url, api_post=api_post, send_file=send_file, channel_nsfw=None)
    tools = {tool["name"]: tool for tool in VeniceApiProvider().native_tools()}
    entry = tools["remove_background"]
    answer = await entry["handler"]({"image": "https://example.com/pic.jpg"}, engine)
    # A foreign URL rides the body as image_url.
    assert answer.startswith("The file background-removed-")
    assert posts[0] == ("/image/background-remove", {"image_url": "https://example.com/pic.jpg"})
    await entry["handler"]({"image": "https://cdn.discordapp.com/attachments/1/2/pic.png"}, engine)
    # A Discord download rides the body as base64 in image.
    assert fetches == ["https://cdn.discordapp.com/attachments/1/2/pic.png"]
    assert posts[1][0] == "/image/background-remove"
    assert posts[1][1]["image"] == base64.b64encode(b"img").decode("ascii")


def test_the_music_tool_carries_the_availability_flags() -> None:
    tools = {tool["name"]: tool for tool in VeniceApiProvider().native_tools()}
    entry = tools["generate_song"]
    assert entry["media"] == "music"
    assert entry["dm_owner_only"] is True
    assert entry["guild_credit_gate"] is True


async def test_the_music_tool_prices_and_hands_off_the_request() -> None:
    quotes: list = []
    hands: list = []

    async def api_post(path, *, json_body=None, data=None, binary=False, timeout=120):
        quotes.append((path, json_body))
        return {"quote": 0.26}, {}

    async def request_song(request):
        hands.append(request)
        return "The song request 'Sonilo' has been posted for approval."

    engine = SimpleNamespace(api_post=api_post, request_song=request_song)
    tools = {tool["name"]: tool for tool in VeniceApiProvider().native_tools()}
    entry = tools["generate_song"]
    # The blank model takes the default preset (Sonilo) with its 90 s duration default.
    answer = await entry["handler"]({"prompt": "a happy tune"}, engine)
    assert answer.startswith("The song request 'Sonilo'")
    # The quote carries the model and the duration alone: the prompt and the
    # other dials left the quote schema.
    assert quotes[0] == ("/audio/quote", {"model": "sonilo-v1-1-music", "duration_seconds": 90})
    assert hands[0]["preset"] == "Sonilo"
    assert hands[0]["cost"] == 0.26
    assert hands[0]["body"] == {"model": "sonilo-v1-1-music", "prompt": "a happy tune", "duration_seconds": 90}
    # The dials ride the queue body only where the model takes them.
    await entry["handler"]({"prompt": "a sad song", "model": "MiniMax", "lyrics": "oh no", "instrumental": True}, engine)
    assert quotes[1][1] == {"model": "minimax-music-v26"}


def test_the_song_catalog_bounds_by_the_cost_ceiling() -> None:
    # The floor band admits the cheapest request alone, a slide admits the
    # presets under it in catalog order, and the first admitted entry is the
    # default.
    floor = _song_tool(0.03)["parameters"]["properties"]["model"]
    assert floor["enum"] == ["ACE-Step"]
    assert floor["default"] == "ACE-Step"
    slide = _song_tool(0.2)["parameters"]["properties"]["model"]
    assert slide["enum"] == ["Lyria", "MiniMax", "ACE-Step"]
    assert slide["default"] == "Lyria"
    full = _song_tool()["parameters"]["properties"]["model"]
    assert full["enum"] == list(VENICE_MUSIC_MODELS)
    assert full["default"] == "Sonilo"


def test_the_song_menu_names_the_longest_admitted_song() -> None:
    # The floor band admits the cheapest request at its shortest song.
    assert song_menu(0.03) == "ACE-Step up to 60 s"
    # A bucket price admits the bucket its ceiling reaches.
    assert song_menu(0.05) == "ACE-Step up to 120 s"
    # A per-second price admits the seconds its ceiling reaches.
    assert song_menu(0.26) == "Sonilo up to 90 s, Lyria, MiniMax, ACE-Step"
    # The priciest default enters at the top of the slide, at its shortest song.
    assert song_menu(0.69) == "Sonilo up to 240 s, Seed Audio, Lyria, MiniMax, ACE-Step, ElevenLabs up to 60 s"
    # A model without a duration dial carries no length.
    assert longest_song("lyria-3-pro", 0.69) is None


async def test_the_song_tool_refuses_a_request_over_the_live_ceiling() -> None:
    quotes: list = []
    hands: list = []

    async def api_post(path, *, json_body=None, data=None, binary=False, timeout=120):
        quotes.append(json_body)
        # The quote prices the shortest song at 3 cents, every longer song at 4 cents.
        return {"quote": 0.03 if json_body.get("duration_seconds", 60) <= 60 else 0.04}, {}

    async def request_song(request):
        hands.append(request)
        return "The song request has been posted for approval."

    engine = SimpleNamespace(
        api_post=api_post, request_song=request_song, media_ceiling=_ceiling_of({"music": 0.03})
    )
    entry = _song_tool(0.03)
    # The floor band admits the shortest song alone: a longer song stays
    # before the approval, and the refusal names what the ceiling admits.
    answer = await entry["handler"]({"prompt": "a sad song", "duration_seconds": 90}, engine)
    assert answer.startswith(
        "Error: the song costs $0.04 on ACE-Step, over the music ceiling of $0.03: "
        "the bundled credit allowance runs low. Reachable now: ACE-Step up to 60 s. "
    )
    assert "harness:///provider/music.md" in answer
    assert hands == []
    # The blank model takes the admitted default at its default length.
    answer = await entry["handler"]({"prompt": "a sad song"}, engine)
    assert answer.startswith("The song request")
    assert (hands[0]["preset"], hands[0]["cost"]) == ("ACE-Step", 0.03)
    # A remembered preset outside the frozen list resolves through the full
    # catalog, and the live ceiling decides.
    engine.media_ceiling = _ceiling_of({"music": 0.2})
    answer = await entry["handler"]({"prompt": "x", "model": "Lyria"}, engine)
    assert answer.startswith("The song request")
    assert hands[-1]["preset"] == "Lyria"
    # No live ceiling admits every song.
    engine.media_ceiling = _ceiling_of({})
    answer = await entry["handler"]({"prompt": "a sad song", "duration_seconds": 210}, engine)
    assert answer.startswith("The song request")
    assert hands[-1]["body"]["duration_seconds"] == 210


async def test_the_music_tool_refuses_the_dials_a_model_lacks() -> None:
    async def api_post(path, **kwargs):
        return {"quote": 0.1}, {}

    engine = SimpleNamespace(api_post=api_post, request_song=None)
    tools = {tool["name"]: tool for tool in VeniceApiProvider().native_tools()}
    entry = tools["generate_song"]
    assert (await entry["handler"]({"prompt": "x", "model": "Lyria", "lyrics": "la"}, engine)).startswith("Error: the model Lyria takes no lyrics.")
    assert (await entry["handler"]({"prompt": "x", "model": "Seed Audio", "duration_seconds": 60}, engine)).startswith("Error: the model Seed Audio takes no duration dial.")
    assert (await entry["handler"]({"prompt": "a sad song", "model": "ACE-Step", "instrumental": True}, engine)).startswith("Error: the model ACE-Step takes no force_instrumental dial.")
    assert (await entry["handler"]({"prompt": "x", "model": "nope"}, engine)).startswith("Error: unknown song model nope.")
    assert "harness:///provider/music.md" in await entry["handler"]({"prompt": "x", "model": "nope"}, engine)
    assert (await entry["handler"]({"prompt": "x" * 5001, "model": "Lyria"}, engine)).startswith("Error: the prompt is over the 5000-character limit")
    assert (await entry["handler"]({"prompt": "x", "model": "Sonilo", "duration_seconds": 900}, engine)).startswith("Error: the duration_seconds of Sonilo")


async def test_the_music_tool_refuses_a_prompt_under_the_floor() -> None:
    quotes: list = []

    async def api_post(path, *, json_body=None, data=None, binary=False, timeout=120):
        quotes.append((path, json_body))
        return {"quote": 0.18}, {}

    engine = SimpleNamespace(api_post=api_post, request_song=None)
    entry = _song_tool()
    # MiniMax, ACE-Step, and ElevenLabs read a floor of 10 characters: the
    # refusal stays before the quote.
    for preset in ("MiniMax", "ACE-Step", "ElevenLabs"):
        answer = await entry["handler"]({"prompt": "a sad son", "model": preset}, engine)
        assert answer == f"Error: the prompt is under the 10-character minimum of the model {preset}."
    assert quotes == []
    # A prompt at the floor prices, and a model without the floor entry keeps
    # the non-empty rule alone. MiniMax rides with lyrics: it needs one of its
    # two dials.
    answer = await entry["handler"]({"prompt": "a sad song", "model": "MiniMax", "lyrics": "oh no"}, engine)
    assert answer == "Error: the song approval is not available here."
    answer = await entry["handler"]({"prompt": "a sad song", "model": "Lyria"}, engine)
    assert answer == "Error: the song approval is not available here."
    assert [body for _path, body in quotes] == [{"model": "minimax-music-v26"}, {"model": "lyria-3-pro"}]


async def test_the_music_tool_needs_lyrics_or_instrumental_on_minimax() -> None:
    hands: list = []

    async def api_post(path, *, json_body=None, data=None, binary=False, timeout=120):
        return {"quote": 0.18}, {}

    async def request_song(request):
        hands.append(request)
        return "The song request has been posted for approval."

    engine = SimpleNamespace(api_post=api_post, request_song=request_song)
    entry = _song_tool()
    # The queue refuses a bare prompt on MiniMax: the refusal stays before
    # the quote, and the gate stays open for a complete request.
    answer = await entry["handler"]({"prompt": "a sad song", "model": "MiniMax"}, engine)
    assert answer == (
        "Error: the model MiniMax needs lyrics or the instrumental dial: "
        "pass the lyrics it sings, or set instrumental for a track without vocals."
    )
    assert hands == []
    # Either dial completes the request.
    await entry["handler"]({"prompt": "a sad song", "model": "MiniMax", "lyrics": "oh no"}, engine)
    await entry["handler"]({"prompt": "a sad song", "model": "MiniMax", "instrumental": True}, engine)
    assert [hand["body"] for hand in hands] == [
        {"model": "minimax-music-v26", "prompt": "a sad song", "lyrics_prompt": "oh no"}
        , {"model": "minimax-music-v26", "prompt": "a sad song", "force_instrumental": True}
    ]
    # ACE-Step takes optional lyrics: a bare prompt reaches the approval.
    await entry["handler"]({"prompt": "a sad song", "model": "ACE-Step"}, engine)
    assert hands[-1]["body"] == {"model": "ace-step-15", "prompt": "a sad song", "duration_seconds": 60}
    # The model parameter names the models under the rule.
    description = entry["parameters"]["properties"]["model"]["description"]
    assert "Models that need lyrics or the instrumental dial: MiniMax." in description


async def test_the_music_tool_names_a_missing_approval_flow() -> None:
    async def api_post(path, **kwargs):
        return {"quote": 0.1}, {}

    engine = SimpleNamespace(api_post=api_post, request_song=None)
    tools = {tool["name"]: tool for tool in VeniceApiProvider().native_tools()}
    answer = await tools["generate_song"]["handler"]({"prompt": "x"}, engine)
    assert answer == "Error: the song approval is not available here."


async def test_the_music_tool_names_a_failed_quote() -> None:
    async def api_post(path, **kwargs):
        raise ChatError("http", "The provider endpoint /audio/quote returned an error (HTTP 500): boom")

    engine = SimpleNamespace(api_post=api_post, request_song=None)
    tools = {tool["name"]: tool for tool in VeniceApiProvider().native_tools()}
    answer = await tools["generate_song"]["handler"]({"prompt": "x"}, engine)
    assert answer.startswith("Error: the song quote failed:")


async def test_the_audio_flow_queues_polls_and_completes(monkeypatch) -> None:
    monkeypatch.setattr(audio_flow, "MUSIC_POLL_FIRST_SECONDS", 0)
    calls: list = []

    async def api_post(path, *, json_body=None, data=None, binary=False, timeout=120):
        calls.append((path, json_body))
        if path == "/audio/queue":
            return {"model": "sonilo-v1-1-music", "queue_id": "q1", "status": "QUEUED"}, {}
        if path == "/audio/complete":
            return {"ok": True}, {}
        if len(calls) == 2:
            # The first retrieve answers still processing.
            return {"status": "PROCESSING", "average_execution_time": 100}, {}
        return b"audiodata", {"content-type": "audio/mpeg"}

    name, data = await audio_flow.run_song(api_post, {"model": "sonilo-v1-1-music", "prompt": "x"})
    assert data == b"audiodata"
    assert name.startswith("sonilo-v1-1-music-") and name.endswith(".mp3")
    assert [path for path, _ in calls] == ["/audio/queue", "/audio/retrieve", "/audio/retrieve", "/audio/complete"]
    assert calls[1][1] == {"model": "sonilo-v1-1-music", "queue_id": "q1"}


async def test_the_audio_flow_fails_without_a_queue_id() -> None:
    async def api_post(path, **kwargs):
        return {"model": "m"}, {}

    with pytest.raises(ChatError):
        await audio_flow.queue_song(api_post, {"model": "m", "prompt": "x"})


async def test_the_retrieve_polls_stop_at_the_time_budget(monkeypatch) -> None:
    monkeypatch.setattr(audio_flow, "MUSIC_POLL_FIRST_SECONDS", 0)
    monkeypatch.setattr(audio_flow, "MUSIC_POLL_MAX_SECONDS", 0.05)
    monkeypatch.setattr(audio_flow, "VENICE_MUSIC_TIMEOUT", 0.05)

    async def api_post(path, **kwargs):
        return {"status": "PROCESSING", "average_execution_time": 100000}, {}

    with pytest.raises(ChatError) as caught:
        await audio_flow.retrieve_song(api_post, "m", "q1")
    assert "time budget" in str(caught.value)


def test_model_decision_request_asks_four_questions() -> None:
    body = model_decision_request("Madrang: fix this python bug")
    assert body["model"] == JEV_MODEL_ID
    assert body["state"] == "Madrang: fix this python bug"
    assert set(body["questions"]) == {"vision", "nsfw", "detail", "activity"}
    # The binary capabilities ask as noul, no options and no null answer.
    for trait in ("vision", "nsfw"):
        assert body["questions"][trait]["type"] == "noul"
        assert "criteria" not in body["questions"][trait]
    # The detail axis is one score question: an ordered rubric, concise end first.
    detail = body["questions"]["detail"]
    assert detail["type"] == "score"
    assert len(detail["criteria"]) == 3
    # The activity is one choice question: an option per activity, other holds no rubric.
    activity = body["questions"]["activity"]
    assert activity["type"] == "choice"
    assert set(activity["criteria"]) == {
        "coding", "reasoning", "writing", "roleplay", "storytelling", "imagination", "other"
    }
    assert activity["criteria"]["other"] is None


def test_trait_strengths_reads_and_clamps_the_probabilities() -> None:
    data = {"answers": {
        "vision": {"noul": 0.9}
      , "nsfw": {"probability": True}
      , "writing": {"value": 1.7}
      , "roleplay": {"probability": "high"}
      , "unknown question": {"probability": 0.8}
    }}
    # The readable fields parse, a boolean stays out, and the activities
    # never parse as noul judgments.
    assert trait_strengths(data) == {"vision": 0.9}
    # A boolean, a string, and a question outside the question set stay out.
    assert trait_strengths({}) == {}
    assert trait_strengths({"answers": {"vision": {"probability": None}}}) == {}


def test_activity_pick_reads_the_choice_answer() -> None:
    def pick(answer):
        return activity_pick({"answers": {"activity": answer}})
    # The live field and the drift guard both read.
    assert pick({"choice": "coding"}) == "coding"
    assert pick({"pick": "roleplay"}) == "roleplay"
    # The other option, a word outside the list, and a missing judgment name no activity.
    assert pick({"choice": "other"}) is None
    assert pick({"choice": "long context"}) is None
    assert pick({"probability": {"coding": 0.9}}) is None
    assert activity_pick({}) is None


def test_trait_strengths_names_the_activity_at_its_probability() -> None:
    data = {"answers": {"activity": {
        "choice": "coding"
      , "probability": {"coding": 0.8, "other": 0.2}
    }}}
    # The picked activity rides the strengths at its own option probability.
    assert trait_strengths(data) == {"coding": 0.8}
    # A drifted map field keeps the activity out of the pairs, the pick still filters.
    drifted = {"answers": {"activity": {"choice": "coding", "weights": {"coding": 0.7}}}}
    assert trait_strengths(drifted) == {}
    assert activity_pick(drifted) == "coding"


def test_trait_strengths_reads_the_detail_axis_as_one_side() -> None:
    def detail_answer(answer):
        return trait_strengths({"answers": {"detail": answer}})
    # Each end names its side at the distance from the rubric middle.
    assert detail_answer({"score": 0.4}) == {"concise answers": pytest.approx(0.6)}
    assert detail_answer({"score": 1.9}) == {"thorough answers": pytest.approx(0.9)}
    # A score past the rubric clamps onto its end.
    assert detail_answer({"score": 5}) == {"thorough answers": 1.0}
    assert detail_answer({"score": -1}) == {"concise answers": 1.0}
    # A score near the middle names a side under the threshold: the walk keeps the size open.
    assert detail_answer({"score": 1.27}) == {"thorough answers": 0.27}
    # One axis answers with one side, never both ends at once.
    for score in (0.0, 0.7, 1.0, 1.3, 2.0):
        sides = set(detail_answer({"score": score})) & {"concise answers", "thorough answers"}
        assert len(sides) == 1
    # The drift guard reads the value field, the unreadable answers stay out.
    assert detail_answer({"value": 0.2}) == {"concise answers": 0.8}
    assert detail_answer({"score": "low"}) == {}
    assert detail_answer({"probability": 0.9}) == {}


def test_select_preset_filters_then_scores_the_survivors() -> None:
    # No trait at the threshold: every enabled preset survives, and the score
    # picks the richest cheap one. DeepSeek Flash carries four traits at
    # 2.895 operating. The Gemini 4 trio sets the enabled score span at 40.
    # The four-point index lead of Kimi Flash over DeepSeek Flash (44 over
    # 40) reads 0.10 traits, under the price gap of 0.138 at the open
    # pressure. DeepSeek Flash takes the generic sets at every open pressure.
    assert select_preset({}) == "DeepSeek Flash"
    assert select_preset({"vision": VENICE_ROUTING_TRAIT_AT - 0.01}) == "DeepSeek Flash"
    # A needed trait removes the presets that miss it: DeepSeek Flash keeps
    # the plain vision pick, and the coding sets need the coding carriers.
    assert select_preset({"vision": 0.9}) == "DeepSeek Flash"
    assert select_preset({}, activity="coding") == "DeepSeek Flash"
    # The roleplay tier belongs to Aion alone: the disabled Mini left it the
    # sole carrier, and its price reads over the cost ceiling, so no enabled
    # preset carries the need at any ratio.
    assert select_preset({}, activity="roleplay") is None
    assert select_preset({}, activity="roleplay", ratio=1.22) is None
    assert select_preset({}, activity="roleplay", ratio=1.25) is None
    # The thorough answers pick lands on Kimi Pro at the open routing. A drawn
    # balance keeps it behind the cost bar to ratio 1.70, and no cheaper
    # preset carries the trait alone.
    assert select_preset({"thorough answers": 0.9}) == "Kimi Pro"
    assert select_preset({"thorough answers": 0.9}, ratio=1.3) is None
    assert select_preset({"thorough answers": 0.9}, ratio=1.71) == "Kimi Pro"
    # The rising cost bar: Kimi Pro alone carries vision with writing, the bar
    # keeps it out to ratio 1.70 and frees it from 1.71.
    assert select_preset({"vision": 0.9, "writing": 0.9}) == "Kimi Pro"
    assert select_preset({"vision": 0.9, "writing": 0.9}, ratio=1.70) is None
    assert select_preset({"vision": 0.9, "writing": 0.9}, ratio=1.71) == "Kimi Pro"
    # The nsfw need dies unless the session allows it: behind the gate Qwen
    # answers the need, the cheapest enabled nsfw carrier, with the gate
    # closed the generic pick returns.
    assert select_preset({"nsfw": 0.9}, nsfw_allowed=True) == "Qwen"
    assert select_preset({"nsfw": 0.9}) == "DeepSeek Flash"
    # The picked activity filters at any strength: the choice question has
    # no threshold of its own.
    assert select_preset({}, activity="reasoning") == "DeepSeek Flash"
    # No enabled preset carries vision and storytelling together.
    assert select_preset({"vision": 0.9}, activity="storytelling") is None
    # Qwen Lite sole-carries the vision, reasoning, and concise answers trio.
    assert select_preset({"vision": 0.9, "reasoning": 0.9, "concise answers": 0.9}) == "Qwen Lite"


def test_the_quirk_malus_costs_a_preset_like_half_a_trait() -> None:
    # The rule: two quirks read like one missing positive trait.
    assert VENICE_ROUTING_QUIRK_MALUS == 0.5
    # The trait contests keep their quirk carriers: Qwen Lite sole-carries
    # the vision, reasoning, and concise answers trio.
    assert select_preset({"vision": 0.9, "reasoning": 0.9, "concise answers": 0.9}) == "Qwen Lite"
    # Qwen sole-carries vision with nsfw behind the gate.
    assert select_preset({"vision": 0.9, "nsfw": 0.9}, nsfw_allowed=True) == "Qwen"
    # The low band holds the cheap tier. The bar of 1.35 at 0.90 admits Qwen
    # 4 Lite and Nemotron Lightning, and Mistral Nano at 1.908 waits for the
    # bar of 1.98 at 0.91. There it wins the generic set on its index lead
    # (34 over 24), a lead of 0.25 traits over a price gap of 0.144.
    assert select_preset({}, ratio=0.90) == "Qwen 4 Lite"
    assert select_preset({}, ratio=0.91) == "Mistral Nano"


def test_the_intelligence_index_weighs_one_trait_over_the_enabled_span() -> None:
    # The span of the enabled scores reads one trait, and an unlisted
    # preset reads the mean: the relay pair sits at the middle of the tie.
    assert VENICE_ROUTING_INTELLIGENCE_SPAN == 1.0
    # The Gemini 4 trio sets the enabled score span at 40 (59 over 19), so
    # an index point weighs 0.025. Kimi Flash (44 at 5.196 operating) reads a
    # four-point index lead over DeepSeek Flash (40 at 2.895 operating). The
    # lead reads 0.10 traits, under the price gap of 0.138 at the open
    # pressure and of 0.299 at the floor. DeepSeek Flash holds the generic
    # and vision sets at every pressure, and Kimi Flash reads unreachable.
    assert select_preset({}) == "DeepSeek Flash"
    assert select_preset({"vision": 0.9}) == "DeepSeek Flash"
    assert select_preset({"vision": 0.9}, ratio=1.0) == "DeepSeek Flash"
    assert select_preset({"vision": 0.9}, ratio=1.4) == "DeepSeek Flash"
    assert select_preset({"vision": 0.9}, ratio=1.5) == "DeepSeek Flash"
    assert select_preset({"vision": 0.9, "coding": 0.9}) == "DeepSeek Flash"
    # The concise answers set reads Qwen Lite at every pressure. It reads the
    # mean fill of the listed scores (36.04), and Gemini reads half a trait
    # more on the set at seven times the price.
    assert select_preset({"concise answers": 0.9}) == "Qwen Lite"
    assert select_preset({"concise answers": 0.9}, ratio=1.0) == "Qwen Lite"
    assert select_preset({"concise answers": 0.9}, ratio=1.4) == "Qwen Lite"
    assert select_preset({"concise answers": 0.9}, ratio=1.75) == "Qwen Lite"


def test_selectable_presets_names_the_live_reach_of_the_routing() -> None:
    # The routing floor closes the routing: no preset stays reachable.
    assert selectable_presets(0.88) == set()
    # A healthy balance reads ungated: every enabled preset under the cost
    # ceiling that wins a set stays reachable, DeepSeek Flash and Kimi Pro
    # included. Aion reads over the ceiling and wins no set at any ratio.
    healthy = selectable_presets(None)
    assert {"DeepSeek Flash", "Gemini", "Kimi Pro", "Qwen", "Qwen Lite", "Qwen Max"} <= healthy
    assert "Aion" not in healthy
    # DeepSeek Lite reads disabled, and a disabled preset wins no set at any
    # ratio: the concise answers with writing sets keep no enabled carrier.
    assert "DeepSeek Lite" not in selectable_presets(1.4)
    # DeepSeek Flash takes the generic sets at every open pressure. Kimi
    # Flash carries the same four traits at a higher price under a lead of
    # 0.10 traits, and MiMo under a lower index, so both win no set and read
    # unreachable on both sides.
    assert "DeepSeek Flash" in selectable_presets(None)
    assert "DeepSeek Flash" in selectable_presets(1.4)
    assert "Kimi Flash" not in selectable_presets(None)
    assert "Kimi Flash" not in selectable_presets(1.4)
    assert "Kimi Flash" not in selectable_presets(1.75)
    assert "MiMo" not in selectable_presets(None)
    assert "MiMo" not in selectable_presets(1.4)
    # The cost bar holds the costly tier out under its top mark: the two
    # free near the top of the line, Qwen Max from 1.689 and Kimi Pro from
    # 1.701. Aion frees at no ratio: its price reads over the cost ceiling.
    for name in ("Kimi Pro", "Qwen Max"):
        assert name not in selectable_presets(1.68)
        assert name in selectable_presets(1.75)
    # A shadowed preset never wins at any pressure: a cheaper or richer
    # preset answers every request it could. Flash answers every set GLM
    # Vision, Grok, and MiMo carried, and Kimi answers every set DeepSeek
    # Pro carried since its price fell under Pro's. The enabled Gemini 4
    # trio and MiniMax win no contest at any open ratio, and the cost
    # ceiling keeps Grok, Carbon, and Neon out at every ratio.
    for ratio in (None, 1.0, 1.2, 1.25, 1.4):
        assert {
            "Kimi Flash", "DeepSeek Pro", "MiMo", "GLM 1M", "GLM Vision", "Grok", "Inkling", "MiniMax", "Nemotron Ultra"
          , "Nemotron Lightning", "Gemini Hydrogen", "Gemini Carbon", "Gemini Neon", "Ergo", "Hy4"
        }.isdisjoint(selectable_presets(ratio))
    # The floor band leaves the cheapest enabled preset alone from 0.89.
    # Qwen 4 Lite holds the band alone to 0.909, and Mistral Nano joins it
    # from 0.910 and holds it to 0.913.
    # Nemotron Lightning reads unreachable at 0.89, 0.90, and 0.91.
    assert selectable_presets(0.89) == {"Qwen 4 Lite"}
    assert selectable_presets(0.90) == {"Qwen 4 Lite"}
    assert selectable_presets(0.91) == {"Qwen 4 Lite", "Mistral Nano"}
    assert "Qwen 4 Lite" not in selectable_presets(0.95)
    assert "Nemotron Lightning" not in selectable_presets(0.89)
    assert "Nemotron Lightning" not in selectable_presets(0.90)
    assert "Nemotron Lightning" not in selectable_presets(0.91)
    # The nsfw needs ride the 18+ gate: Qwen wins only through an nsfw
    # need, Qwen Max keeps a clean path (the coding, reasoning, and
    # thorough answers trio it alone carries), and Aion reads over the cost
    # ceiling on both paths.
    gated = selectable_presets(None, nsfw_allowed=False)
    assert "Qwen" not in gated
    assert "Qwen Max" in gated
    assert "Aion" not in gated


def test_the_vision_image_limit_names_the_backend_ceiling() -> None:
    provider = VeniceApiProvider()
    # The MiMo entry names the live refusal: the backend takes four
    # images a request whatever the spec publishes.
    assert provider.vision_image_limit("MiMo") == 4
    assert provider.vision_image_limit("xiaomi-mimo-v2-6-flash") == 4
    # The Gemini presets name the rule of the spec: supportsMultipleImages
    # reads false, so one image rides a request.
    assert provider.vision_image_limit("Gemini") == 1
    assert provider.vision_image_limit("Gemini Hydrogen") == 1
    assert provider.vision_image_limit("gemini-4-carbon") == 1
    assert provider.vision_image_limit("Gemini Neon") == 1
    # The rest of the catalog and the unknown ids name no ceiling.
    assert provider.vision_image_limit("Kimi Flash") is None
    assert provider.vision_image_limit("Kimi Pro") is None
    assert provider.vision_image_limit("no-such-model") is None


def test_negative_traits_name_the_quirks_of_the_entry() -> None:
    provider = VeniceApiProvider()
    # A preset name and its raw id resolve the quirks of the entry.
    assert provider.negative_traits("Qwen") == ("eager reader", "stiff prose")
    assert provider.negative_traits("qwen-3-8-27b") == ("eager reader", "stiff prose")
    assert provider.negative_traits("Qwen Max") == ("eager reader", "stiff prose")
    # The rest of the catalog and the unknown ids name none.
    assert provider.negative_traits("Gemma") == ("narrow tools",)
    assert provider.negative_traits("MiMo") == ()
    assert provider.negative_traits("no-such-model") == ()


def test_the_default_model_rides_the_best_value_preset() -> None:
    # The value pick is the enabled preset with the best intelligence
    # index a dollar of workload cost buys, computed from the live catalog:
    # Qwen 4 Lite leads (24 over 0.78), Mistral Nano follows (34 over
    # 1.908), DeepSeek Flash comes third (40 over 2.895).
    # A preset without a score stays out of the contest.
    assert best_value_preset() == "Qwen 4 Lite"
    assert VeniceApiProvider().default_model() == "Qwen 4 Lite"


def test_the_automatic_selection_stays_under_the_cost_ceiling() -> None:
    # A preset priced over VENICE_ROUTING_COST_CEILING never joins the
    # automatic selection, whatever the credit ratio: the bar never reads
    # over the ceiling, the selection never lands on the preset, the
    # overload ladder never steps onto it, and the default model never
    # rides it. A preset at or under the ceiling clears the bar at the open
    # routing.
    assert VENICE_ROUTING_COST_CEILING == 50.0
    provider = VeniceApiProvider()
    over = {
        name for name, preset in VENICE_CHAT_PRESETS.items()
        if preset.get("cost", 0.0) > VENICE_ROUTING_COST_CEILING
    }
    ids = [
        variant
        for preset in VENICE_CHAT_PRESETS.values()
        for variant in (preset.get("normal"), preset.get("nsfw"))
        if variant
    ]
    for model in ids:
        assert provider.preset_fallback(model) not in over
    assert best_value_preset() not in over
    for ratio in (None, 0.89, 0.95, 1.0, 1.1, 1.2, 1.24, 1.25, 1.3, 1.4, 1.5, 2.0, 10.0):
        bar = routing_cost_bar(ratio)
        assert bar is not None and bar <= VENICE_ROUTING_COST_CEILING
        assert over.isdisjoint(selectable_presets(ratio))
    for name, preset in VENICE_CHAT_PRESETS.items():
        if not preset.get("disabled") and name not in over:
            assert routing_cost_bar(None) >= preset.get("cost", 0.0)


def test_the_top_credit_ratio_reaches_the_cost_ceiling() -> None:
    # Venice banks at most three allowances, so a full bank reads the credit
    # ratio 3 at the start of a cycle. There the cost bar reads the cost
    # ceiling, the maximum allowed operating cost, and every enabled preset
    # priced at or under the ceiling clears the bar.
    bar = routing_cost_bar(3.0)
    assert bar == VENICE_ROUTING_COST_CEILING
    for name, preset in VENICE_CHAT_PRESETS.items():
        cost = preset.get("cost", 0.0)
        if not preset.get("disabled") and cost <= VENICE_ROUTING_COST_CEILING:
            assert cost <= bar, name


def test_the_cost_bar_reaches_the_ceiling_at_its_mark_and_no_earlier() -> None:
    # The rule: the cost ceiling reads reachable at VENICE_ROUTING_COST_BAR_AT
    # and at every ratio over it, and at no ratio under it. Under the mark the
    # bar rises on one straight line: it reads the cheapest enabled preset at
    # the routing floor, and its step a unit of ratio reads the same on the
    # whole line.
    mark = routing_decisions.VENICE_ROUTING_COST_BAR_AT
    floor = routing_decisions.VENICE_CREDIT_ROUTING_FLOOR
    cheapest = min(
        preset.get("cost", 0.0)
        for preset in VENICE_CHAT_PRESETS.values()
        if not preset.get("disabled")
    )
    under = [routing_cost_bar(floor + (mark - floor) * part / 1000) for part in range(1000)]
    assert max(under) < VENICE_ROUTING_COST_CEILING
    assert abs(under[0] - cheapest) < 1e-9
    steps = [b - a for a, b in zip(under, under[1:])]
    assert min(steps) > 0
    assert max(steps) - min(steps) < 1e-9
    for ratio in (mark, mark + 0.01, 2.0, 3.0):
        assert routing_cost_bar(ratio) == VENICE_ROUTING_COST_CEILING


def test_a_none_ceiling_leaves_the_selection_unbarred(monkeypatch) -> None:
    # A ceiling of None lifts the bar: it reads None at and above the routing
    # floor, on an unread ratio included, and the ladder steps past the
    # former ceiling again. The floor keeps its pin to the cheapest enabled
    # preset.
    monkeypatch.setattr(routing_decisions, "VENICE_ROUTING_COST_CEILING", None)
    monkeypatch.setattr(venice_provider_module, "VENICE_ROUTING_COST_CEILING", None)
    assert routing_cost_bar(None) is None
    assert routing_cost_bar(1.0) is None
    assert routing_cost_bar(0.885) is not None
    assert VeniceApiProvider().preset_fallback("z-ai-glm-5-3") == "Aion"


def test_extra_payload_caps_the_output_tokens_of_a_known_model() -> None:
    provider = VeniceApiProvider()
    # A preset name resolves to its id and carries the ceiling of the live list.
    payload = provider.extra_payload(7, "MiniMax")
    assert payload["model"] == "minimax-m4"
    assert payload["max_tokens"] == 131072
    # A raw id passes through and takes its own ceiling.
    payload = provider.extra_payload(7, "kimi-k3-1-pro")
    assert payload["model"] == "kimi-k3-1-pro"
    assert payload["max_tokens"] == 131072
    # The 18+ variant carries the ceiling of its own id.
    payload = provider.extra_payload(7, "GLM Lite", nsfw=True)
    assert payload["model"] == "olafangensan-glm-4.7-flash-heretic"
    assert payload["max_tokens"] == 24000
    # An unknown model sends no cap: the backend default holds.
    payload = provider.extra_payload(7, "no-such-model")
    assert "max_tokens" not in payload
    # No model at all leaves the payload model alone.
    assert "model" not in provider.extra_payload(7)


def test_qwen_4_lite_and_the_gemini_4_trio_ride_the_enabled_catalog() -> None:
    provider = VeniceApiProvider()
    # The four presets carry no disabled key.
    for name in ("Gemini Hydrogen", "Gemini Carbon", "Gemini Neon", "Qwen 4 Lite"):
        assert not VENICE_CHAT_PRESETS[name].get("disabled")
    # Each resolves to its id, reads images, carries the 64K output cap
    # of the live list, and names its context window.
    for name, model, window in (
        ("Gemini Hydrogen", "gemini-4-hydrogen", 1_000_000), ("Gemini Carbon", "gemini-4-carbon", 1_000_000)
      , ("Gemini Neon", "gemini-4-neon", 1_000_000), ("Qwen 4 Lite", "qwen-4-35b-a3b", 500_000)
    ):
        assert reads_images(provider, name) is True
        payload = provider.extra_payload(7, name)
        assert payload["model"] == model
        assert payload["max_tokens"] == 65536
        assert provider.context_length(name) == window
    # MiniMax names the 1M window of its model.
    assert VeniceApiProvider().context_length("MiniMax") == 1_000_000


def test_the_inkling_preset_rides_inkling_2_mini() -> None:
    provider = VeniceApiProvider()
    # The preset resolves to its id, reads images, and carries the 131K
    # output cap and the 512K context of the live list.
    assert "inkling-2-mini" in provider.models
    assert reads_images(provider, "Inkling") is True
    payload = provider.extra_payload(7, "Inkling")
    assert payload["model"] == "inkling-2-mini"
    assert payload["max_tokens"] == 131072
    assert provider.context_length("Inkling") == 524_288


def test_the_nemotron_presets_sit_in_price_order() -> None:
    provider = VeniceApiProvider()
    # Lightning, Super, Ultra: the catalog order follows the price.
    order = [name for name in VENICE_CHAT_PRESETS if name.startswith("Nemotron")]
    assert order == ["Nemotron Lightning", "Nemotron Super", "Nemotron Ultra"]
    assert [VENICE_CHAT_PRESETS[name]["cost"] for name in order] == [1.2, 5.54, 14.8]
    # Lightning rides its id with the 32K output cap of the live list.
    payload = provider.extra_payload(7, "Nemotron Lightning")
    assert payload["model"] == "nvidia-nemotron-3-5-lightning-30b-a3b"
    assert payload["max_tokens"] == 32768
    # The overload ladder keeps its shape around the preset: Qwen 4 Lite
    # sits under it, and Mistral Nano and MiMo over it.
    assert provider.preset_fallback("qwen-4-35b-a3b") == "Nemotron Lightning"
    assert provider.preset_fallback("nvidia-nemotron-3-5-lightning-30b-a3b") == "Mistral Nano"
    assert provider.preset_fallback("mistral-5-nano") == "MiMo"


def test_the_gemma_preset_carries_no_18_plus_variant() -> None:
    provider = VeniceApiProvider()
    # The removed id sits in no table of the provider and takes no output
    # cap, and the preset resolves to its one id behind the gate too.
    for table in (provider.models, provider.context_lengths, provider.vision_models):
        assert "gemma-4-uncensored" not in table
    assert "max_tokens" not in provider.extra_payload(7, "gemma-4-uncensored")
    assert VENICE_CHAT_PRESETS["Gemma"].get("nsfw") is None
    # The nsfw trait rode the variant: the preset keeps its three other traits.
    assert VENICE_CHAT_PRESETS["Gemma"]["traits"] == ["vision", "reasoning", "imagination"]
    assert provider.request_model("Gemma", nsfw=True) == "google-gemma-4-31b-it"


def test_analyze_image_rides_the_uncensored_deepseek_flash_build() -> None:
    provider = VeniceApiProvider()
    # The vision model of the tool is the 18+ variant of DeepSeek Flash,
    # and it sits in the vision set of the provider.
    assert provider.vision_model == "deepseek-v4-1-flash-1017-uncensored"
    assert VENICE_CHAT_PRESETS["DeepSeek Flash"]["nsfw"] == provider.vision_model
    assert provider.vision_model in provider.vision_models


def test_every_18_plus_variant_rides_its_preset_behind_the_gate() -> None:
    provider = VeniceApiProvider()
    # The rule holds for every preset that names a variant. The gate
    # resolves the preset name onto the variant, and the variant carries
    # the output cap of the live list. It reads images when its preset
    # carries the vision trait. The resolvers of the provider read it like
    # the normal id: the variant keeps the capabilities of its preset.
    carriers = [name for name, preset in VENICE_CHAT_PRESETS.items() if preset.get("nsfw")]
    assert carriers
    for name in carriers:
        preset = VENICE_CHAT_PRESETS[name]
        variant, normal = preset["nsfw"], preset["normal"]
        assert provider.request_model(name, nsfw=True) == variant
        assert provider.request_model(name) == normal
        payload = provider.extra_payload(7, name, nsfw=True)
        assert payload["model"] == variant
        assert payload["max_tokens"] == VENICE_CHAT_COMPLETION_TOKENS[variant]
        assert reads_images(provider, variant) is ("vision" in preset["traits"])
        assert provider.preset_name(variant) == name
        for resolve in (
            provider.tool_filter, provider.vision_image_limit, provider.negative_traits
          , provider.mcp_tools_allowed, provider.preset_fallback
        ):
            assert resolve(variant) == resolve(normal)


def test_every_catalog_id_reads_its_side_tables() -> None:
    provider = VeniceApiProvider()
    # The rule holds for every id of the catalog, the variants included.
    # Each id carries its output cap into the request. Each id reads images
    # when its preset carries the vision trait.
    for name, preset in VENICE_CHAT_PRESETS.items():
        for model_id in (preset["normal"], preset.get("nsfw")):
            if not model_id:
                continue
            assert model_id in VENICE_CHAT_COMPLETION_TOKENS, (name, model_id)
            payload = provider.extra_payload(7, model_id)
            assert payload["model"] == model_id
            assert payload["max_tokens"] == VENICE_CHAT_COMPLETION_TOKENS[model_id]
            assert reads_images(provider, model_id) is ("vision" in preset["traits"]), (name, model_id)


def test_the_provider_tables_carry_the_catalog_ids_alone() -> None:
    provider = VeniceApiProvider()
    # The rule holds for every table of the provider: each row belongs to a
    # preset of the catalog, the 18+ variant of a preset included. A model
    # that leaves the catalog takes its rows along.
    catalog = {
        preset[key]
        for preset in VENICE_CHAT_PRESETS.values()
        for key in ("normal", "nsfw")
        if preset.get(key)
    }
    assert set(VENICE_CHAT_COMPLETION_TOKENS) == catalog
    assert provider.vision_models == {
        preset[key]
        for preset in VENICE_CHAT_PRESETS.values()
        for key in ("normal", "nsfw")
        if preset.get(key) and "vision" in preset["traits"]
    }
    assert set(provider.models) <= catalog
    assert set(provider.context_lengths) <= catalog


def test_ergo_and_hy4_ride_the_enabled_catalog() -> None:
    provider = VeniceApiProvider()
    # Both resolve to their id and carry the output cap and the context
    # window of the live list. The traits follow the flags: Ergo reads no
    # images, and Hy4 reads images on the live vision flag.
    for name, model, cap, window, traits, images in (
        ("Ergo", "amazon-ergo-1-0", 131072, 1_048_568, ["long context", "coding", "reasoning"], False)
      , ("Hy4", "hy4", 64000, 1_048_576, ["long context", "vision", "coding", "reasoning"], True)
    ):
        entry = VENICE_CHAT_PRESETS[name]
        assert not entry.get("disabled")
        assert entry["traits"] == traits
        payload = provider.extra_payload(7, name)
        assert payload["model"] == model
        assert payload["max_tokens"] == cap
        assert provider.context_length(name) == window
        assert reads_images(provider, name) is images


async def test_the_render_tools_follow_the_tables_of_every_preset() -> None:
    # Every curated id reads its side tables, and no dead id sits in them.
    generate_ids = {entry["model"] for entry in VENICE_IMAGE_MODELS.values()}
    edit_ids = {entry["model"] for entry in VENICE_EDIT_MODELS.values()}
    assert set(VENICE_IMAGE_DIALECTS) == generate_ids
    assert set(VENICE_IMAGE_PROMPT_LIMITS) == generate_ids | edit_ids
    assert VENICE_EDIT_TIER_MODELS <= edit_ids
    assert VENICE_IMAGE_QUALITY_MODELS <= generate_ids
    assert VENICE_EDIT_QUALITY_MODELS <= edit_ids
    assert set(VENICE_EDIT_MODEL_RESOLUTIONS) <= edit_ids
    posts: list = []
    billed: list = []

    async def api_post(path, *, json_body=None, data=None, binary=False, timeout=120):
        posts.append((path, json_body))
        if binary:
            return b"pngdata", {"content-type": "image/png"}
        return {"images": [base64.b64encode(b"png").decode()]}, {}

    async def add_media_cost(amount):
        billed.append(amount)

    async def send_file(name, raw):
        return f"The file {name} has been sent."

    engine = SimpleNamespace(fetch_url=None, api_post=api_post, send_file=send_file, channel_nsfw=None, add_media_cost=add_media_cost)
    tools = {tool["name"]: tool for tool in VeniceApiProvider().native_tools()}
    generate, edit = tools["generate_image"]["handler"], tools["edit_image"]["handler"]

    async def check_prompt_cap(handler, name, model, ask):
        # A prompt at the limit of the model goes out, and one character
        # more refuses before the request.
        limit = VENICE_IMAGE_PROMPT_LIMITS[model]
        sent, reported = len(posts), len(billed)
        answer = await handler({**ask, "prompt": "a" * limit}, engine)
        assert not answer.startswith("Error"), (name, answer)
        answer = await handler({**ask, "prompt": "a" * (limit + 1)}, engine)
        assert answer == f"Error: the prompt is over the {limit}-character limit of the model {name}."
        # The two calls send one request and report one price: the refusal
        # sends none and reports none.
        assert (len(posts), len(billed)) == (sent + 1, reported + 1), name

    # The generate request follows the dialect, the quality set, and the
    # price of each preset.
    for name, entry in VENICE_IMAGE_MODELS.items():
        model = entry["model"]
        dialect = VENICE_IMAGE_DIALECTS[model]
        reported = len(billed)
        answer = await generate({"prompt": "a cat", "model": name, "aspect_ratio": "16:9"}, engine)
        assert not answer.startswith("Error"), (name, answer)
        body = posts[-1][1]
        assert body["model"] == model
        assert body.get("resolution") == (VENICE_IMAGE_RESOLUTION if dialect == "resolution" else None), name
        assert body.get("quality") == (VENICE_IMAGE_QUALITY if model in VENICE_IMAGE_QUALITY_MODELS else None), name
        if dialect == "pixel":
            # The pixel model maps the ratio to width and height.
            assert (body["width"], body["height"]) == VENICE_PIXEL_RATIOS["16:9"], name
            assert "aspect_ratio" not in body, name
        else:
            assert body["aspect_ratio"] == "16:9", name
        # One answered render reports the price of its preset once.
        assert billed[reported:] == [entry["cost"]], name
        await check_prompt_cap(generate, name, model, {"model": name})
    # The edit request follows the tier set and the price of each preset,
    # and the max_images key gates the extra images.
    for name, entry in VENICE_EDIT_MODELS.items():
        model = entry["model"]
        ask = {"image": "https://example.com/pic.png", "prompt": "add a red dot", "model": name}
        reported = len(billed)
        answer = await edit(ask, engine)
        assert not answer.startswith("Error"), (name, answer)
        body = posts[-1][1]
        assert body["model"] == model
        tiered = model in VENICE_EDIT_TIER_MODELS
        assert body.get("resolution") == (VENICE_EDIT_MODEL_RESOLUTIONS.get(model, VENICE_IMAGE_RESOLUTION) if tiered else None), name
        assert body.get("quality") == (VENICE_IMAGE_QUALITY if model in VENICE_EDIT_QUALITY_MODELS else None), name
        # One answered edit reports the price of its preset once.
        assert billed[reported:] == [entry["cost"]], name
        await check_prompt_cap(edit, name, model, {"image": ask["image"], "model": name})
        if "max_images" not in entry:
            # A model without the key composites no extra image.
            sent = len(posts)
            answer = await edit({**ask, "extra_images": ["https://example.com/layer.png"]}, engine)
            assert answer.startswith(f"Error: the model {name} composites no extra image."), name
            assert len(posts) == sent, name
            continue
        # An uncapped model takes any count, and a capped one stops at its
        # ceiling. A ceiling of one takes no extra image, so no call sits at
        # that ceiling.
        cap = entry["max_images"]
        if cap is None or cap >= 2:
            extras = 1 if cap is None else cap - 1
            answer = await edit({**ask, "extra_images": [f"https://example.com/{i}.png" for i in range(extras)]}, engine)
            assert not answer.startswith("Error"), (name, answer)
            path, body = posts[-1]
            assert path == "/image/multi-edit" and len(body["images"]) == 1 + extras, name
        if cap is not None:
            sent = len(posts)
            answer = await edit({**ask, "extra_images": [f"https://example.com/{i}.png" for i in range(cap)]}, engine)
            assert answer == f"Error: the model {name} takes at most {cap} input images ({cap + 1} asked).", name
            assert len(posts) == sent, name


async def test_decide_model_posts_and_selects_the_preset() -> None:
    provider = VeniceApiProvider()
    answer = {"answers": {
        "vision": {"probability": 0.91}
      , "activity": {"choice": "coding", "probability": {"coding": 0.3, "other": 0.7}}
    }}
    session = FakeSession(FakeResponse(200, answer))
    # The weak option probability still filters: the choice pick carries no threshold.
    assert await provider.decide_model(session, "test-key", "Madrang: hi") == ("DeepSeek Flash", "coding")
    url, kwargs = session.calls[0]
    assert url == "https://api.venice.ai/api/v1/decisions"
    assert kwargs["headers"]["Authorization"] == "Bearer test-key"
    assert kwargs["json"]["model"] == JEV_MODEL_ID
    assert kwargs["json"]["state"] == "Madrang: hi"
    # The questions: two noul, one score, one choice.
    assert set(kwargs["json"]["questions"]) == {"vision", "nsfw", "detail", "activity"}
    # The nsfw need dies unless the session allows it: the discard lands on
    # the generic pick, and behind the gate Qwen answers the need, the
    # cheapest enabled nsfw carrier. The answer carries no activity choice
    # either way.
    nsfw = FakeSession(FakeResponse(200, {"answers": {"nsfw": {"probability": 0.9}}}))
    assert await provider.decide_model(nsfw, "test-key", "Madrang: hi") == ("DeepSeek Flash", None)
    allowed = FakeSession(FakeResponse(200, {"answers": {"nsfw": {"probability": 0.9}}}))
    assert await provider.decide_model(allowed, "test-key", "Madrang: hi", nsfw_allowed=True) == ("Qwen", None)


async def test_decide_model_answers_none_on_failures() -> None:
    provider = VeniceApiProvider()
    assert await provider.decide_model(FakeSession(FakeResponse(500, {"error": "beta"})), "k", "hi") is None
    assert await provider.decide_model(FakeSession(FakeResponse(200, ValueError("not json"))), "k", "hi") is None
    assert await provider.decide_model(FakeSession(ClientConnectionError("boom")), "k", "hi") is None
    # An answer with no readable judgment keeps the configured model.
    empty = FakeSession(FakeResponse(200, {"answers": {}}))
    assert await provider.decide_model(empty, "k", "hi") is None
    # A low answer on the noul questions routes like a plain conversation.
    low = FakeSession(FakeResponse(200, {"answers": {"vision": {"probability": 0.1}, "nsfw": {"probability": 0.1}}}))
    assert await provider.decide_model(low, "k", "hi") == ("DeepSeek Flash", None)


def test_tool_filter_names_the_fixed_tool_presets() -> None:
    provider = VeniceApiProvider()
    fixed = frozenset(VENICE_FIXED_TOOLS)
    # The disabled Gemma resolves the filter through its name and its id.
    assert provider.tool_filter("Gemma") == fixed
    assert provider.tool_filter("google-gemma-4-31b-it") == fixed
    # The Qwen pair carries no filter: the full tool set rides its requests.
    assert provider.tool_filter("Qwen") is None
    assert provider.tool_filter("Qwen Max") is None
    assert provider.tool_filter("qwen-3-8-2-4t-a95b") is None
    # The rest of the catalog takes the full tool set.
    assert provider.tool_filter("Qwen Lite") is None
    assert provider.tool_filter("DeepSeek Lite") is None
    assert provider.tool_filter("kimi-k3") is None
    assert provider.tool_filter("no-such-model") is None


def test_the_fixed_tool_list_holds_the_small_answer_tools() -> None:
    assert set(VENICE_FIXED_TOOLS) == {
        "ask_question", "set_activity"
      , "generate_image", "edit_image", "remove_background", "generate_song"
    }


def test_mcp_tools_allowed_bars_the_gemini_preset() -> None:
    provider = VeniceApiProvider()
    # The preset name and the model id of Gemini bar the MCP tools.
    assert provider.mcp_tools_allowed("Gemini") is False
    assert provider.mcp_tools_allowed("gemini-3-8-flash") is False
    # Every other model takes the MCP tools, the Gemini 4 trio and MiniMax
    # included: both carry no mcp key.
    assert provider.mcp_tools_allowed("Gemini Neon") is True
    assert provider.mcp_tools_allowed("MiniMax") is True
    assert provider.mcp_tools_allowed("DeepSeek Lite") is True
    assert provider.mcp_tools_allowed("google-gemma-4-31b-it") is True
    assert provider.mcp_tools_allowed("no-such-model") is True
