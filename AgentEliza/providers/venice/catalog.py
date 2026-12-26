# The curated tables of the Venice provider:
#   - The model catalogs
#   - The endpoint constants
#   - The pricing dials.
# The file holds pure data and no imports.

# The limit types of the rate-limits endpoint, spelled out for the usage rows.
VENICE_LIMIT_NAMES = {"RPM": "requests/min", "RPD": "requests/day", "TPM": "tokens/min"}
# The bundled credit plan: the monthly allowance — Venice keeps at most three months of allowance banked (300%), the rest is lost.
# The rate-limits endpoint reports the live balance in data.balances.BUNDLED_CREDITS (USD, 100 credits a dollar).
# The cycle day — the day of the month the cycle restarts — paces the credit gate
# (the guild media tools and the chat model routing):
# it lives in Config (`eliza setcycleday`), never in this file.
VENICE_CREDIT_ALLOWANCE = 22500
# The augment endpoints are experimental and billed per request ($0.01 each).
VENICE_QUERY_MAX_CHARS = 400
VENICE_SEARCH_MAX_LIMIT = 20
# Image generation: the endpoint-wide prompt cap.
VENICE_PROMPT_MAX_CHARS = 7500
# The curated image models.
# Order: release date, the most recent first. The first entry is the default model, like the first entry of PROVIDERS is the default provider.
# Keys: the preset names, the only model handle the agent sees, like the chat presets.
# A raw model id is not a name and the tool refuses it.
# Cost: the price in USD of the request the tool sends — the 2K preset on the resolution-tier models (gpt-image-2-5-sunburst at 2K medium),
# the flat generation price on the rest, the default 1K tier when a model prices by tier and the tool sends no resolution.
# Source: the live model list (GET /models?type=image needs no key).
# Image models price per image, not per million tokens.
# The comment on each entry names the release date (the created field of the live list).
VENICE_IMAGE_MODELS = {
    "Muse": {"model": "muse-image-2", "traits": [], "cost": 0.02}  # released Dec 16, 2026
  , "Nano Banana": {"model": "nano-banana-3", "traits": [], "cost": 0.14}  # released Dec 7, 2026
  , "Flux": {"model": "flux-3-1-image", "traits": [], "cost": 0.07}  # released Dec 3, 2026
  , "Ideogram": {"model": "ideogram-v4-6", "traits": [], "cost": 0.08}  # released Nov 19, 2026
  , "Kling": {"model": "kling-v4-text-to-image", "traits": [], "cost": 0.08}  # released Nov 16, 2026
  , "MAI": {"model": "mai-image-2-7", "traits": [], "cost": 0.17}  # released Nov 16, 2026
  , "Seedream": {"model": "seedream-v5-5", "traits": ["uncensored", "copyrighted_material"], "cost": 0.06}  # released Nov 9, 2026
  , "MiniMax": {"model": "minimax-h3-image", "traits": [], "cost": 0.04}  # released Nov 9, 2026
  , "GPT Image": {"model": "gpt-image-2-6-sunburst", "traits": [], "cost": 0.13}  # released Nov 4, 2026
  , "Krea": {"model": "krea-3", "traits": [], "cost": 0.08}  # released Nov 1, 2026
  , "Grok": {"model": "grok-imagine-image-2-0", "traits": ["copyrighted_material"], "cost": 0.10}  # released Aug 10, 2026
  , "Qwen": {"model": "qwen-image-3-pro", "traits": ["uncensored"], "cost": 0.09}  # released Jul 15, 2026
  , "Luma": {"model": "luma-uni-1-max", "traits": [], "cost": 0.12}  # released Jun 16, 2026
  , "Wan": {"model": "wan-2-7-pro-text-to-image", "traits": [], "cost": 0.09375}  # released Mar 31, 2026
  , "Lustify": {"model": "lustify-v8", "traits": ["uncensored"], "cost": 0.01}  # released Mar 29, 2026
  , "Hunyuan": {"model": "hunyuan-image-v3", "traits": [], "cost": 0.09}  # released Feb 28, 2026
  , "Recraft": {"model": "recraft-v4", "traits": [], "cost": 0.05}  # released Feb 11, 2026
  , "Chroma": {"model": "chroma", "traits": ["uncensored"], "cost": 0.01}  # released Jan 29, 2026
  # Disabled: the id left the live image list (read 2026-11-09).
  # "ImagineArt": {"model": "imagineart-1.5-pro", "traits": [], "cost": 0.06},  # released Jan 26, 2026
  , "Z Turbo": {"model": "z-image-turbo", "traits": [], "cost": 0.01}  # released Dec 3, 2025
  , "Venice SD": {"model": "venice-sd35", "traits": [], "cost": 0.01}  # released Mar 27, 2025
  , "WAI Illustrious": {"model": "wai-Illustrious", "traits": ["uncensored"], "cost": 0.01}  # released Jan 11, 2025
}
# The promptCharacterLimit of each curated model (model_spec.constraints of the live list), the generate catalog first, the edit catalog after.
# An entry may sit above the endpoint-wide VENICE_PROMPT_MAX_CHARS: the model accepts the longer prompt, so its entry lifts the cap.
# An id missing here keeps the endpoint-wide fallback.
VENICE_IMAGE_PROMPT_LIMITS = {
    "muse-image-2": 10000
  , "nano-banana-3": 32768
  , "flux-3-1-image": 32000
  , "ideogram-v4-6": 10000
  , "kling-v4-text-to-image": 32768
  , "mai-image-2-7": 32000
  , "seedream-v5-5": 10000
  , "minimax-h3-image": 10000
  , "gpt-image-2-6-sunburst": 10000
  , "krea-3": 10000
  , "grok-imagine-image-2-0": 7500
  , "qwen-image-3-pro": 10000
  , "luma-uni-1-max": 6000
  , "wan-2-7-pro-text-to-image": 3000
  , "lustify-v8": 1500
  , "hunyuan-image-v3": 3000
  , "recraft-v4": 10000
  , "chroma": 7500
  , "z-image-turbo": 7500
  , "venice-sd35": 1500
  , "wai-Illustrious": 1500
  , "muse-image-2-edit": 10000
  , "nano-banana-3-edit": 32768
  , "flux-3-1-image-edit": 32000
  , "kling-v4-image-edit": 32768
  , "mai-image-2-7-edit": 32000
  , "seedream-v5-5-edit": 10000
  , "minimax-h3-image-edit": 10000
  , "gpt-image-2-6-sunburst-edit": 10000
  , "krea-3-edit": 10000
  , "grok-imagine-image-2-0-edit": 7500
  , "qwen-image-3-pro-edit": 10000
  , "luma-uni-1-edit": 6000
  , "wan-2-7-pro-edit": 5000
  , "firered-image-edit": 1500
}
# The sizing dialect of each curated model. An unknown id takes the ratio dialect.
# pixel models size through width and height (model_spec.constraints carries a widthHeightDivisor and no aspectRatios).
# resolution-tier models carry a fixed resolution preset (constraints carries a resolutions array).
# The quality set below names the resolution models that take the quality preset too.
# The rest take the aspect ratio as-is.
# The tool description reports the dialect beside the traits of each model, so the agent knows which parameters apply.
VENICE_IMAGE_DIALECTS = {
    "muse-image-2": "resolution"
  , "nano-banana-3": "resolution"
  , "flux-3-1-image": "resolution"
  , "ideogram-v4-6": "resolution"
  , "kling-v4-text-to-image": "resolution"
  , "mai-image-2-7": "resolution"
  , "seedream-v5-5": "resolution"
  , "minimax-h3-image": "resolution"
  , "gpt-image-2-6-sunburst": "resolution"
  , "krea-3": "resolution"
  , "grok-imagine-image-2-0": "resolution"
  , "qwen-image-3-pro": "resolution"
  , "luma-uni-1-max": "ratio"
  , "wan-2-7-pro-text-to-image": "ratio"
  , "lustify-v8": "pixel"
  , "hunyuan-image-v3": "ratio"
  , "recraft-v4": "ratio"
  , "chroma": "pixel"
  , "z-image-turbo": "pixel"
  , "venice-sd35": "pixel"
  , "wai-Illustrious": "pixel"
}
# The presets of the resolution-tier models. 2K and medium for now, adjust after some use.
VENICE_IMAGE_RESOLUTION = "2K"
VENICE_IMAGE_QUALITY = "medium"
# The generate models that take the quality preset: the tool sends them the medium constant.
# A model in the set skips its default high, so the catalog cost matches the bill.
# A model outside the set renders at its default quality.
VENICE_IMAGE_QUALITY_MODELS = {
    "gpt-image-2-6-sunburst"
  , "ideogram-v4-6"
  , "krea-3"
}
# The total timeout of one image render attempt: a 2K edit render runs past the 120 s augment default of provider_post.
# The value matches the inference cap of chat_request — a server-side render waits like a long generation.
VENICE_RENDER_TIMEOUT = 900
# aspect_ratio to pixels for the pixel-dialect models: sides at most 1280, multiples of 16 — every pixel model's widthHeightDivisor divides it
# (16 on venice-sd35 and wai-Illustrious, 8 on z-image-turbo, lustify-v8, chroma), so one table serves them all. About one megapixel.
VENICE_PIXEL_RATIOS = {
    "1:1": (1024, 1024)
  , "4:3": (1024, 768)
  , "3:4": (768, 1024)
  , "3:2": (1216, 832)
  , "2:3": (832, 1216)
  , "16:9": (1280, 720)
  , "9:16": (720, 1280)
  , "21:9": (1280, 544)
  , "4:5": (896, 1120)
}
# The seed range of the endpoint.
VENICE_SEED_MAX = 999_999_999
# The flat price of one background removal. The bria-bg-remover entry left
# the live image list (read 2026-10-19), so the flat $0.03 of its last
# published spec stays until a live quote names a new price.
VENICE_BACKGROUND_COST = 0.03
# The curated edit models of /image/edit.
# Order and keys mirror the generate catalog: release date, the most recent first, the first entry the default model, preset-name keys the agent sees.
# Source: the live list under the inpaint type (GET /models?type=inpaint, which needs no key). The edit models are inpaint models.
# Cost: the inpaint price at the 2K resolution tier, else the flat price.
# A quality table never sets an edit cost — the endpoint refuses the quality body field, so every model renders at its default quality.
# gpt-image-2-6-sunburst-edit defaults to high and bills 2K at $0.16.
# grok-imagine-image-2-0-edit defaults to medium, so its 2K price is $0.10 either way.
# Each entry holds the model id behind its name, its capability traits (plain names), and its real cost in USD per edit.
# The comment on each entry names the release date (the created field of the live list).
# The max_images key holds the input-image ceiling of the compositing models (constraints.maxInputImages of the live list, read 2026-09-19),
# and None marks a model the live list caps not (the grok, qwen, and firered families).
# A model with no max_images key composites no extra image (constraints.combineImages false, luma-uni-1-edit).
# The extra images ride the multi-edit endpoint, one request with the whole image array.
# An extra image can bill on its own (pricing.inputImages of the live list): every image past the included count pays the additional price.
VENICE_EDIT_MODELS = {
    "Muse": {"model": "muse-image-2-edit", "traits": [], "cost": 0.02, "max_images": 10}  # released Dec 16, 2026
  , "Nano Banana": {"model": "nano-banana-3-edit", "traits": [], "cost": 0.15, "max_images": 14}  # released Dec 7, 2026
  , "Flux": {"model": "flux-3-1-image-edit", "traits": [], "cost": 0.07, "max_images": 10}  # released Dec 3, 2026
  , "Kling": {"model": "kling-v4-image-edit", "traits": [], "cost": 0.08, "max_images": 10}  # released Nov 16, 2026
  , "MAI": {"model": "mai-image-2-7-edit", "traits": [], "cost": 0.18, "max_images": 5}  # released Nov 16, 2026
  , "Seedream": {"model": "seedream-v5-5-edit", "traits": ["uncensored"], "cost": 0.06, "max_images": 10}  # released Nov 9, 2026
  , "MiniMax": {"model": "minimax-h3-image-edit", "traits": [], "cost": 0.06, "max_images": 16}  # released Nov 9, 2026
  , "GPT Image": {"model": "gpt-image-2-6-sunburst-edit", "traits": [], "cost": 0.16, "max_images": 6}  # released Nov 4, 2026
  , "Krea": {"model": "krea-3-edit", "traits": [], "cost": 0.10, "max_images": 8}  # released Nov 1, 2026
  , "Grok": {"model": "grok-imagine-image-2-0-edit", "traits": [], "cost": 0.10, "max_images": None}  # released Aug 10, 2026
  , "Qwen": {"model": "qwen-image-3-pro-edit", "traits": [], "cost": 0.09, "max_images": None}  # released Jul 15, 2026
  , "Luma": {"model": "luma-uni-1-edit", "traits": [], "cost": 0.06}  # released Jun 16, 2026
  , "Wan": {"model": "wan-2-7-pro-edit", "traits": [], "cost": 0.094, "max_images": 6}  # released Apr 22, 2026
  , "FireRed": {"model": "firered-image-edit", "traits": [], "cost": 0.04, "max_images": None}  # released Mar 24, 2026
}
# The edit models that price and render by resolution tier: the edit tool sends the same 2K constant as generate, so the catalog cost matches the bill.
# A model outside the quality set renders at its default quality.
# The set holds model ids: the handler resolves a preset name to its entry before it reads the set.
VENICE_EDIT_TIER_MODELS = {
    "muse-image-2-edit"
  , "nano-banana-3-edit"
  , "flux-3-1-image-edit"
  , "kling-v4-image-edit"
  , "mai-image-2-7-edit"
  , "seedream-v5-5-edit"
  , "minimax-h3-image-edit"
  , "gpt-image-2-6-sunburst-edit"
  , "grok-imagine-image-2-0-edit"
  , "qwen-image-3-pro-edit"
  , "krea-3-edit"
}
# The edit models that render below the 2K preset: an id here renders at its mapped resolution instead.
# No model rides the map today. The quality routes stay closed on the edit endpoint: the body field is an unrecognized key, and a model feature suffix answers an invalid model id.
# An id missing here keeps VENICE_IMAGE_RESOLUTION.
VENICE_EDIT_MODEL_RESOLUTIONS = {}
# The edit models that take the quality preset: the tool sends them the medium constant of generate, so the model skips its high default and the catalog cost matches the bill.
# No model accepts the parameter today, so the set is empty.
# TODO: revalidate later — the docs and the live specs still carry the parameter and its quality tables (2K medium $0.14 on gpt-image-2-6-sunburst-edit).
VENICE_EDIT_QUALITY_MODELS: set[str] = set()
# The edit answer formats of the endpoint, mapped to file extensions.
VENICE_EDIT_FORMATS = {"image/png": "png", "image/jpeg": "jpg", "image/webp": "webp"}
# The agent-facing label of each trait flag. The flags ride the catalog entries (VENICE_IMAGE_MODELS, VENICE_EDIT_MODELS, VENICE_MUSIC_MODELS).
# copyrighted_material: the model refuses a prompt that names copyrighted material. The answer is a uniform blank image, no error.
# uncensored: the live model list reports the model as applying minimal content-based filtering (model_spec.uncensored true).
# The full trait table lives in the vault note Venice.AI/HTTP API.md.
VENICE_IMAGE_TRAIT_LABELS = {
    "copyrighted_material": "refuses copyrighted material"
  , "uncensored": "uncensored"
}
# A refused render is a uniform blank image, so the pixel check decides blankness — the compressed size spans too wide for a size ceiling.
# A refused render reads uniform black: this per-channel ceiling separates it from dark noise.
VENICE_IMAGE_DARK_MAX = 8
# The curated music models — the full-song models of the live music list.
# Order: release date, the most recent first. The first entry is the default model, like the image catalogs.
# Keys: the preset names, the only model handle the agent sees, like the chat presets. A raw model id is not a name.
# Cost: the price in USD of a bare generation at the model defaults, validated against the live quote endpoint
# (POST /audio/quote needs no key, its answers round to cents): the flat generation price on the flat models,
# the default-duration price on the duration-priced rest (60 s on ACE-Step and ElevenLabs, 90 s on Sonilo).
# Seed Audio takes no duration dial (the quote body refuses the field): it prices per second of output, the
# length rides the prompt, and its entry holds the bare-request quote.
# The generation flow is asynchronous — quote, queue (POST /audio/queue), poll (POST /audio/retrieve), then
# complete (POST /audio/complete) after the download. The `generate_song` tool rides the catalog.
# The lyrics trait: the model takes custom lyrics (lyrics_prompt of the queue body).
# The instrumental trait: the model generates no vocals.
# Source: the live music list (GET /models?type=music needs no key).
# The comment on each entry names the release date (the created field of the live list).
VENICE_MUSIC_MODELS = {
    "Sonilo": {"model": "sonilo-v1-1-music", "traits": ["instrumental"], "cost": 0.25875}  # released Jul 20, 2026
  , "Seed Audio": {"model": "seed-audio-1-0", "traits": [], "cost": 0.35}  # released Jun 28, 2026
  , "Lyria": {"model": "lyria-3-pro", "traits": [], "cost": 0.10}  # released May 21, 2026
  , "MiniMax": {"model": "minimax-music-v26", "traits": ["lyrics"], "cost": 0.18}  # released Apr 11, 2026
  , "ACE-Step": {"model": "ace-step-15", "traits": ["lyrics", "uncensored"], "cost": 0.03}  # released Feb 22, 2026
  , "ElevenLabs": {"model": "elevenlabs-music-v2-5", "traits": ["instrumental"], "cost": 0.69}  # released Sep 14, 2026
}
# The request dials and text limits of each curated music model (model_spec of the live list).
# Keys per model id:
#   - prompt: the promptCharacterLimit.
#   - min_prompt: the min_prompt_length, present only on a model with a floor above one character.
#   - lyrics: the lyricsCharacterLimit, present only on a model that takes lyrics_prompt.
#   - duration: the (minimum, maximum, default) of duration_seconds, present only on a model that takes the dial.
#   - instrumental: True on a model that takes force_instrumental.
#   - lyrics_or_instrumental: True on a model that needs lyrics or the instrumental dial in every request.
# A model with no entry for a dial refuses the body field (HTTP 400).
VENICE_MUSIC_CONSTRAINTS = {
    "sonilo-v1-1-music": {"prompt": 4096, "duration": (1, 600, 90)}
  , "seed-audio-1-0": {"prompt": 3000}
  , "lyria-3-pro": {"prompt": 5000}
  , "minimax-music-v26": {"prompt": 300, "min_prompt": 10, "lyrics": 1000, "instrumental": True, "lyrics_or_instrumental": True}
  , "ace-step-15": {"prompt": 512, "min_prompt": 10, "lyrics": 4096, "duration": (60, 210, 60)}
  , "elevenlabs-music-v2-5": {"prompt": 4096, "min_prompt": 10, "duration": (3, 600, 60), "instrumental": True}
}
# The price of a song by its length on the models that price by the second (the pricing of the live list, read 2026-11-27).
# buckets maps a length in seconds to the price of the bucket that ends there. per_second prices a length by the second.
# A model without an entry reads its catalog cost at every length.
# The tool prices a request through the live quote endpoint. These prices alone name the longest song a credit ceiling admits.
VENICE_MUSIC_LENGTH_PRICES = {
    "ace-step-15": {"buckets": {60: 0.03, 90: 0.04, 120: 0.05, 150: 0.06, 180: 0.07, 210: 0.08}}
  , "elevenlabs-music-v2-5": {"buckets": {
        60: 0.69, 120: 1.38, 180: 2.08, 240: 2.76, 300: 3.45
      , 360: 4.15, 420: 4.84, 480: 5.52, 540: 6.22, 600: 6.9
    }}
  , "sonilo-v1-1-music": {"per_second": 0.002875}
}
# The answer formats of the retrieve endpoint, mapped to file extensions.
VENICE_MUSIC_FORMATS = {"audio/mpeg": "mp3", "audio/mp3": "mp3", "audio/wav": "wav", "audio/flac": "flac", "audio/mp4": "m4a", "audio/x-m4a": "m4a"}
# The total budget of one song generation: the queue call plus every retrieve poll.
# The value matches the inference cap of chat_request — a server-side render waits like a long generation.
VENICE_MUSIC_TIMEOUT = 900
# The healthy-balance mark of the credit ratio: the cost pressure of the
# selection tiebreak reads its minimum at and above it, its maximum at the
# routing floor.
VENICE_CREDIT_GATE_BUFFER = 1.5
# The routing floor of the credit ratio: under it the chat routing stops and
# the configured model answers. The floor sits a little under the media floor
# band (0.9), so the chat routing outlives the single-generation media window.
VENICE_CREDIT_ROUTING_FLOOR = 0.89
# The cost ceiling of the lite tier of the chat routing. No caller rides it.
VENICE_ROUTING_LITE_COST = 0.10
# The strength a capability must read before the chat routing counts it as needed.
VENICE_ROUTING_TRAIT_AT = 0.5
# The routing pressure of the selection tiebreak: the pressure names the
# cost step, in operating USD per 1M-token workload, one extra preset
# trait must stay under. The credit ratio paces the step: the gate buffer
# reads the min, where one trait never outweighs a doubled cost anywhere
# in the enabled catalog, and the routing floor reads the max, where even
# a two-trait lead stays under a doubling. The ratio between them scales
# linearly.
VENICE_ROUTING_PRESSURE_MIN = 0.06
VENICE_ROUTING_PRESSURE_MAX = 0.13
# The scoring malus of a negative trait in the selection tiebreak: two
# quirks read like one missing positive trait.
VENICE_ROUTING_QUIRK_MALUS = 0.5
# The weight of the intelligence index in the selection tiebreak: the span
# between the highest and the lowest enabled score reads this many traits.
# An entry without an intelligence_index score reads the mean of the
# enabled scores.
VENICE_ROUTING_INTELLIGENCE_SPAN = 1.0
# The costly-preset bar of the chat routing: a preset priced over the bar
# stays out of the selection. The bar reads the cheapest enabled preset at
# the routing floor and pins there under it. It rises on one straight line
# to VENICE_ROUTING_COST_CEILING at VENICE_ROUTING_COST_BAR_AT, and reads
# the ceiling at and above that mark and on an unread ratio.
VENICE_ROUTING_COST_BAR_AT = 1.75
# The cost ceiling of the automatic selection. The cost bar reads it at and
# above VENICE_ROUTING_COST_BAR_AT and on an unread ratio. The straight line
# of the bar under that mark rises to it. The overload ladder and the
# default model skip a preset priced over it. Such a preset stays a manual
# choice. None lifts the ceiling.
VENICE_ROUTING_COST_CEILING = 50.0
# The decision model of the chat routing: a fresh session asks it which chat
# preset fits its opening message. Jev 1.16 (System One), released Dec 20, 2026.
# Source: the live decision list (GET /models?type=decision, read 2026-12-25),
# which publishes the id beside jev-latest and clef-api.
# The input price rides at $0.042 per 1M tokens, the answers stay free.
JEV_MODEL_ID = "jev-1-16-0"
# The capabilities the agent can ask of the environment tool. One settled vocabulary: the same words in the schema enum, the catalog traits, and the tool answers, in the language a user types — no spec terms.
# The coding trait mirrors the optimizedForCode flag of the live model list. The roleplay and storytelling traits ride the Aion pair.
# The concise answers and thorough answers traits mark the size pairs: the lite and mini presets answer concisely, the regular and pro presets thoroughly.
# The decision flow judges the pair as one score axis: a conversation cannot need both ends.
# The reasoning trait marks a model that solves hard problems far above its class. The writing trait marks a model whose prose stands close to the leaders.
# The imagination trait names a model that brings more original ideas than its class: the Google entries carry it on the benchmarks and the owner's word
# of 2026-09-21, distinct from the roleplay and storytelling of the Aion pair.
# The Qwen presets carry no such trait on the community word: the 3.8 answers read stiff and filtered for creative work.
VENICE_CHAT_CAPABILITIES = (
    "vision", "nsfw", "long context", "coding", "reasoning", "writing", "imagination"
  , "roleplay", "storytelling", "concise answers", "thorough answers"
)
# The fixed tool list of the preset whose model takes a barred tool
# surface (the disabled Gemma): Gemma stays under the model cap of 20 tool
# definitions. The list holds the question tool, the environment switch,
# and the media endpoints whose results stay small. The MCP servers of the
# Config and every other harness or provider tool stay off this preset.
VENICE_FIXED_TOOLS = (
    "ask_question", "set_activity"
  , "generate_image", "edit_image", "remove_background", "generate_song"
)
# Chat presets: a short display name for the agent and the user, the model id behind it, an optional NSFW variant id for conversations behind the 18+ gate, the capability names the preset provides, and the cost of the preset.
# The variant carries the same capabilities as the normal id: a model whose capabilities differ joins the catalog under its own preset.
# Cost: the operating price of the preset model in USD per 1M-token workload (the operating_usd_per_m column of scripts/list_models.py: 12x the input price, plus the output price and 66x the cache-read price, read 2026-12-20).
# The decision routing and the overload fallback rank the presets by this price.
# The catalog order is preference order: the first preset that satisfies a request wins. The short names are the only model handle the agent ever sees.
# An entry may carry disabled True: the environment tool and the overload fallback skip it, so the agent cannot reach it, while the user commands (setmodel, the providers menu) keep it.
# An entry may carry tool_filter, the names of the only tools its models may carry: the engine drops every other tool, the MCP set included.
# An entry may carry mcp False: the model takes no MCP server tools, the harness and provider tools stay (the Gemini backend rejects the schema keywords of the user servers).
# An entry may carry vision_images, the image ceiling of one request on the model: the engine drops the oldest image parts of a request over it.
# The key names a backend limit below the published spec, read from a live refusal, or the published rule of a model whose spec reads supportsMultipleImages false: one image a request.
# An entry may carry negative_traits, the quirks its models carry: a narrow tool surface, an eager reader, stiff prose. The names never join a request
# (the decision flow and the environment tool ask for capabilities alone). The selection scores them through VENICE_ROUTING_QUIRK_MALUS. They also exist
# for the agent-facing notes and for the prompt patches that may come to compensate the quirks we want to avoid.
# An entry may carry intelligence_index, the Artificial Analysis Intelligence Index score of its model (v5.1, read 2026-12-20, or v5.1.1, v5.0.1, and v5.0.2 where the comment of the entry names the scale). An entry without the key
# reads the mean of the enabled scores at selection: the relay products and the unlisted builds sit outside the index. The selection weighs the score
# through VENICE_ROUTING_INTELLIGENCE_SPAN.
# The comment on each entry names the release date of its model ids (the created field of the live list).
VENICE_CHAT_PRESETS = {
    "DeepSeek Lite": {
        # No coding trait (the operator's call): a coding request upgrades to Flash or Pro, the next presets that carry it.
        # Retiring Soon: Venice removes the model on Dec 23, 2026.
        # The live list reads autoRemap true and names deepseek-v4-1-flash-1214 as the replacement.
        # Disabled: Venice retires the model. The replacement carries its own traits, so the preset stops with the model.
        "normal": "deepseek-v4-flash-0731"  # released Jul 31, 2026
      , "traits": ["long context", "concise answers", "writing"]
      , "cost": 3.668
      , "disabled": True
    }
  , "DeepSeek Flash": {
        # The 1017 build retires on Dec 29, 2026. Venice names the 1214 build as its replacement.
        # The index score reads the v5.1.1 scale (read 2026-12-25).
        "normal": "deepseek-v4-1-flash-1214"  # released Dec 13, 2026, cheaper per workload than the 1017 build (3.926)
      , "traits": ["long context", "vision", "coding", "reasoning"]
      , "cost": 2.895
      , "intelligence_index": 40
      , "nsfw": "deepseek-v4-1-flash-1017-uncensored"  # released Oct 26, 2026, an abliterated variant of the 1017 build at 2.91225 operating
    }
  , "DeepSeek Pro": {
        # The index score reads the v5.0.2 scale (read 2026-12-18), the last published figure.
        # The v5.1 leaderboard reads no score for the model.
        "normal": "deepseek-v4-pro-0813"  # released Aug 13, 2026, cheaper per workload than the April build
      , "traits": ["long context", "coding", "thorough answers", "writing"]
      , "cost": 35.64
      , "intelligence_index": 23
    }

    # Google
  , "Gemma": {
        # The fixed tool list stays under the model cap of 20 tool definitions.
        # The index score reads the v5.0.2 scale (read 2026-12-18), the last published figure.
        # The v5.1 leaderboard reads no score for the model.
        "normal": "google-gemma-4-31b-it"  # released Apr 3, 2026
      , "traits": ["vision", "reasoning", "imagination"]
      , "cost": 5.1
      , "intelligence_index": 4
      , "negative_traits": ["narrow tools"]
      , "tool_filter": VENICE_FIXED_TOOLS
      # Disabled, Limited tools impact users.
      , "disabled": True
    }
    , "Gemini": {
        # The index score reads the v5.0.1 scale (read 2026-11-18), the last published figure.
        # The leaderboard holds no row for the model.
        "normal": "gemini-3-8-flash"  # released Sep 2, 2026
      , "traits": ["vision", "long context", "imagination", "concise answers"]
      , "cost": 22.125
      , "intelligence_index": 31
      , "mcp": False
      , "vision_images": 1  # the live spec reads supportsMultipleImages false (read 2026-12-06): one image rides a request
    }
    , "Gemini Hydrogen": {
        # 1M Ctx. The cheapest tier of the Gemini 4 line.
        # The index score reads the v5.1.1 scale (read 2026-12-25).
        "normal": "gemini-4-hydrogen"  # released Nov 13, 2026
      , "traits": ["long context", "vision", "reasoning"]
      , "cost": 38.0625
      , "intelligence_index": 51
      , "vision_images": 1  # the live spec reads supportsMultipleImages false (read 2026-12-06): one image rides a request
    }
    , "Gemini Helium": {
        # 1M Ctx. The entry reads the price and the flags of Hydrogen.
        # Untested on the harness.
        "normal": "gemini-helium"  # released Dec 17, 2026
      , "traits": ["long context", "vision", "reasoning"]
      , "cost": 38.0625
      , "intelligence_index": 55
      , "vision_images": 1  # the live spec reads supportsMultipleImages false (read 2026-12-20): one image rides a request
    }
    , "Gemini Carbon": {
        # 1M Ctx. The mid tier of the Gemini 4 line.
        "normal": "gemini-4-carbon"  # released Nov 9, 2026
      , "traits": ["long context", "vision", "reasoning"]
      , "cost": 101.5
      , "intelligence_index": 55
      , "vision_images": 1  # the live spec reads supportsMultipleImages false (read 2026-12-06): one image rides a request
    }
    , "Gemini Neon": {
        # 1M Ctx. The top tier of the Gemini 4 line.
        "normal": "gemini-4-neon"  # released Nov 18, 2026
      , "traits": ["long context", "vision", "reasoning"]
      , "cost": 76.125
      , "intelligence_index": 59
      , "vision_images": 1  # the live spec reads supportsMultipleImages false (read 2026-12-06): one image rides a request
    }

    # Meta
  , "Llama Lite": {
        # Disabled, untested - 128K Ctx.
        "normal": "llama-3.2-3b"  # released Oct 3, 2024
      , "traits": ["concise answers"]
      , "cost": 2.4
      , "disabled": True
    }
  , "Llama": {
        # Disabled, untested - 128K Ctx.
        "normal": "llama-3.3-70b"  # released Apr 6, 2025
      , "traits": ["thorough answers"]
      , "cost": 11.2
      , "disabled": True
    }
  , "Muse Spark": {
        # Disabled, untested - 1M Ctx. A sparse MoE of 816B total and 42B active parameters.
        # The index score reads the v5.0.2 scale (read 2026-12-18), the last published figure.
        # The v5.1 leaderboard reads no score for the model.
        "normal": "muse-spark-open"  # released Oct 14, 2026
      , "traits": ["long context", "vision", "coding", "reasoning"]
      , "cost": 36.4375
      , "intelligence_index": 25
      , "disabled": True
    }
  , "Muse Glimmer": {
        # Untested on the harness - 1M Ctx.
        "normal": "muse-glimmer-1-5"  # released Dec 19, 2026
      , "traits": ["long context", "vision", "coding", "reasoning"]
      , "cost": 7.44
      , "intelligence_index": 31
    }

    # Z.AI
  , "GLM Lite": {
        # Disabled for the agent: Low quality output.
        # The cheap preset stays a manual choice of the operator.
        "normal": "zai-org-glm-4.7-flash"  # released Jan 29, 2026
      , "traits": ["concise answers"]
      , "cost": 1.78
      , "nsfw": "olafangensan-glm-4.7-flash-heretic"  # released Feb 4, 2026
      , "disabled": True
    }
  , "GLM Vision": {
        "normal": "z-ai-glm-5-3-flash"  # released Aug 21, 2026
      , "traits": ["long context", "vision", "coding"]
      , "cost": 4.28
      , "intelligence_index": 26
      , "nsfw": "glm-5-3-flash-uncensored"  # released Nov 12, 2026, an uncensored variant at 2.354 operating
    }
  , "GLM 1M": {
        # The index score reads the v5.0.1 scale, the last published figure.
        # The leaderboard holds no row for the model.
        "normal": "z-ai-glm-5-3"  # released Aug 18, 2026
      , "traits": ["long context", "coding", "thorough answers"]
      , "cost": 47.95
      , "intelligence_index": 32
    }

    # Thinking Machines
  , "Inkling": {
        # The index score reads the v5.1 scale (read 2026-12-20).
        "normal": "inkling-2-mini"  # released Nov 23, 2026
      , "traits": ["vision", "concise answers"]
      , "cost": 3.524
      , "intelligence_index": 19
    }

    # MoonshotAI
  , "Kimi Flash": {
        # Untested on the harness - 1M Ctx. The live spec reads video input and the max default reasoning effort.
        # The index score reads the v5.1.1 scale (read 2026-12-25).
        "normal": "kimi-k3-2-flash"  # released Dec 24, 2026
      , "traits": ["long context", "vision", "coding", "reasoning"]
      , "cost": 5.196
      , "intelligence_index": 44
    }
  , "Kimi Pro": {
        # The index score reads the v5.1 scale (read 2026-12-20).
        "normal": "kimi-k3-1-pro"  # released Oct 22, 2026, cheaper per workload than the K3 (88.5)
      , "traits": ["long context", "vision", "coding", "thorough answers", "writing"]
      , "cost": 47.2
      , "intelligence_index": 43
      , "nsfw": "obliteratus-kimi-k3-1-pro"  # released Dec 8, 2026, an uncensored variant at 23.6 operating
    }

    # Alibaba
  , "Qwen 4 Lite": {
        # A sparse MoE of 35B total and 3B active parameters.
        # The index score reads the v5.1 scale (read 2026-12-20).
        "normal": "qwen-4-35b-a3b"  # 500K Ctx, released Dec 3, 2026
      , "traits": ["vision", "coding", "reasoning"]
      , "cost": 0.78
      , "intelligence_index": 24
    }
  , "Qwen Lite": {
        # No coding trait: a coding request upgrades to Qwen Max.
        "normal": "qwen-3-8-flash"  # 1M Ctx, released Sep 9, 2026
      , "traits": ["long context", "vision", "reasoning", "concise answers"]
      , "cost": 3.094
      , "negative_traits": ["stiff prose"]
    }
  , "Qwen": {
        # The sole enabled carrier of vision with nsfw behind the 18+ gate.
        # The index score reads the v5.0.1 scale, the last published figure.
        # The leaderboard holds no row for the model.
        "normal": "qwen-3-8-27b"  # 262K Ctx, released Aug 17, 2026
      , "traits": ["vision", "nsfw", "reasoning", "concise answers"]
      , "cost": 4.3
      , "intelligence_index": 20
      , "negative_traits": ["eager reader", "stiff prose"]
    }
  , "Qwen 4 Max": {
        # Disabled, untested - 262K Ctx. The 4 generation of the Max line, with vision this time.
        "normal": "qwen-4-max"  # released Nov 15, 2026
      , "traits": ["long context", "vision", "coding", "reasoning"]
      , "cost": 34.3125
      , "intelligence_index": 39
      , "disabled": True
    }
  , "Qwen Max": {
        # The index score reads the v5.0.1 scale, the last published figure.
        # The leaderboard holds no row for the model.
        "normal": "qwen-3-8-2-4t-a95b"  # 262K Ctx, released Aug 12, 2026
      , "traits": ["coding", "nsfw", "reasoning", "thorough answers"]
      , "cost": 46.5
      , "intelligence_index": 34
      , "negative_traits": ["eager reader", "stiff prose"]
    }

    # xAI
  , "Grok": {
        "normal": "grok-4-7"  # released Sep 15, 2026
      , "traits": ["vision", "coding", "reasoning"]
      , "cost": 71.66
      , "intelligence_index": 34
    }

    # MiniMaxAI
  , "MiniMax": {
        # 1M Ctx.
        # The index score reads the v5.1 scale (read 2026-12-20).
        "normal": "minimax-m4"  # released Dec 2, 2026
      , "traits": ["vision", "coding", "reasoning"]
      , "cost": 20.0
      , "intelligence_index": 43
    }

    # Xiaomi
  , "MiMo": {
        # The index score reads the v5.0.2 scale (read 2026-12-18), the last published figure.
        # The v5.1 leaderboard reads no score for the model.
        "normal": "xiaomi-mimo-v2-6-flash"  # released Sep 27, 2026
      , "traits": ["long context", "vision", "coding", "reasoning"]
      , "cost": 2.1448
      , "intelligence_index": 27
      , "vision_images": 4  # the Xiaomi backend refuses a fifth image in one request ("Too many images in request: 5 > 4", read 2026-09-30). The live spec's maxImages 10 reads wrong on both MiMo builds
    }

    # Inception
  , "Mercury": {
        # Disabled, untested - 1M Ctx. The 2-5 build answered HTTP 500 on the harness (2026-09-23).
        "normal": "mercury-3"  # released Oct 18, 2026
      , "traits": ["reasoning"]
      , "cost": 2.21
      , "disabled": True
    }

    # ByteDance/BytePlus
  , "Dola-Seed": {
        # Disabled, untested - 256K Ctx.
        "normal": "seed-2-1-turbo"  # released Jun 27, 2026
      , "traits": ["vision", "coding", "reasoning"]
      , "cost": 18.875
      , "disabled": True
    }

    # Mistral
  , "Mistral Nano": {
        # Untested on the harness - 1M Ctx. The live spec reads no code flag.
        # The score over the price reads the best value of the catalog, so the preset takes the seat of the default model.
        # The index score reads the v5.1.1 scale (read 2026-12-25).
        "normal": "mistral-5-nano"  # released Dec 19, 2026
      , "traits": ["long context", "vision", "reasoning"]
      , "cost": 0.954
      , "intelligence_index": 34
    }
  , "Mistral": {
        # Disabled, untested - 256K Ctx.
        "normal": "mistral-small-3-2-24b-instruct"  # released Jan 14, 2026
      , "traits": ["vision"]
      , "cost": 1.1
      , "disabled": True
    }
  , "Mistral Flash": {
        # Untested on the harness - 1M Ctx. The live spec reads no code flag.
        "normal": "mistral-5-flash"  # released Dec 19, 2026
      , "traits": ["long context", "vision", "reasoning"]
      , "cost": 1.908
      , "intelligence_index": 37
    }

    # NVIDIA
  , "Nemotron Lightning": {
        "normal": "nvidia-nemotron-3-5-lightning-30b-a3b"  # released Nov 27, 2026
      , "traits": ["reasoning"]
      , "cost": 1.2
    }
  , "Nemotron Super": {
        # Disabled, untested - 262K Ctx.
        "normal": "nvidia-nemotron-3-5-super-vl-120b-a12b"  # released Oct 15, 2026
      , "traits": ["vision", "coding", "reasoning"]
      , "cost": 5.54
      , "intelligence_index": 13
      , "disabled": True
    }
  , "Nemotron Ultra": {
        # Retiring Soon: Venice removes the model on Dec 23, 2026.
        # The live list reads autoRemap true and names nvidia-nemotron-3-5-super-vl-120b-a12b as the replacement.
        # The index score reads the v5.0.2 scale (read 2026-12-18), the last published figure.
        # The v5.1 leaderboard reads no score for the model.
        # Disabled: Venice retires the model. The replacement carries its own traits, so the preset stops with the model.
        "normal": "nvidia-nemotron-3-ultra-550b-a55b"  # released Jun 3, 2026
      , "traits": ["reasoning"]
      , "cost": 14.8
      , "intelligence_index": 12
      , "disabled": True
    }

    # Amazon
  , "Ergo": {
        # 1M Ctx.
        # The index score reads the v5.1 scale (read 2026-12-20).
        "normal": "amazon-ergo-1-0"  # released Dec 1, 2026
      , "traits": ["long context", "coding", "reasoning"]
      , "cost": 16.98
      , "intelligence_index": 35
    }

    # Tencent
  , "Hy4": {
        # 1M Ctx.
        # The index score reads the v5.1 scale (read 2026-12-20).
        "normal": "hy4"  # released Nov 24, 2026
      , "traits": ["long context", "vision", "coding", "reasoning"]
      , "cost": 19.10125
      , "intelligence_index": 32
    }

    # Anthropic
  , "Claude Haiku": {
        # Disabled, untested - 1M Ctx.
        "normal": "claude-haiku-5-5"  # released Oct 6, 2026
      , "traits": ["long context", "vision", "coding", "reasoning"]
      , "cost": 2.36
      , "intelligence_index": 34
      , "disabled": True
    }
  , "Claude Sonnet": {
        # Disabled, untested - 1M Ctx.
        # The index score reads the v5.1 scale (read 2026-12-20), the last published figure.
        # The v5.1.1 leaderboard holds no row for the model.
        "normal": "claude-sonnet-5-5"  # released Sep 25, 2026
      , "traits": ["long context", "vision", "coding", "reasoning"]
      , "cost": 40.6
      , "intelligence_index": 52
      , "disabled": True
    }

    # OpenAI
  , "GPT Terra": {
        # Disabled, untested - 1.05M Ctx. The live spec reads no code flag.
        "normal": "openai-gpt-61-terra"  # released Oct 25, 2026
      , "traits": ["long context", "vision", "reasoning"]
      , "cost": 20.3
      , "intelligence_index": 47
      , "disabled": True
    }
  , "GPT Sol": {
        # Disabled, untested - 1.05M Ctx. The live spec reads no code flag.
        "normal": "openai-gpt-62-sol"  # released Nov 16, 2026
      , "traits": ["long context", "vision", "reasoning"]
      , "cost": 40.6
      , "intelligence_index": 54
      , "disabled": True
    }

    # Abliteration
  , "Abliterated Flash": {
        # Disabled, untested - 1M Ctx. An abliterated DeepSeek V4.1 Flash base, the same backbone as the DeepSeek Flash preset.
        "normal": "abliteration-abliterated-model-large-flash-v2"  # released Dec 15, 2026
      , "traits": ["long context", "vision", "coding", "reasoning", "nsfw"]
      , "cost": 12.875
      , "disabled": True
    }
  , "Abliterated Large": {
        # Disabled, untested - 1M Ctx. A GLM-5.3 build with the alignment removed, an always-on reasoner.
        "normal": "abliteration-abliterated-model-large-v2"  # released Sep 30, 2026
      , "traits": ["long context", "reasoning", "nsfw"]
      , "cost": 30.4
      , "disabled": True
    }

  , "Aion Mini": {
        # Model based on the GLM family (the 3.0 mini rode DeepSeek)
        # Disabled: the backend ran buggy through the week (the operator's call, 2026-10-23). Returns when the backend stabilizes.
        "normal": "aion-labs-aion-3-5-mini"  # released Sep 22, 2026
      , "traits": ["nsfw", "roleplay", "storytelling", "concise answers"]
      , "cost": 13.55
      , "disabled": True
    }
  , "Aion": {
        # Model based on the GLM family
        "normal": "aion-labs-aion-3-5"  # released Sep 22, 2026
      , "traits": ["nsfw", "reasoning", "roleplay", "storytelling", "thorough answers"]
      , "cost": 57.1875
    }

  , "Venice Uncensored": {
        "normal": "venice-uncensored-1-2"  # released Apr 1, 2026
      , "traits": ["vision", "nsfw", "roleplay"]
      , "cost": 1.65
      , "negative_traits": ["loops"]
      , "disabled": True # Spaz outs and repeat in loops the same 3 words. Broken!
    }
}
# The one-line text of each chat trait, positive and negative, for the agent
# resource of the provider: the document teaches the vocabulary.
VENICE_CHAT_TRAIT_TEXT = {
    "vision": "The model reads images."
  , "nsfw": "The model answers adult content behind the 18+ gate."
  , "long context": "The model holds a context far over the base class."
  , "coding": "The model reads and writes code well."
  , "reasoning": "The model solves hard problems above its class."
  , "writing": "The model writes prose close to the leaders."
  , "imagination": "The model brings more original ideas than its class."
  , "roleplay": "The model stays in character through long scenes."
  , "storytelling": "The model builds narrative structure and tension."
  , "concise answers": "The model answers short."
  , "thorough answers": "The model answers in depth."
  , "narrow tools": "The model carries a fixed tool list only, the wider tool surface stays off its requests."
  , "eager reader": "The model reads more information than an answer needs."
  , "stiff prose": "The answers read stiff and filtered for creative work."
  , "loops": "The model repeats the same words in loops."
}
# The output token ceiling of each curated chat model (maxCompletionTokens of the live model list, read 2026-11-18).
# The request carries it as max_tokens: an absent cap lets the backend reserve an output default that can exceed
# the context of the model (minimax-m3-preview reserved 512000 of its 524288), so a small prompt already trips
# the context check. The cap equals the true ceiling of the model, so it cuts no generation short.
# An id missing here sends no cap and keeps the backend default.
# The live list publishes no constraints for the text models at the 2026-09-25
# read, so the Aion 3.5 entries carry the cap of the 3.0 pair they replace.
VENICE_CHAT_COMPLETION_TOKENS = {
    "deepseek-v4-flash-0731": 262144
  , "deepseek-v4-1-flash-1214": 262144
  , "deepseek-v4-1-flash-1017-uncensored": 131072
  , "deepseek-v4-pro-0813": 262144
  , "google-gemma-4-31b-it": 16384
  , "gemini-3-8-flash": 65536
  , "gemini-4-hydrogen": 65536
  , "gemini-4-carbon": 65536
  , "gemini-4-neon": 65536
  , "z-ai-glm-5-3-flash": 131072
  , "glm-5-3-flash-uncensored": 131072
  , "z-ai-glm-5-3": 131072
  , "inkling-2-mini": 131072
  , "kimi-k3-2-flash": 131072
  , "kimi-k3-1-pro": 131072
  , "obliteratus-kimi-k3-1-pro": 131072
  , "qwen-4-35b-a3b": 65536
  , "qwen-3-8-flash": 131072
  , "qwen-3-8-27b": 65536
  , "qwen-4-max": 65536
  , "qwen-3-8-2-4t-a95b": 65536
  , "aion-labs-aion-3-5-mini": 32768
  , "aion-labs-aion-3-5": 32768
  , "llama-3.2-3b": 4096
  , "llama-3.3-70b": 4096
  , "muse-spark-open": 131072
  , "zai-org-glm-4.7-flash": 16384
  , "olafangensan-glm-4.7-flash-heretic": 24000
  , "venice-uncensored-1-2": 8192
  , "grok-4-7": 200000
  , "minimax-m4": 131072
  , "mercury-3": 131072
  , "xiaomi-mimo-v2-6-flash": 131072
  , "seed-2-1-turbo": 65536
  , "mistral-small-3-2-24b-instruct": 16384
  , "nvidia-nemotron-3-5-lightning-30b-a3b": 32768
  , "nvidia-nemotron-3-5-super-vl-120b-a12b": 102400
  , "nvidia-nemotron-3-ultra-550b-a55b": 32768
  , "abliteration-abliterated-model-large-v2": 32768
  , "abliteration-abliterated-model-large-flash-v2": 131072
  , "amazon-ergo-1-0": 131072
  , "hy4": 64000
  , "gemini-helium": 65536
  , "mistral-5-flash": 256000
  , "mistral-5-nano": 256000
  , "muse-glimmer-1-5": 65536
  , "claude-haiku-5-5": 128000
  , "claude-sonnet-5-5": 128000
  , "openai-gpt-61-terra": 128000
  , "openai-gpt-62-sol": 128000
}
