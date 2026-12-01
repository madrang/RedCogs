# The agent resources of the Venice provider: the model documents served
# under the harness scheme, read through the resource tools of the harness.

from ...stats import cost_ceiling
from .catalog import (
  VENICE_CHAT_PRESETS
  , VENICE_CHAT_TRAIT_TEXT
  , VENICE_CREDIT_ROUTING_FLOOR
  , VENICE_IMAGE_DIALECTS
  , VENICE_IMAGE_MODELS
  , VENICE_IMAGE_PROMPT_LIMITS
  , VENICE_IMAGE_TRAIT_LABELS
  , VENICE_EDIT_MODELS
  , VENICE_MUSIC_CONSTRAINTS
  , VENICE_MUSIC_MODELS
  , VENICE_PROMPT_MAX_CHARS
)
from .decisions import longest_song, routing_cost_bar, selectable_presets

# The uris of the four documents. The tools name them in their refusal
# answers, so the registration and the pointers share one source.
MODELS_URI = "harness:///provider/models.md"
IMAGES_URI = "harness:///provider/images.md"
EDITS_URI = "harness:///provider/edits.md"
MUSIC_URI = "harness:///provider/music.md"


def _chat_text(ratio: float | None = None) -> str:
    """The chat presets: id, cost, traits, quirks, the routing reach at the
       credit ratio, and the trait glossary."""
    bar = routing_cost_bar(ratio)
    if ratio is None:
        state = "The credit ratio reads unknown, so the chat routing runs."
    elif ratio < VENICE_CREDIT_ROUTING_FLOOR:
        state = (
            f"The credit ratio sits at {ratio:.2f}, under the routing floor: "
            "the chat routing stays closed and the configured model answers every conversation."
        )
    elif bar is not None:
        state = (
            f"The credit ratio sits at {ratio:.2f}: the chat routing runs under a "
            f"${bar:.2f} cost bar and the markers name the presets it can land on."
        )
    else:
        state = (
            f"The credit ratio sits at {ratio:.2f}: "
            "the chat routing runs and the markers name the presets it can land on."
        )
    lines = [
        "# The chat presets of Venice"
      , ""
      , "The cost is the operating price in USD per 1M-token workload: 12x the input price, plus the output price and 66x the cache-read price. "
        "A disabled preset stays a manual choice: the routing never lands on it. "
        "A preset marked reachable is one the decision routing or the activity report can land on. "
        "An nsfw path needs a conversation behind the 18+ gate."
      , ""
      , state
      , ""
    ]
    reachable = selectable_presets(ratio)
    for name, preset in VENICE_CHAT_PRESETS.items():
        traits = ", ".join(preset.get("traits", ())) or "plain"
        line = f"- {name} ({preset['normal']}) — ${preset.get('cost', 0):g} — {traits}"
        quirks = preset.get("negative_traits")
        if quirks:
            line += f" — quirks: {', '.join(quirks)}"
        if preset.get("disabled"):
            line += " — disabled"
        elif name in reachable:
            line += " — reachable"
        else:
            line += " — unreachable"
        lines.append(line)
    lines += ["", "## The traits", ""]
    for trait, text in VENICE_CHAT_TRAIT_TEXT.items():
        lines.append(f"- {trait} — {text}")
    return "\n".join(lines)


def _render_text(ratio, catalog: dict, what: str, unit: str) -> str:
    """One render catalog: price, dialect, traits, and the live enable
    state of every model at the credit ratio of the context."""
    costs = [entry["cost"] for entry in catalog.values()]
    ceiling = cost_ceiling(ratio, min(costs), max(costs))
    lines = [f"# The {what} models of Venice", ""]
    if ratio is None:
        lines.append("The credit ratio reads unknown, so every model stays enabled.")
    elif ceiling is None:
        lines.append(f"The credit ratio sits at {ratio:.2f}, the healthy band: every model stays enabled.")
    else:
        lines.append(
            f"The credit ratio sits at {ratio:.2f}: a model stays enabled at or under ${ceiling:.4g} {unit}."
        )
    lines.append("")
    for name, entry in catalog.items():
        model = entry["model"]
        enabled = "enabled" if ceiling is None or entry["cost"] <= ceiling else "disabled"
        line = f"- {name} ({model}) — ${entry['cost']:g} {unit} — {enabled}"
        extras = entry.get("max_images")
        if extras is not None:
            line += f" — composites up to {extras} images"
        traits = ", ".join(
            VENICE_IMAGE_TRAIT_LABELS[trait] for trait in entry.get("traits", ()) if trait in VENICE_IMAGE_TRAIT_LABELS
        )
        if traits:
            line += f" — {traits}"
        prompt_limit = VENICE_IMAGE_PROMPT_LIMITS.get(model, VENICE_PROMPT_MAX_CHARS)
        line += f" — prompt limit {prompt_limit} characters — {VENICE_IMAGE_DIALECTS.get(model, 'ratio')} sizing"
        lines.append(line)
    return "\n".join(lines)


def _music_text(ratio: float | None = None) -> str:
    """The song models: price, the dials each model takes, the prompt limits,
       the live enable state at the credit ratio of the context, and the
       longest song the ceiling admits."""
    costs = [entry["cost"] for entry in VENICE_MUSIC_MODELS.values()]
    ceiling = cost_ceiling(ratio, min(costs), max(costs))
    lines = [
        "# The song models of Venice"
      , ""
      , "The cost is the price of the default request of the model. A request posts for approval first, the price rides the approval embed."
      , ""
    ]
    if ratio is None:
        lines.append("The credit ratio reads unknown, so every model stays enabled.")
    elif ceiling is None:
        lines.append(f"The credit ratio sits at {ratio:.2f}, the healthy band: every model stays enabled.")
    else:
        lines.append(
            f"The credit ratio sits at {ratio:.2f}: a song request stays enabled at or under ${ceiling:.4g}, and a longer song costs more."
        )
    lines.append("")
    for name, entry in VENICE_MUSIC_MODELS.items():
        model = entry["model"]
        constraint = VENICE_MUSIC_CONSTRAINTS.get(model, {})
        line = f"- {name} ({model}) — ${entry['cost']:g} a song"
        dials = []
        # A model that needs one of the two dials reads them as one choice.
        either = " or force instrumental" if constraint.get("lyrics_or_instrumental") else ""
        if "lyrics" in constraint:
            dials.append(f"lyrics to {constraint['lyrics']} characters{either}")
        if "duration" in constraint:
            low, high, default = constraint["duration"]
            dials.append(f"duration {low}-{high} s, default {default} s")
        if constraint.get("instrumental") and not either:
            dials.append("force instrumental")
        if dials:
            line += f" — {', '.join(dials)}"
        limit = constraint.get("prompt", VENICE_PROMPT_MAX_CHARS)
        floor = constraint.get("min_prompt")
        line += f" — prompt {floor} to {limit} characters" if floor is not None else f" — prompt limit {limit} characters"
        enabled = ceiling is None or entry["cost"] <= ceiling
        line += " — enabled" if enabled else " — disabled"
        longest = longest_song(model, ceiling) if enabled else None
        if longest is not None and longest != longest_song(model, None):
            line += f" — reachable up to {longest} s at the credit ratio"
        lines.append(line)
    return "\n".join(lines)


def venice_agent_resources(context: dict | None = None) -> list:
    """The live model documents of the provider: the chat presets with the
    live routing reach, the image and edit catalogs with their enable state,
    both at the credit ratio of the context, and the song models with their
    enable state and their longest song at the same ratio. The builders
    render at read time."""
    ratio = (context or {}).get("ratio")
    return [
        {
            "uri": "provider/models.md"
          , "name": "models.md"
          , "description": "The chat presets of the active provider: ids, costs, traits, quirks, and the live routing reach."
          , "build": lambda: _chat_text(ratio)
        }
      , {
            "uri": "provider/images.md"
          , "name": "images.md"
          , "description": "The image models: price, traits, and the live enable state at the current credit ratio."
          , "build": lambda: _render_text(ratio, VENICE_IMAGE_MODELS, "image", "an image")
        }
      , {
            "uri": "provider/edits.md"
          , "name": "edits.md"
          , "description": "The image edit models: price, compositing, and the live enable state at the current credit ratio."
          , "build": lambda: _render_text(ratio, VENICE_EDIT_MODELS, "image edit", "an edit")
        }
      , {
            "uri": "provider/music.md"
          , "name": "music.md"
          , "description": "The song models: price, the dials each model takes, the prompt limits, and the live enable state and longest song at the current credit ratio."
          , "build": lambda: _music_text(ratio)
        }
    ]
