# The decision flow of the Venice API: the chat model routing of a new conversation.
# The endpoint reads a state and typed questions, and answers structured
# judgments, not generated text.

import math

from .catalog import (
  JEV_MODEL_ID, VENICE_CHAT_CAPABILITIES, VENICE_CHAT_PRESETS
  , VENICE_CREDIT_GATE_BUFFER, VENICE_CREDIT_ROUTING_FLOOR
  , VENICE_MUSIC_CONSTRAINTS, VENICE_MUSIC_LENGTH_PRICES, VENICE_MUSIC_MODELS
  , VENICE_ROUTING_COST_BAR_AT, VENICE_ROUTING_COST_CEILING
  , VENICE_ROUTING_INTELLIGENCE_SPAN
  , VENICE_ROUTING_PRESSURE_MAX, VENICE_ROUTING_PRESSURE_MIN, VENICE_ROUTING_QUIRK_MALUS, VENICE_ROUTING_TRAIT_AT,
)

# A price compares against a ceiling with this tolerance: a per-second price and a live quote carry float error.
PRICE_EPSILON = 1e-9

# The answer fields a noul judgment may carry its probability under: the live
# endpoint names probability, the rest guard a drift of the field name.
_PROBABILITY_KEYS = ("probability", "noul", "value")
# The answer fields a score judgment may carry its weighted position under.
_SCORE_KEYS = ("score", "value")
# The answer fields a choice judgment may carry its picked option under.
_CHOICE_KEYS = ("choice", "pick")
# The answer fields a choice judgment may carry the option probabilities
# under: a map of option name to probability.
_PROBABILITY_MAP_KEYS = ("probability", "probabilities", "options")
# The binary capabilities the router judges as noul questions. The long
# context trait never becomes a question: the opening message cannot show
# the conversation length, the selection scores the trait instead.
_NOUL_TRAITS = ("vision", "nsfw")
# The ends of the answer detail axis: the score question judges them as one
# axis, the catalog traits and the tool vocabulary keep both words.
_CONCISE_SIDE, _THOROUGH_SIDE = "concise answers", "thorough answers"
# The activities the choice question offers: the catalog traits and the tool
# vocabulary keep the same words.
_ACTIVITY_TRAITS = ("coding", "reasoning", "writing", "roleplay", "storytelling", "imagination")
# The rubric of each activity: one fragment that names the work, the question
# instructions already name the conversation.
_ACTIVITY_RUBRICS = {
    "coding": "Writing, fixing, or reviewing code"
  , "reasoning": "Analyzing or solving a hard problem"
  , "writing": "Polished prose or text work"
  , "roleplay": "Playing characters or personas"
  , "storytelling": "Stories or narrative"
  , "imagination": "Original ideas beyond the routine"
}
# The question ids.
_DETAIL_QUESTION = "detail"
_ACTIVITY_QUESTION = "activity"
# The rubric of the detail axis: ordered from the concise end to the thorough
# end, indexed from 0. The weighted answer lands between levels. The levels
# name the detail a task needs, never the length of the text: a thorough
# answer carries more specific detail, not more words.
_DETAIL_RUBRIC = (
    "The facts alone, no depth"
  , "Ordinary conversational depth"
  , "Every specific detail the task needs"
)


def model_decision_request(state_text: str) -> dict:
    """
       The decision body of a new conversation: a noul question per binary
       capability, one score question on the answer detail axis, and one choice
       question on the activity of the conversation.
    """
    questions = {}
    for trait in _NOUL_TRAITS:
        questions[trait] = {
            "type": "noul"
            , "instructions": f"Does this conversation need {trait}? The probability: 0 reads no, 1 reads yes."
        }
    questions[_DETAIL_QUESTION] = {
        "type": "score"
        , "instructions": "How thorough should the answers of this conversation be?"
        , "criteria": list(_DETAIL_RUBRIC)
    }
    questions[_ACTIVITY_QUESTION] = {
        "type": "choice"
        , "instructions": "Which activity fits this conversation best?"
        , "criteria": {**_ACTIVITY_RUBRICS, "other": None}
    }
    return {
        "model": JEV_MODEL_ID
        , "state": state_text
        , "questions": questions
    }


def trait_strengths(data: dict) -> dict:
    """
       The capability strengths of a decision answer: the noul probabilities,
       the detail side at its distance from the rubric middle, and the picked
       activity at its option probability. A missing judgment or an
       unreadable value stays out.
    """
    answers = data.get("answers") if isinstance(data, dict) else None
    if not isinstance(answers, dict):
        return {}
    strengths = {}
    for trait in _NOUL_TRAITS:
        judgment = answers.get(trait)
        if not isinstance(judgment, dict):
            continue
        for key in _PROBABILITY_KEYS:
            value = judgment.get(key)
            if isinstance(value, (int, float)) and not isinstance(value, bool):
                strengths[trait] = min(max(float(value), 0.0), 1.0)
                break
    judgment = answers.get(_DETAIL_QUESTION)
    if isinstance(judgment, dict):
        for key in _SCORE_KEYS:
            value = judgment.get(key)
            if isinstance(value, (int, float)) and not isinstance(value, bool):
                position = min(max(float(value), 0.0), 2.0)
                side = _CONCISE_SIDE if position < 1.0 else _THOROUGH_SIDE
                strengths[side] = abs(position - 1.0)
                break
    activity = activity_pick(data)
    if activity is not None:
        judgment = answers.get(_ACTIVITY_QUESTION)
        for key in _PROBABILITY_MAP_KEYS:
            probabilities = judgment.get(key)
            if isinstance(probabilities, dict):
                value = probabilities.get(activity)
                if isinstance(value, (int, float)) and not isinstance(value, bool):
                    strengths[activity] = min(max(float(value), 0.0), 1.0)
                    break
    return strengths


def activity_pick(data: dict) -> str | None:
    """
       The activity trait the choice judgment picks: the most representative
       activity of the conversation. None when the pick names other, nothing,
       or a word outside the activity list.
    """
    answers = data.get("answers") if isinstance(data, dict) else None
    judgment = answers.get(_ACTIVITY_QUESTION) if isinstance(answers, dict) else None
    if not isinstance(judgment, dict):
        return None
    for key in _CHOICE_KEYS:
        pick = judgment.get(key)
        if pick in _ACTIVITY_TRAITS:
            return pick
    return None


def _cost_pressure(ratio: float | None) -> float:
    """
       The weight of the preset cost in the selection tiebreak: the pressure
       names the cost step one extra trait must stay under. The ratio of a
       healthy balance reads the min, the routing floor reads the max, and
       None (no cycle read) reads the min.
    """
    if ratio is None:
        return VENICE_ROUTING_PRESSURE_MIN
    span = VENICE_CREDIT_GATE_BUFFER - VENICE_CREDIT_ROUTING_FLOOR
    part = (VENICE_CREDIT_GATE_BUFFER - ratio) / span
    part = min(max(part, 0.0), 1.0)
    return VENICE_ROUTING_PRESSURE_MIN + (VENICE_ROUTING_PRESSURE_MAX - VENICE_ROUTING_PRESSURE_MIN) * part


def routing_cost_bar(ratio: float | None) -> float | None:
    """
       The cost bar the chat selection carries at a credit ratio.
       The bar reads VENICE_ROUTING_COST_CEILING at or above VENICE_ROUTING_COST_BAR_AT and on an unread ratio.
       Between the routing floor and that mark, the bar rises on one straight line from the cheapest enabled preset to VENICE_ROUTING_COST_CEILING.
       Under the floor, the bar pins at the cheapest enabled preset.
       A ceiling of None leaves the selection unbarred at and above the routing floor, on an unread ratio included.
    """
    if ratio is None or ratio >= VENICE_ROUTING_COST_BAR_AT:
        return VENICE_ROUTING_COST_CEILING
    cheapest = min(
        preset.get("cost", 0.0)
        for preset in VENICE_CHAT_PRESETS.values()
        if not preset.get("disabled")
    )
    if ratio < VENICE_CREDIT_ROUTING_FLOOR:
        return cheapest
    if VENICE_ROUTING_COST_CEILING is None:
        return None
    span = VENICE_ROUTING_COST_BAR_AT - VENICE_CREDIT_ROUTING_FLOOR
    part = (ratio - VENICE_CREDIT_ROUTING_FLOOR) / span
    return cheapest + (VENICE_ROUTING_COST_CEILING - cheapest) * part


def longest_song(model: str, ceiling: float | None) -> int | None:
    """The longest song a model admits under a price ceiling, in seconds.
       None answers a model without a duration dial, or a ceiling that admits no length of the model.
       A ceiling of None, or a model without length prices, admits the longest dial value.
    """
    dial = VENICE_MUSIC_CONSTRAINTS.get(model, {}).get("duration")
    if dial is None:
        return None
    low, high, _default = dial
    prices = VENICE_MUSIC_LENGTH_PRICES.get(model)
    if ceiling is None or prices is None:
        return high
    buckets = prices.get("buckets")
    if buckets:
        admitted = [length for length, price in buckets.items() if price <= ceiling + PRICE_EPSILON]
        return max(admitted) if admitted else None
    length = math.floor((ceiling + PRICE_EPSILON) / prices["per_second"])
    return min(high, length) if length >= low else None


def song_menu(ceiling: float) -> str:
    """The presets a music ceiling admits, in catalog order.
       A preset whose dial the ceiling shortens carries its longest song.
    """
    items = []
    for name, entry in VENICE_MUSIC_MODELS.items():
        if entry["cost"] > ceiling + PRICE_EPSILON:
            continue
        model = entry["model"]
        longest = longest_song(model, ceiling)
        shortened = longest is not None and longest != longest_song(model, None)
        items.append(f"{name} up to {longest} s" if shortened else name)
    return ", ".join(items)


def _intelligence_scores() -> tuple[float, dict]:
    """
       The intelligence weight of the tiebreak and the score of every
       enabled preset: the span between the highest and the lowest enabled
       score reads VENICE_ROUTING_INTELLIGENCE_SPAN traits, and an entry
       without a score reads the mean of the enabled scores.
    """
    scores = {
        name: preset.get("intelligence_index")
        for name, preset in VENICE_CHAT_PRESETS.items()
        if not preset.get("disabled")
    }
    listed = [value for value in scores.values() if value is not None]
    fill = sum(listed) / len(listed) if listed else 0.0
    span = max(listed) - min(listed) if len(listed) > 1 else 0.0
    weight = VENICE_ROUTING_INTELLIGENCE_SPAN / span if span > 0 else 0.0
    return weight, {name: (value if value is not None else fill) for name, value in scores.items()}


def select_preset(strengths: dict, activity: str | None = None, nsfw_allowed: bool = False, ratio: float | None = None) -> str | None:
    """
       The preset the decision answer routes to: the traits at or above
       VENICE_ROUTING_TRAIT_AT count as needed, the picked activity joins
       them, and an nsfw need dies unless the session allows it. The stages
       remove the presets that miss a needed trait: nsfw first, the activity,
       the detail side, then vision. The cost bar removes a preset priced
       over it: the bar reads VENICE_ROUTING_COST_CEILING at and above
       VENICE_ROUTING_COST_BAR_AT and on an unread ratio, and falls on one
       straight line to the cheapest enabled preset at the routing floor.
       The survivors score
       by extra traits minus the cost pressure and the quirk malus, plus the
       intelligence index weighed so its enabled span reads one trait (two
       quirks read like one missing trait, and an unlisted preset reads the
       mean of the enabled scores): the traits lead, and the index with the
       price tip the contests the traits leave open. Equal scores keep the
       catalog order. None when no enabled preset carries every needed
       trait: the caller keeps the configured model.
    """
    needed = {trait for trait, strength in strengths.items() if strength >= VENICE_ROUTING_TRAIT_AT}
    if activity is not None:
        needed.add(activity)
    if not nsfw_allowed:
        needed.discard("nsfw")
    pressure = _cost_pressure(ratio)
    bar = routing_cost_bar(ratio)
    weight, intelligence = _intelligence_scores()
    best_name = None
    best_score = None
    for name, preset in VENICE_CHAT_PRESETS.items():
        if preset.get("disabled"):
            continue
        if bar is not None and preset.get("cost", 0.0) > bar:
            continue
        traits = set(preset.get("traits", ()))
        if not needed <= traits:
            continue
        score = (
            len(traits - needed)
            - pressure * preset.get("cost", 0.0)
            - VENICE_ROUTING_QUIRK_MALUS * len(preset.get("negative_traits", ()))
            + weight * intelligence[name]
        )
        if best_score is None or score > best_score:
            best_name = name
            best_score = score
    return best_name


def selectable_presets(ratio: float | None = None, nsfw_allowed: bool = True) -> set[str]:
    """
       The enabled presets the chat routing can land on at a credit ratio:
       the winners of the selection over every capability request the agent
       can make, the union of the decision routing and the activity report.
       The requests draw from VENICE_CHAT_CAPABILITIES, and an nsfw need
       rides a session behind the 18+ gate. The ratio rides the tiebreak
       pressure and the cost bar, and the intelligence index rides the
       tiebreak, so the reach tightens as the balance runs down. A ratio
       under the routing floor closes the routing: no preset stays
       reachable.
    """
    if ratio is not None and ratio < VENICE_CREDIT_ROUTING_FLOOR:
        return set()
    vocabulary = set(VENICE_CHAT_CAPABILITIES)
    winners = set()
    for name, preset in VENICE_CHAT_PRESETS.items():
        if preset.get("disabled"):
            continue
        # A winner always carries every needed trait, so the requests worth
        # testing are the subsets of the traits of the preset.
        traits = [trait for trait in preset.get("traits", ()) if trait in vocabulary]
        for mask in range(1 << len(traits)):
            strengths = {
                trait: VENICE_ROUTING_TRAIT_AT
                for index, trait in enumerate(traits)
                if mask >> index & 1
            }
            if select_preset(strengths, None, nsfw_allowed, ratio) == name:
                winners.add(name)
                break
    return winners


def best_value_preset() -> str | None:
    """
       The enabled preset with the best intelligence-to-price ratio: the
       intelligence index a dollar of workload cost buys, the score over
       the operating price. A preset without a score stays out of the
       contest, and a preset priced over VENICE_ROUTING_COST_CEILING stays
       out with it. Ties keep the catalog order, and None names a catalog
       where no enabled preset carries a score under the ceiling.
    """
    best_name = None
    best_ratio = None
    ceiling = VENICE_ROUTING_COST_CEILING
    for name, preset in VENICE_CHAT_PRESETS.items():
        if preset.get("disabled"):
            continue
        score = preset.get("intelligence_index")
        cost = preset.get("cost", 0.0)
        if score is None or cost <= 0:
            continue
        # The default model never reads over the cost ceiling.
        if ceiling is not None and cost > ceiling:
            continue
        ratio = score / cost
        if best_ratio is None or ratio > best_ratio:
            best_name = name
            best_ratio = ratio
    return best_name
