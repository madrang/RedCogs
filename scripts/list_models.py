"""List the models of a provider: context, prices, capability flags.

The price summary follows the model type. A text model reports the
operating cost of a 1M-token workload: 12x the input price, plus 1x the
output price and 66x the cache-read price (each per 1M tokens). An image
model reports the per-image cost of the request the AgentEliza image tool
sends: the 2K preset on the resolution-tier models (the quality table at
2K medium on a model that carries one), the flat generation price elsewhere,
the default 1K tier when a model prices by tier and the tool sends no
resolution. An inpaint model (an image edit model) reports the per-edit
price at the 2K resolution tier, else the flat inpaint price. The endpoint
refuses the quality field, so every model renders at its default quality.
An inpaint row also flags
the compositing models: the multi-edit input-image ceiling and the
per-extra-image price. A music model reports the price of one standard song, 3 minutes
30 seconds (210 s): the duration bucket covering it, the per-second rate
scaled to it, or the flat generation price; a model pricing text (speech)
keeps its own unit.

The cost scale of the AgentEliza preset catalog reads these numbers.

Run it when new models land or prices change, to refresh the preset
catalog of AgentEliza:

    python scripts/list_models.py venice
    python scripts/list_models.py venice --type image
    python scripts/list_models.py venice --type inpaint
    python scripts/list_models.py venice --type music
    KIMI_API_KEY=... python scripts/list_models.py kimi-api
    ZAI_API_KEY=... python scripts/list_models.py zai-code

The check mode compares the Venice catalog of AgentEliza with the live
lists. It reads the cost of every catalog entry against the live price of
the request the tool sends. It reads the presence of every catalog id on
the live list. A chat preset reports its 18+ variant beside its normal id. A music
entry compares the price of a bare generation at the model defaults, the
cost rule of the music catalog. The print names the entries that drift
and the ids the live list no longer publishes. The exit status reads 1 on
either:

    python scripts/list_models.py venice --check
    python scripts/list_models.py venice --check --type text
    python scripts/list_models.py venice --check --json

Only the standard library. Venice needs no key for the models list.
The check mode reads the catalog file of the Venice provider by path.
"""

import argparse
import json
import math
import os
import runpy
import sys
import urllib.request
from datetime import datetime
from pathlib import Path

# The base URLs mirror AgentEliza/providers.
BASE_URLS = {
    "venice": "https://api.venice.ai/api/v1"
  , "kimi-code": "https://api.kimi.com/coding/v1"
  , "kimi-api": "https://api.moonshot.ai/v1"
  , "zai-code": "https://api.z.ai/api/coding/paas/v4"
  , "zai-api": "https://api.z.ai/api/paas/v4"
}
ENV_KEYS = {"kimi-code": "KIMI_API_KEY", "kimi-api": "KIMI_API_KEY", "zai-code": "ZAI_API_KEY", "zai-api": "ZAI_API_KEY"}
# The catalog of the Venice provider. The file holds pure data and no imports, so it loads by path without the package.
CATALOG_PATH = Path(__file__).resolve().parent.parent / "AgentEliza" / "providers" / "venice" / "catalog.py"
# The catalog tables of the check mode. Each entry names a model type, its table, the key of the model id in an entry, and the key of the live price in a row.
# A music entry reads no row price: its cost follows the bare generation at the model defaults, so its price key reads None.
CHECK_TABLES = {
    "text": ("VENICE_CHAT_PRESETS", "normal", "operating_usd_per_m")
  , "image": ("VENICE_IMAGE_MODELS", "model", "image_usd")
  , "inpaint": ("VENICE_EDIT_MODELS", "model", "edit_usd")
  , "music": ("VENICE_MUSIC_MODELS", "model", None)
}
# The verdicts the check prints: a moved price and an id the live list no longer publishes.
CHECK_ALERTS = ("drift", "missing")


def fetch(provider: str, key: str, model_type: str) -> list:
    url = BASE_URLS[provider] + "/models"
    if provider == "venice" and model_type:
        url += f"?type={model_type}"
    request = urllib.request.Request(url, headers={"Accept": "application/json"})
    if key:
        request.add_header("Authorization", f"Bearer {key}")
    with urllib.request.urlopen(request, timeout=30) as response:
        data = json.load(response)
    return data.get("data", [])


# A music "standard song" runs 3 minutes 30 seconds: the per-song price
# scales the duration and per-second rates to it.
MUSIC_SONG_SECONDS = 210


def text_prices(pricing: dict) -> dict:
    """The operating cost of a text model: 12x input + 1x output + 66x
    cache-read, each per 1M tokens. A model that reports no cache price
    does not bill cache reads: the term adds 0."""
    entry = {
        "input_usd_per_m": (pricing.get("input") or {}).get("usd")
      , "cache_input_usd_per_m": (pricing.get("cache_input") or {}).get("usd")
      , "output_usd_per_m": (pricing.get("output") or {}).get("usd")
    }
    prices = (entry["input_usd_per_m"], entry["output_usd_per_m"])
    if all(price is not None for price in prices):
        cache = entry["cache_input_usd_per_m"] or 0
        entry["operating_usd_per_m"] = round(12 * prices[0] + prices[1] + 66 * cache, 6)
    return entry


def image_prices(spec: dict) -> dict:
    """The per-image cost of an image model under the AgentEliza request
    preset: the constraints carry the sizing dialect — a resolutions array
    means the tool sends the 2K preset (the quality table at 2K medium on a
    model that carries one), the rest pay the flat generation price or the
    default 1K tier."""
    pricing = spec.get("pricing") or {}
    constraints = spec.get("constraints") or {}
    resolutions = pricing.get("resolutions") or {}
    if not constraints.get("resolutions"):
        default = resolutions.get("1K") or {}
        return {"image_usd": default.get("usd") if resolutions else (pricing.get("generation") or {}).get("usd")}
    quality = ((pricing.get("quality") or {}).get("2K") or {}).get("medium") or {}
    return {"image_usd": (quality or resolutions.get("2K") or {}).get("usd")}


def inpaint_prices(spec: dict) -> dict:
    """The per-edit cost of an inpaint (image edit) model at the 2K preset:
    the 2K resolution tier, else the flat inpaint price. The endpoint
    refuses the quality field, so a model renders at its default quality,
    and the tier price is the price of that quality."""
    pricing = spec.get("pricing") or {}
    tier = (pricing.get("resolutions") or {}).get("2K")
    if tier is not None:
        return {"edit_usd": tier.get("usd")}
    return {"edit_usd": (pricing.get("inpaint") or {}).get("usd")}


def inpaint_layers(spec: dict) -> list:
    """The compositing markers of an inpaint model: the input-image ceiling
    of the multi-edit flow (constraints.maxInputImages, uncapped when the
    live list names none) and the per-extra-image price."""
    constraints = spec.get("constraints") or {}
    notes = []
    if constraints.get("combineImages"):
        cap = constraints.get("maxInputImages")
        notes.append(f"combine<={cap}" if cap is not None else "combine")
    additional = ((spec.get("pricing") or {}).get("inputImages") or {}).get("additional") or {}
    if additional.get("usd") is not None:
        notes.append(f"+{additional['usd']} $/input image")
    return notes


def music_prices(pricing: dict) -> dict:
    """The price of one standard song (MUSIC_SONG_SECONDS). A model pricing
    text keeps its own unit."""
    if (pricing.get("generation") or {}).get("usd") is not None:
        return {"song_usd": pricing["generation"]["usd"], "unit": "per song"}
    per_second = (pricing.get("per_second") or {}).get("usd")
    if per_second is not None:
        return {"song_usd": round(per_second * MUSIC_SONG_SECONDS, 6), "unit": f"per {MUSIC_SONG_SECONDS}s song"}
    for entry in (pricing.get("durations") or {}).values():
        low = entry.get("min_seconds") or 0
        high = entry.get("max_seconds") or 10 ** 9
        if low <= MUSIC_SONG_SECONDS <= high:
            return {"song_usd": entry.get("usd"), "unit": f"per {MUSIC_SONG_SECONDS}s song"}
    chars = (pricing.get("per_thousand_characters") or {}).get("usd")
    if chars is not None:
        return {"unit_usd": chars, "unit": "per 1k chars"}
    return {}


def music_default_price(spec: dict, default_seconds) -> float | None:
    """The price of a bare generation at the model defaults, the cost of a
    music catalog entry. The price reads the flat generation price, else
    the duration price at the default length. A model that takes no
    duration dial prices through the quote endpoint, so the price reads
    None."""
    pricing = spec.get("pricing") or {}
    flat = (pricing.get("generation") or {}).get("usd")
    if flat is not None:
        return flat
    if default_seconds is None:
        return None
    per_second = (pricing.get("per_second") or {}).get("usd")
    if per_second is not None:
        return round(per_second * default_seconds, 8)
    for entry in (pricing.get("durations") or {}).values():
        low = entry.get("min_seconds") or 0
        high = entry.get("max_seconds") or 10 ** 9
        if low <= default_seconds <= high:
            return entry.get("usd")
    return None


def released_text(created) -> str:
    """The release date of one model (the created epoch), or '-' when the
    provider reports none. Rendered in the local timezone, so it matches
    what the operator sees on the site."""
    if not created:
        return "-"
    return datetime.fromtimestamp(created).strftime("%b %-d, %Y")


def parse_since(value: str) -> float:
    """The epoch of a YYYY-MM-DD date (start of day, local timezone), for
    the --since filter."""
    try:
        return datetime.strptime(value, "%Y-%m-%d").timestamp()
    except ValueError:
        raise argparse.ArgumentTypeError(f"{value!r} is not a YYYY-MM-DD date")


def rows(models: list) -> list:
    out = []
    for model in models:
        spec = model.get("model_spec", {}) or {}
        caps = spec.get("capabilities", {}) or {}
        mtype = model.get("type") or "text"
        entry = {"id": model.get("id", "?"), "context": model.get("context_length"), "type": mtype}
        created = model.get("created")
        if created:
            entry["created"] = created
            entry["released"] = released_text(created)
        pricing = spec.get("pricing", {}) or {}
        flags = provider_flags(caps)
        if mtype == "inpaint":
            entry.update(inpaint_prices(spec))
            flags += inpaint_layers(spec)
        elif mtype == "image":
            entry.update(image_prices(spec))
        elif mtype == "music":
            entry.update(music_prices(pricing))
        else:
            entry.update(text_prices(pricing))
        if flags:
            entry["flags"] = flags
        out.append(entry)
    return out


def provider_flags(caps: dict) -> list:
    return sorted(
        name for name in ("supportsVision", "optimizedForCode", "supportsFunctionCalling", "supportsReasoning")
        if caps.get(name)
    )


def price_text(entry: dict) -> str:
    """The price column of one row: the operating cost of a text model, the
    per-image cost of an image model, the per-song cost of a music model."""
    if "operating_usd_per_m" in entry:
        return f"{entry['operating_usd_per_m']} op/Mtok"
    if "image_usd" in entry:
        return f"{entry['image_usd']} $/image"
    if "edit_usd" in entry:
        return f"{entry['edit_usd']} $/edit"
    if "song_usd" in entry:
        return f"{entry['song_usd']} $/song"
    if "unit_usd" in entry:
        return f"{entry['unit_usd']} {entry['unit']}"
    return "-"


def load_catalog() -> dict:
    """The names of the Venice catalog, read by path."""
    return runpy.run_path(str(CATALOG_PATH))


def live_price(mtype: str, model: dict, catalog: dict):
    """The live price of the request the tool sends to a catalog model: the
    row price of its type. A music model reads its bare generation at the
    model defaults, where the default length rides the constraints table of
    the catalog."""
    if mtype == "music":
        dial = (catalog["VENICE_MUSIC_CONSTRAINTS"].get(model["id"]) or {}).get("duration")
        return music_default_price(model.get("model_spec") or {}, dial[2] if dial else None)
    return rows([model])[0].get(CHECK_TABLES[mtype][2])


def check_row(mtype: str, name: str, model_id: str, cost, live: dict, catalog: dict) -> dict:
    """One check row: a catalog model id with the catalog cost, the live
    price, and a verdict.
    - ok: the catalog cost equals the live price.
    - drift: the live price moved.
    - missing: the live list no longer publishes the id.
    - unchecked: an 18+ variant, which carries no catalog cost.
    - unpriced: the live list publishes no price for the request.
    """
    row = {"type": mtype, "preset": name, "id": model_id, "catalog_usd": cost}
    model = live.get(model_id)
    if model is None:
        row["verdict"] = "missing"
        return row
    price = live_price(mtype, model, catalog)
    row["live_usd"] = price
    if cost is None:
        row["verdict"] = "unchecked"
    elif price is None:
        row["verdict"] = "unpriced"
    elif math.isclose(cost, price, abs_tol=1e-6):
        row["verdict"] = "ok"
    else:
        row["verdict"] = "drift"
    return row


def check_rows(catalog: dict, lists: dict) -> list:
    """The check rows of every catalog table, in catalog order. A chat
    preset adds a row without a catalog cost for its 18+ variant."""
    out = []
    for mtype, (table, id_key, _) in CHECK_TABLES.items():
        if mtype not in lists:
            continue
        live = {model["id"]: model for model in lists[mtype]}
        for name, entry in catalog[table].items():
            out.append(check_row(mtype, name, entry[id_key], entry.get("cost"), live, catalog))
            if mtype == "text" and entry.get("nsfw"):
                out.append(check_row(mtype, name, entry["nsfw"], None, live, catalog))
    return out


def check(catalog: dict, lists: dict, as_json: bool) -> int:
    """The check mode: the catalog against the live lists. The exit status
    reads 1 when an entry drifts or an id left the live list."""
    table = check_rows(catalog, lists)
    drift = sum(row["verdict"] == "drift" for row in table)
    missing = sum(row["verdict"] == "missing" for row in table)
    if as_json:
        print(json.dumps(table, indent=2))
    else:
        for row in table:
            if row["verdict"] not in CHECK_ALERTS:
                continue
            head = f"{row['type']:7s} {row['preset']:18s} {row['id']:36s}"
            if row["verdict"] == "missing":
                print(f"{head} missing from the live list")
            else:
                print(f"{head} catalog {row['catalog_usd']:<10} live {row['live_usd']}")
        print(f"{len(table)} catalog ids: {drift} drift, {missing} missing")
    return 1 if drift or missing else 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("provider", choices=sorted(BASE_URLS))
    parser.add_argument("--type", default="", help="venice only: text, image, inpaint, or music")
    parser.add_argument("--key", default="", help="the API key (defaults to the provider env variable)")
    parser.add_argument("--json", action="store_true", help="print raw JSON rows")
    parser.add_argument(
        "--since", type=parse_since, default=None, metavar="YYYY-MM-DD"
      , help="keep the models released on or after this date (local timezone): the new releases since the last check"
    )
    parser.add_argument(
        "--check", action="store_true"
      , help="venice only: compare the catalog of AgentEliza with the live lists of every type, or of --type alone"
    )
    args = parser.parse_args()
    if args.check and args.provider != "venice":
        parser.error("--check reads the Venice catalog alone")
    if args.check and args.since is not None:
        parser.error("--check reads the full lists: --since does not apply")
    key = args.key or os.environ.get(ENV_KEYS.get(args.provider, ""), "")
    types = [args.type] if args.type or not args.check else list(CHECK_TABLES)
    catalog = None
    if args.check:
        try:
            catalog = load_catalog()
        except OSError as e:
            print(f"the catalog did not load: {e}", file=sys.stderr)
            return 1
    try:
        lists = {mtype: fetch(args.provider, key, mtype) for mtype in types}
    except OSError as e:
        print(f"the request failed: {e}", file=sys.stderr)
        return 1
    if args.check:
        return check(catalog, lists, args.json)
    models = lists[args.type]
    if args.since is not None:
        # The created epoch of the provider, the start of the given day local.
        models = [m for m in models if (m.get("created") or 0) >= args.since]
    table = rows(models)
    if args.json:
        print(json.dumps(table, indent=2))
        return 0
    print(f"{'id':36s} {'context':>9s} {'released':>13s} {'price':>16s}  flags")
    for entry in table:
        print(
            f"{entry['id']:36s} {str(entry['context']):>9s} "
            f"{entry.get('released', '-'):>13s} "
            f"{price_text(entry):>16s}  "
            f"{', '.join(entry.get('flags', []))}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
