"""
context_pack.py  --  the agents' ONLY facts about the topic (version 3 "sandbox").

Reads the context pack (config.CONTEXT_PACK_PATH, a Markdown file you can edit):
    ## Background (shown to every agent)      <- section with the shared background
    ## CARD <id> | <side> | <title>           <- one evidence card; side is
                                                 keep_ban, apps_back or neutral
Only the background and the card TEXT reach agents; ids, sides and titles are
for the researchers.

assign_models_and_diets() spreads models and information diets so that every
2x2 cell gets the same mix, and every model writes for every diet.
pick_cards() draws an agent's cards for its diet (seeded: reproducible).

Run on its own to preview:  python context_pack.py
"""

import os
import random
import re
from collections import Counter

from config import CONTEXT_PACK_PATH, INFO_DIETS, MODEL_POOL, PERSONA_SEED, CONTEXT_ENABLED

SIDES = ("keep_ban", "apps_back", "neutral")
_CARD_RE = re.compile(r"^## CARD (\w+) \| (\w+) \| ([^\n]+)\n\n(.+?)(?=\n\n## |\n\n---|\Z)", re.M | re.S)
_BG_RE = re.compile(r"^## Background[^\n]*\n\n(.+?)(?=\n\n---|\n\n## |\Z)", re.M | re.S)


def load_pack(path: str = CONTEXT_PACK_PATH) -> dict:
    """Returns {"background": str, "cards": {id: {"side", "title", "text"}}}; checks it is usable."""
    if not os.path.exists(path):
        raise SystemExit(f"Context pack not found: {path}. Put the 'context' folder next to the scripts, "
                         f"or set CONTEXT_ENABLED = False in config.py.")
    with open(path, encoding="utf-8") as stream:
        s = stream.read()
    bg = _BG_RE.search(s)
    if not bg:
        raise SystemExit(f"{path}: no '## Background' section found.")
    cards = {}
    for cid, side, title, text in _CARD_RE.findall(s):
        if side not in SIDES:
            raise SystemExit(f"{path}: card {cid} has side {side!r}; use one of {', '.join(SIDES)}.")
        if cid in cards:
            raise SystemExit(f"{path}: card id {cid} is used twice.")
        cards[cid] = {"side": side, "title": title.strip(), "text": " ".join(text.split())}
    have = Counter(c["side"] for c in cards.values())
    for diet, need in INFO_DIETS.items():
        for side, n in need.items():
            if have[side] < n:
                raise SystemExit(f"{path}: diet {diet!r} needs {n} {side} cards but the pack has {have[side]}.")
    return {"background": " ".join(bg.group(1).split()), "cards": cards}


def pick_cards(pack: dict, diet: str, agent_id: int) -> list:
    """The agent's card ids: the diet's number of cards per side, drawn at random (seeded),
    then shuffled so the side order gives nothing away."""
    rng = random.Random(f"{PERSONA_SEED}-cards-{agent_id}")
    chosen = []
    for side in SIDES:
        pool = sorted(cid for cid, c in pack["cards"].items() if c["side"] == side)
        chosen += rng.sample(pool, INFO_DIETS[diet].get(side, 0))
    rng.shuffle(chosen)
    return chosen


def context_block(pack: dict, card_ids: list) -> str:
    """The text inserted into the agent's prompt."""
    items = "\n".join(f"- {pack['cards'][cid]['text']}" for cid in card_ids)
    return (f"\nThe issue (this happens in a fictional city; the information below is everything "
            f"you know about it):\n{pack['background']}\n\n"
            f"What you have read and heard about it:\n{items}\n")


def assign_models_and_diets(cells: list, *, model_keys=None, diet_keys=None, seed=None) -> list:
    """
    For each cell, a list of (model_key, diet) pairs, one per agent, so that every
    cell gets the SAME multiset of pairs and pairs cycle through all model x diet
    combinations (each model writes for each diet). Then shuffled within the cell
    (seeded), so model and diet are not tied to persona order.
    """
    models = list(MODEL_POOL) if model_keys is None else list(model_keys)
    diets = (list(INFO_DIETS) if CONTEXT_ENABLED else ["none"]) if diet_keys is None else list(diet_keys)
    combos = [(m, d) for d in diets for m in models]
    out = []
    for c_idx, cell in enumerate(cells):
        pairs = [combos[i % len(combos)] for i in range(len(cell))]
        random.Random(f"{PERSONA_SEED if seed is None else seed}-mixdiet-{c_idx}").shuffle(pairs)
        out.append(pairs)
    return out


if __name__ == "__main__":
    pack = load_pack()
    print("Background:\n ", pack["background"], "\n")
    for cid, c in pack["cards"].items():
        print(f"  {cid:<4}{c['side']:<10} {len(c['text'].split()):>3} words  {c['title']}")
    print("\nExample agent prompt block (diet 'balanced', agent 0):")
    print(context_block(pack, pick_cards(pack, "balanced", 0)))
