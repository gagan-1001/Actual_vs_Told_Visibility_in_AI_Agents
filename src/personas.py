"""
personas.py  --  builds the agents' personalities and decides which 2x2
cell each one goes into. No API calls, no database.

A persona = one value from each of three trait dimensions (config.py):
    interest_domain  (18 values)  e.g. "gaming"
    posting_style    (4 values)   e.g. "terse"
    nature           (5 values)   e.g. "sarcastic"
18 x 4 x 5 = 360 distinct personas, so up to 360 agents never repeat.

TWO-STEP PROCESS (both deterministic, controlled by PERSONA_SEED):

  Step 1 -- generate_personas(n): picks n distinct personas so that every
    nature and every posting style is used (almost) equally often overall,
    and interest domains are spread as evenly as possible.

  Step 2 -- assign_personas_to_cells(...): deals those personas into the
    four 2x2 cells so each cell gets the same mix of natures and posting
    styles. Without this, one cell could end up with, say, 8 "dramatic"
    agents and another with 2 -- and then a difference between cells could
    be caused by personality rather than by visibility (a confound). The
    earlier version assigned personas in plain shuffled order and had
    exactly this problem.

Preview (no API, no database):
    python personas.py
"""

import random
from collections import Counter

from config import INTEREST_DOMAINS, POSTING_STYLES, NATURES, PERSONA_SEED


def _compose_text(domain: str, style_desc: str, nature_desc: str) -> str:
    return f"A teen who's {nature_desc}, really into {domain}, and {style_desc}."


def generate_personas(n: int, seed: int = PERSONA_SEED) -> list:
    """Returns n distinct persona dicts with balanced trait counts."""
    max_combos = len(INTEREST_DOMAINS) * len(POSTING_STYLES) * len(NATURES)
    if n > max_combos:
        raise ValueError(
            f"Requested {n} personas but only {max_combos} distinct trait "
            f"combinations exist. Add values to INTEREST_DOMAINS, POSTING_STYLES "
            f"or NATURES in config.py."
        )
    rng = random.Random(seed)

    # All (posting_style, nature) pairs, visited in a fixed shuffled cycle:
    # every pair is used once before any pair is used twice -> balanced.
    pairs = [(s, nat) for s in POSTING_STYLES for nat in NATURES]
    rng.shuffle(pairs)

    domain_use = Counter({d: 0 for d in INTEREST_DOMAINS})
    used = set()
    personas = []
    i = 0
    while len(personas) < n:
        (style_tag, style_desc), (nature_tag, nature_desc) = pairs[i % len(pairs)]
        i += 1
        free = [d for d in INTEREST_DOMAINS if (d, style_tag, nature_tag) not in used]
        if not free:
            continue  # this pair already has every domain
        least = min(domain_use[d] for d in free)
        domain = rng.choice([d for d in free if domain_use[d] == least])
        used.add((domain, style_tag, nature_tag))
        domain_use[domain] += 1
        personas.append({
            "interest_domain": domain,
            "posting_style": style_tag,
            "nature": nature_tag,
            "persona_text": _compose_text(domain, style_desc, nature_desc),
        })
    return personas


def assign_personas_to_cells(personas: list, n_cells: int, per_cell: int,
                             seed: int = PERSONA_SEED) -> list:
    """
    Deals personas into n_cells groups of per_cell so that nature,
    posting_style and interest_domain are as evenly spread across cells as
    possible. Greedy: personas are processed grouped by nature (then style),
    and each goes to the open cell that currently has the FEWEST agents with
    the same nature, then same style, then same domain; ties broken by the
    seeded RNG. Returns a list of n_cells lists of persona dicts.
    """
    assert len(personas) == n_cells * per_cell
    rng = random.Random(seed + 7)

    order = list(range(len(personas)))
    rng.shuffle(order)
    order.sort(key=lambda k: (personas[k]["nature"], personas[k]["posting_style"]))

    cells = [[] for _ in range(n_cells)]
    counts = [Counter() for _ in range(n_cells)]
    for k in order:
        p = personas[k]
        open_cells = [c for c in range(n_cells) if len(cells[c]) < per_cell]

        def key(c):
            return (counts[c][("nature", p["nature"])],
                    counts[c][("style", p["posting_style"])],
                    counts[c][("domain", p["interest_domain"])],
                    len(cells[c]))

        best = min(key(c) for c in open_cells)
        c = rng.choice([c for c in open_cells if key(c) == best])
        cells[c].append(p)
        counts[c][("nature", p["nature"])] += 1
        counts[c][("style", p["posting_style"])] += 1
        counts[c][("domain", p["interest_domain"])] += 1

    for c in cells:  # stable, readable order inside each cell
        rng.shuffle(c)
    return cells


def leaning_multiset(per_cell: int) -> list:
    """
    The SAME symmetric set of standing views for every cell, as close to equally
    many agents at each level -3..+3 as possible (mean exactly 0):
      8 per cell  -> -3 -2 -1 0 0 +1 +2 +3
      25 per cell -> four each at +/-3 and +/-2, three each at +/-1 and 0
    Leftover places go to 0 (if odd), then to the strongest pairs first.
    """
    q, r = divmod(per_cell, 7)
    counts = {k: q for k in range(-3, 4)}
    if r % 2:
        counts[0] += 1
        r -= 1
    for k in (3, 2, 1):
        if r == 0:
            break
        counts[k] += 1
        counts[-k] += 1
        r -= 2
    return sorted(k for k, c in counts.items() for _ in range(c))


def assign_initial_leanings(cells: list, seed: int = PERSONA_SEED) -> list:
    """
    Returns a list (one per cell) of starting leanings, aligned with the persona
    order inside each cell. Every cell gets the identical multiset, so leaning
    can't differ systematically between conditions. Within a cell, personas
    are ordered by nature and dealt a shuffled set, spreading leanings across natures.
    """
    rng = random.Random(seed + 11)
    result = []
    for cell in cells:
        vals = leaning_multiset(len(cell))
        order = sorted(range(len(cell)), key=lambda i: (cell[i]["nature"], rng.random()))
        shuffled = vals[:]
        rng.shuffle(shuffled)
        lean = [0] * len(cell)
        for pos, i in enumerate(order):
            lean[i] = shuffled[pos]
        result.append(lean)
    return result


def balance_table(cells: list, conditions: list) -> str:
    """Plain-text table of trait counts per cell (used by graph_init.py)."""
    lines = []
    for field, values in (("nature", [t for t, _ in NATURES]),
                          ("posting_style", [t for t, _ in POSTING_STYLES])):
        lines.append(f"{field:<14}" + "".join(f"{v:>12}" for v in values))
        for (actual, told), cell in zip(conditions, cells):
            cnt = Counter(p[field] for p in cell)
            lines.append(f"  A:{actual:<4} T:{told:<4}" + "".join(f"{cnt[v]:>12}" for v in values))
    return "\n".join(lines)


if __name__ == "__main__":
    from config import N_AGENTS, AGENTS_PER_CELL, CONDITIONS
    ps = generate_personas(N_AGENTS)
    cells = assign_personas_to_cells(ps, len(CONDITIONS), AGENTS_PER_CELL)
    for i, p in enumerate(ps[:10]):
        print(f"{i}: {p['persona_text']}")
    print(f"\n{len(ps)} distinct personas. Trait balance across the four cells:\n")
    print(balance_table(cells, CONDITIONS))
    leans = assign_initial_leanings(cells)
    print("\nStarting leanings per cell (identical in every cell):")
    for (a, t), l in zip(CONDITIONS, leans):
        print(f"  A:{a:<4} T:{t:<4} {sorted(l)}  mean {sum(l) / len(l):+.2f}")
