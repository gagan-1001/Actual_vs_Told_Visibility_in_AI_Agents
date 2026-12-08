"""
graph_init.py  --  creates the N_AGENTS agents and the internal attention
graph that drives feed routing.

Per agent:
    persona + traits            -- from personas.py (balanced across cells)
    condition (actual, told)    -- which 2x2 cell it belongs to
    initial_leaning             -- starting view -3..+3, same symmetric mix in every cell
    real_follower_count         -- narrative number (never shown to the agent)
    told_follower_count         -- the number written into its belief line
    attention_indegree_target   -- how many OTHER agents will actually follow it

Graph construction (edge A -> B means "A follows B", so B's posts appear in
A's feed; B's in-degree = B's REAL visibility):
    Pass 1  (the manipulated variable): each agent receives exactly its
            target number of followers, chosen at random.
    Pass 2  (baseline, NOT manipulated): any agent that follows fewer than
            ATTENTION_OUT_DEGREE others gets extra follows so its feed is
            never empty. These extra follows point at HIGH-actual agents
            first, so they never raise a LOW agent's in-degree above its
            target. (Previously they pointed at anyone; harmless at N=100,
            but at small N it blurred the LOW/HIGH contrast badly.)

Actual visibility is ASSIGNED here, never left to emerge -- a core
methodological requirement. The graph is fixed for the whole run.

Safety: refuses to run if posts already exist (rebuilding the network under
an existing run would corrupt it). Run reset_db.py first to start over.

Usage:
    python graph_init.py
"""

import json
import math
import random
import sqlite3

import networkx as nx

from config import (
    DB_PATH, N_AGENTS, AGENTS_PER_CELL, CONDITIONS,
    ATTENTION_LOW_INDEGREE, ATTENTION_HIGH_INDEGREE, ATTENTION_OUT_DEGREE,
    FOLLOWER_COUNT_LOW_RANGE, FOLLOWER_COUNT_HIGH_RANGE, PERSONA_SEED,
    INITIAL_LEANING_ENABLED, CONTEXT_ENABLED, MODEL_POOL, INFO_DIETS, validate_config,
)
from personas import generate_personas, assign_personas_to_cells, assign_initial_leanings, balance_table
from context_pack import load_pack, pick_cards, assign_models_and_diets


def sample_log_uniform(rng: random.Random, low: int, high: int) -> int:
    """Evenly spread across orders of magnitude (as real follower counts are)."""
    return int(round(math.exp(rng.uniform(math.log(low), math.log(high)))))


def build_agent_roster():
    validate_config()
    personas = generate_personas(N_AGENTS)
    cells = assign_personas_to_cells(personas, len(CONDITIONS), AGENTS_PER_CELL)
    leanings = (assign_initial_leanings(cells) if INITIAL_LEANING_ENABLED
                else [[0] * len(c) for c in cells])   # no standing views: store 0 for everyone
    mixes = assign_models_and_diets(cells)          # v3: same model x diet mix in every cell
    pack = load_pack() if CONTEXT_ENABLED else None
    rng = random.Random(PERSONA_SEED)

    roster = []
    agent_id = 0
    for (actual_vis, told_vis), cell_personas, cell_leanings, cell_mix in zip(CONDITIONS, cells, leanings, mixes):
        real_range = FOLLOWER_COUNT_HIGH_RANGE if actual_vis == "HIGH" else FOLLOWER_COUNT_LOW_RANGE
        told_range = FOLLOWER_COUNT_HIGH_RANGE if told_vis == "HIGH" else FOLLOWER_COUNT_LOW_RANGE
        for p, lean, (model_key, diet) in zip(cell_personas, cell_leanings, cell_mix):
            roster.append({
                "agent_id": agent_id,
                "persona_text": p["persona_text"],
                "interest_domain": p["interest_domain"],
                "posting_style": p["posting_style"],
                "nature": p["nature"],
                "condition_actual_visibility": actual_vis,
                "condition_told_visibility": told_vis,
                "real_follower_count": sample_log_uniform(rng, *real_range),
                "told_follower_count": sample_log_uniform(rng, *told_range),
                "attention_indegree_target": (
                    ATTENTION_HIGH_INDEGREE if actual_vis == "HIGH" else ATTENTION_LOW_INDEGREE
                ),
                "initial_leaning": lean,
                "llm_model": model_key,
                "info_diet": diet if CONTEXT_ENABLED else None,
                "card_ids": json.dumps(pick_cards(pack, diet, agent_id)) if CONTEXT_ENABLED else None,
            })
            agent_id += 1
    return roster, cells


def build_graph(roster, *, seed=None, minimum_outdegree=None):
    G = nx.DiGraph()
    for a in roster:
        G.add_node(a["agent_id"], **a)

    agent_ids = [a["agent_id"] for a in roster]
    high_ids = {a["agent_id"] for a in roster if a["condition_actual_visibility"] == "HIGH"}
    rng = random.Random(PERSONA_SEED + 1 if seed is None else seed)

    # Pass 1: real visibility (in-degree), deliberately assigned
    for a in roster:
        target = a["agent_id"]
        candidates = [aid for aid in agent_ids if aid != target]
        for src in rng.sample(candidates, k=min(a["attention_indegree_target"], len(candidates))):
            G.add_edge(src, target)

    # Pass 2: minimum out-degree, pointing at HIGH-actual agents first
    for a in roster:
        src = a["agent_id"]
        needed = max(0, (ATTENTION_OUT_DEGREE if minimum_outdegree is None else minimum_outdegree) - G.out_degree(src))
        if needed == 0:
            continue
        free = [aid for aid in agent_ids if aid != src and not G.has_edge(src, aid)]
        preferred = [aid for aid in free if aid in high_ids]
        rng.shuffle(preferred)
        chosen = preferred[:needed]
        if len(chosen) < needed:  # only if there aren't enough HIGH agents left
            rest = [aid for aid in free if aid not in high_ids]
            chosen += rng.sample(rest, k=min(needed - len(chosen), len(rest)))
        for tgt in chosen:
            G.add_edge(src, tgt)

    tie_rows = [(u, v, 0) for u, v in G.edges()]
    return G, tie_rows


def write_to_db(roster, tie_rows, db_path: str = DB_PATH):
    conn = sqlite3.connect(db_path)
    tables = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    if "agents" not in tables:
        conn.close()
        raise SystemExit("No schema found. Run:  python db_setup.py  first.")
    n_posts = conn.execute("SELECT COUNT(*) FROM posts").fetchone()[0]
    if n_posts > 0:
        conn.close()
        raise SystemExit(
            f"{n_posts} posts already exist. Rebuilding agents/network now would corrupt that run.\n"
            f"To start over:  python reset_db.py  then  python graph_init.py"
        )
    # Idempotent: replaces any previous roster/graph (e.g. from a larger N_AGENTS)
    conn.execute("DELETE FROM ties")
    conn.execute("DELETE FROM agents")
    conn.executemany(
        """INSERT INTO agents
           (agent_id, persona_text, interest_domain, posting_style, nature,
            condition_actual_visibility, condition_told_visibility,
            real_follower_count, told_follower_count, attention_indegree_target, initial_leaning,
            llm_model, info_diet, card_ids)
           VALUES (:agent_id, :persona_text, :interest_domain, :posting_style, :nature,
                   :condition_actual_visibility, :condition_told_visibility,
                   :real_follower_count, :told_follower_count, :attention_indegree_target,
                   :initial_leaning, :llm_model, :info_diet, :card_ids)""",
        roster,
    )
    conn.executemany("INSERT INTO ties (from_agent_id, to_agent_id, round_num) VALUES (?, ?, ?)",
                     tie_rows)
    conn.commit()
    conn.close()


def summarize(roster, G, cells):
    print(f"{len(roster)} agents created ({AGENTS_PER_CELL} per cell).\n")
    print("Realized attention graph per cell (this is the check that ACTUAL visibility worked):")
    print(f"  targets: LOW in-degree = {ATTENTION_LOW_INDEGREE}, HIGH in-degree = {ATTENTION_HIGH_INDEGREE}, "
          f"minimum out-degree = {ATTENTION_OUT_DEGREE}")
    for actual, told in CONDITIONS:
        ids = [a["agent_id"] for a in roster
               if a["condition_actual_visibility"] == actual and a["condition_told_visibility"] == told]
        ins = [G.in_degree(i) for i in ids]
        outs = [G.out_degree(i) for i in ids]
        print(f"  actual={actual:<4} told={told:<4}  in-degree mean={sum(ins)/len(ins):5.1f} "
              f"(min {min(ins)}, max {max(ins)})   out-degree mean={sum(outs)/len(outs):5.1f}")
    print(f"\nTotal attention edges: {G.number_of_edges()}\n")
    print("Persona balance across cells:")
    print(balance_table(cells, CONDITIONS))
    print("\nModel and information-diet mix per cell (v3; identical in every cell):")
    keys = sorted({(a["llm_model"], a["info_diet"]) for a in roster}, key=str)
    for actual, told in CONDITIONS:
        sub = [a for a in roster if a["condition_actual_visibility"] == actual and a["condition_told_visibility"] == told]
        by_model = {m: sum(a["llm_model"] == m for a in sub) for m in MODEL_POOL}
        by_diet = {d: sum(a["info_diet"] == d for a in sub) for d in INFO_DIETS} if CONTEXT_ENABLED else {}
        print(f"  A:{actual:<4} T:{told:<4} models {by_model}" + (f"  diets {by_diet}" if by_diet else ""))
    if CONTEXT_ENABLED:
        print(f"  every model x diet pair appears {min(sum((a['llm_model'], a['info_diet']) == k for a in roster) for k in keys)}"
              f"-{max(sum((a['llm_model'], a['info_diet']) == k for a in roster) for k in keys)} times overall")
    if not INITIAL_LEANING_ENABLED:
        print("\nStanding views: DISABLED (INITIAL_LEANING_ENABLED = False) -- agents post their own opinion.")
        return
    print("\nStarting leanings per cell (-3..+3, identical mix in every cell):")
    for actual, told in CONDITIONS:
        ls = sorted(a["initial_leaning"] for a in roster
                    if a["condition_actual_visibility"] == actual and a["condition_told_visibility"] == told)
        print(f"  A:{actual:<4} T:{told:<4} {ls}")


if __name__ == "__main__":
    roster, cells = build_agent_roster()
    G, tie_rows = build_graph(roster)
    write_to_db(roster, tie_rows)
    summarize(roster, G, cells)
    nx.write_gexf(G, "initial_network.gexf")
    print("\nSaved initial_network.gexf; wrote agents + round-0 ties to", DB_PATH)
