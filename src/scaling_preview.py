"""
scaling_preview.py  --  what changes if you change N_AGENTS? Builds the REAL
roster + attention graph (same code as graph_init.py) for several agent
counts, WITHOUT touching the database or the API, and reports:

  per cell            agents in each 2x2 cell (statistical power)
  LOW / HIGH in-deg   realized followers inside the simulation
  out-deg             how many agents each agent follows
  feed share          fraction of followed agents' posts an agent actually
                      sees per round  (= MEMORY_WINDOW / out-degree)
  reach LOW / HIGH    expected number of agents that see one post by a
                      LOW / HIGH agent in the next round
  calls               approximate API calls: posts (+10% retries) + belief
                      checks (if enabled) + batch scoring calls

Usage:
    python scaling_preview.py                  (default list of N)
    python scaling_preview.py 40 100 200       (your own list)
Saves figures/scaling_preview.png and figures/scaling_preview.csv
"""

import math
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

import config
import graph_init


def preview(n: int) -> dict:
    low = max(1, round(config.ATTENTION_LOW_FRACTION * (n - 1)))
    high = max(low + 1, round(config.ATTENTION_HIGH_FRACTION * (n - 1)))
    out_min = min(8, n - 1)
    # temporarily point both modules at this N
    saved = {}
    for mod in (config, graph_init):
        for k, v in dict(N_AGENTS=n, AGENTS_PER_CELL=n // 4, ATTENTION_LOW_INDEGREE=low,
                         ATTENTION_HIGH_INDEGREE=high, ATTENTION_OUT_DEGREE=out_min).items():
            if hasattr(mod, k):
                saved[(mod, k)] = getattr(mod, k)
                setattr(mod, k, v)
    try:
        roster, _ = graph_init.build_agent_roster()
        G, _ = graph_init.build_graph(roster)
    finally:
        for (mod, k), v in saved.items():
            setattr(mod, k, v)

    is_high = {a["agent_id"]: a["condition_actual_visibility"] == "HIGH" for a in roster}
    ins_low = [G.in_degree(a) for a in G if not is_high[a]]
    ins_high = [G.in_degree(a) for a in G if is_high[a]]
    outs = [G.out_degree(a) for a in G]
    mean_out = sum(outs) / len(outs)
    see = min(1.0, config.MEMORY_WINDOW / mean_out)
    posts = n * config.N_ROUNDS
    return {"N_AGENTS": n, "per_cell": n // 4,
            "LOW_indeg": round(sum(ins_low) / len(ins_low), 1),
            "HIGH_indeg": round(sum(ins_high) / len(ins_high), 1),
            "HIGH/LOW_ratio": round((sum(ins_high) / len(ins_high)) / (sum(ins_low) / len(ins_low)), 1),
            "out_deg": round(mean_out, 1), "feed_share": round(see, 2),
            "reach_LOW": round(sum(ins_low) / len(ins_low) * see, 1),
            "reach_HIGH": round(sum(ins_high) / len(ins_high) * see, 1),
            "posts": posts,
            "api_calls_approx": int(posts * 1.1
                                    + (posts if config.MANIPULATION_CHECK_ENABLED else 0)
                                    + math.ceil(posts / config.SCORE_BATCH_SIZE) * 1.1 + 1)}


if __name__ == "__main__":
    ns = [int(x) for x in sys.argv[1:]] or [20, 40, 60, 100, 200, 360]
    rows = [preview(n) for n in ns]
    df = pd.DataFrame(rows)
    pd.set_option("display.width", 200)
    print(df.to_string(index=False))
    os.makedirs("figures", exist_ok=True)
    df.to_csv("figures/scaling_preview.csv", index=False)

    fig, axes = plt.subplots(1, 3, figsize=(16, 4.6))
    axes[0].plot(df.N_AGENTS, df.LOW_indeg, "o-", label="LOW actual")
    axes[0].plot(df.N_AGENTS, df.HIGH_indeg, "o-", label="HIGH actual")
    axes[0].plot(df.N_AGENTS, df.out_deg, "s--", color="grey", label="out-degree (follows)")
    axes[0].set_title("Real followers inside the simulation")
    axes[1].plot(df.N_AGENTS, df.reach_LOW, "o-", label="LOW agent's post")
    axes[1].plot(df.N_AGENTS, df.reach_HIGH, "o-", label="HIGH agent's post")
    axes[1].set_title(f"Agents who actually SEE one post next round\n(feed shows {config.MEMORY_WINDOW} posts)")
    axes[2].bar(df.N_AGENTS.astype(str), df.api_calls_approx, color="#6c757d")
    axes[2].set_title(f"Approx. API calls ({config.N_ROUNDS} rounds: posts, belief checks, batch scoring)")
    for ax in axes[:2]:
        ax.set_xlabel("N_AGENTS")
        ax.legend(fontsize=8)
        ax.grid(alpha=0.3)
    axes[2].set_xlabel("N_AGENTS")
    plt.tight_layout()
    plt.savefig("figures/scaling_preview.png", dpi=150)
    print("\nSaved figures/scaling_preview.png and figures/scaling_preview.csv")
