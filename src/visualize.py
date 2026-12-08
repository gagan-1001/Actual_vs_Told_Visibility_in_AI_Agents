"""
visualize.py  --  network diagrams. Needs only graph_init.py to have run
(no posts or scores required).

    network_diagram.png       static image: node colour = 2x2 cell,
                              node size = REAL in-degree inside the simulation
    network_interactive.html  open in a browser; hover for persona details,
                              drag nodes by hand

FIXES: draw_interactive() now uses a precomputed fixed layout with physics
turned off (Bug 6 -- the uploaded file still had the jittering physics
simulation). Node size now reflects real in-degree (actual visibility as the
agents experience it) instead of the narrative follower number, which no
agent ever sees. DB_PATH now comes from config.py.

Usage:
    python visualize.py
"""

import math
import sqlite3

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import networkx as nx
from matplotlib.lines import Line2D

from config import DB_PATH

MAX_LABELED_NODES = 25
LAYOUT_SEED = 42

CELL_COLORS = {("LOW", "LOW"): "#4C72B0", ("LOW", "HIGH"): "#DD8452",
               ("HIGH", "LOW"): "#C44E52", ("HIGH", "HIGH"): "#55A868"}
CELL_LABELS = {("LOW", "LOW"): "Actually LOW / Told LOW  (baseline)",
               ("LOW", "HIGH"): "Actually LOW / Told HIGH  (mismatch)",
               ("HIGH", "LOW"): "Actually HIGH / Told LOW  (mismatch)",
               ("HIGH", "HIGH"): "Actually HIGH / Told HIGH (Twitter-like)"}


def load_graph(db_path=DB_PATH):
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    agents = {r["agent_id"]: dict(r) for r in conn.execute("SELECT * FROM agents")}
    ties = conn.execute("SELECT from_agent_id, to_agent_id FROM ties WHERE round_num = 0").fetchall()
    conn.close()
    G = nx.DiGraph()
    for aid, a in agents.items():
        G.add_node(aid, **a)
    G.add_edges_from((s, d) for s, d in ties)
    return G, agents


def compute_layout(G):
    return nx.spring_layout(G, seed=LAYOUT_SEED, k=0.6)


def _cell(a):
    return (a["condition_actual_visibility"], a["condition_told_visibility"])


def draw_static(G, agents, pos, out_path="network_diagram.png"):
    fig, ax = plt.subplots(figsize=(11, 10))
    colors = [CELL_COLORS[_cell(agents[n])] for n in G.nodes()]
    sizes = [60 + 18 * G.in_degree(n) for n in G.nodes()]
    nx.draw_networkx_edges(G, pos, ax=ax, edge_color="#999999", alpha=0.2, arrows=True,
                           arrowsize=6, width=0.5, connectionstyle="arc3,rad=0.05")
    nx.draw_networkx_nodes(G, pos, ax=ax, node_color=colors, node_size=sizes,
                           edgecolors="white", linewidths=0.8)
    sample = list(G.nodes())[:MAX_LABELED_NODES]
    nx.draw_networkx_labels(G, pos, ax=ax, labels={i: str(i) for i in sample}, font_size=7)
    ax.legend(handles=[Line2D([0], [0], marker="o", color="w", label=CELL_LABELS[c],
                              markerfacecolor=col, markersize=12) for c, col in CELL_COLORS.items()],
              loc="upper center", bbox_to_anchor=(0.5, -0.02), frameon=False, fontsize=10)
    ax.set_title("Attention network -- colour = 2x2 cell, size = real in-degree (who actually sees them)",
                 fontsize=12, fontweight="bold")
    ax.axis("off")
    plt.tight_layout()
    plt.savefig(out_path, dpi=160, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved static diagram to {out_path}")


def draw_interactive(G, agents, pos, out_path="network_interactive.html"):
    try:
        from pyvis.network import Network
    except ImportError:
        print("pyvis not installed -- run: pip install pyvis")
        return
    net = Network(height="800px", width="100%", directed=True, notebook=False,
                  bgcolor="#111111", font_color="white")
    scale = 900
    for aid in G.nodes():
        a = agents[aid]
        tooltip = (f"Agent {aid}\n"
                   f"Actual visibility: {a['condition_actual_visibility']} "
                   f"(real in-degree {G.in_degree(aid)})\n"
                   f"Told visibility: {a['condition_told_visibility']} "
                   f"(told {a['told_follower_count']:,} followers)\n"
                   f"Interest: {a['interest_domain']} | Style: {a['posting_style']} | "
                   f"Nature: {a['nature']}\nPersona: {a['persona_text']}")
        x, y = pos[aid]
        net.add_node(aid, label=str(aid), title=tooltip, color=CELL_COLORS[_cell(a)],
                     size=6 + 1.2 * math.sqrt(G.in_degree(aid)) * 3,
                     x=float(x) * scale, y=float(y) * scale, physics=False)
    for s, d in G.edges():
        net.add_edge(s, d, arrows="to", color="#555555")
    net.toggle_physics(False)
    net.write_html(out_path)
    print(f"Saved interactive diagram to {out_path} -- open it in any browser")


if __name__ == "__main__":
    G, agents = load_graph()
    if G.number_of_nodes() == 0:
        raise SystemExit("No agents found. Run graph_init.py first.")
    pos = compute_layout(G)
    draw_static(G, agents, pos)
    draw_interactive(G, agents, pos)
