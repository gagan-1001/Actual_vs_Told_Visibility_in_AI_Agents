"""
persona_map.py  --  makes the explanatory figures. No API calls, no database
needed (it recomputes personas and cells from config.py with the same seed,
so it shows EXACTLY what graph_init.py will create).

Produces (in ./figures/):
    workflow.png            the whole pipeline, start to finish
    persona_assignment.png  every agent as a tile, grouped by 2x2 cell;
                            colour = nature, letter = posting style,
                            text = interest domain; plus trait-count bars
    persona_assignment.csv  the same assignment as a table

Usage:
    python persona_map.py
"""

import os
import random
from collections import Counter

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Patch

from config import (N_AGENTS, N_ROUNDS, AGENTS_PER_CELL, CONDITIONS, NATURES, POSTING_STYLES,
                    INTEREST_DOMAINS, ATTENTION_LOW_INDEGREE, ATTENTION_HIGH_INDEGREE,
                    ATTENTION_OUT_DEGREE, MEMORY_WINDOW, FOLLOWER_COUNT_LOW_RANGE,
                    FOLLOWER_COUNT_HIGH_RANGE, validate_config)
from personas import generate_personas, assign_personas_to_cells, assign_initial_leanings

OUT = "figures"
NATURE_COLORS = {"shy": "#8ecae6", "extroverted": "#ffb703", "sarcastic": "#b5838d",
                 "earnest": "#90be6d", "dramatic": "#e76f51"}
STYLE_LETTER = {"terse": "T", "chatty": "C", "verbose": "V", "sporadic": "S"}
CELL_TITLE = {("LOW", "LOW"): "Actually LOW / Told LOW\n(baseline)",
              ("LOW", "HIGH"): "Actually LOW / Told HIGH\n(KEY mismatch cell)",
              ("HIGH", "LOW"): "Actually HIGH / Told LOW\n(KEY mismatch cell)",
              ("HIGH", "HIGH"): "Actually HIGH / Told HIGH\n(Twitter-like)"}
CELL_EDGE = {("LOW", "LOW"): "#4C72B0", ("LOW", "HIGH"): "#DD8452",
             ("HIGH", "LOW"): "#C44E52", ("HIGH", "HIGH"): "#55A868"}


def fmt_range(r):
    return f"{r[0]:,}-{r[1]:,}"


def persona_assignment_figure(cells, leanings):
    cols = max(1, round(AGENTS_PER_CELL ** 0.5))
    rows = -(-AGENTS_PER_CELL // cols)
    fig = plt.figure(figsize=(16, 15))
    gs = fig.add_gridspec(3, 2, height_ratios=[1, 1, 0.55], hspace=0.35, wspace=0.12)
    # layout mirrors the 2x2 table: rows = actual (LOW, HIGH), cols = told (LOW, HIGH)
    pos_of = {("LOW", "LOW"): (0, 0), ("LOW", "HIGH"): (0, 1), ("HIGH", "LOW"): (1, 0), ("HIGH", "HIGH"): (1, 1)}
    agent_id = 0
    first_id = {}
    for cond, cell in zip(CONDITIONS, cells):
        first_id[cond] = agent_id
        agent_id += len(cell)
    for cond, cell, leans in zip(CONDITIONS, cells, leanings):
        r, c = pos_of[cond]
        ax = fig.add_subplot(gs[r, c])
        for k, p in enumerate(cell):
            x, y = k % cols, rows - 1 - k // cols
            ax.add_patch(FancyBboxPatch((x + 0.05, y + 0.05), 0.9, 0.9,
                                        boxstyle="round,pad=0.0,rounding_size=0.08",
                                        facecolor=NATURE_COLORS[p["nature"]], edgecolor="white"))
            ax.text(x + 0.5, y + 0.66, f"#{first_id[cond] + k}  {STYLE_LETTER[p['posting_style']]}",
                    ha="center", va="center", fontsize=8, fontweight="bold")
            ax.text(x + 0.5, y + 0.42, p["interest_domain"].split(" and ")[0][:12],
                    ha="center", va="center", fontsize=6.5)
            ax.text(x + 0.5, y + 0.18, f"view {leans[k]:+d}", ha="center", va="center",
                    fontsize=7, fontweight="bold", color="#1d3557")
        ax.set_xlim(0, cols)
        ax.set_ylim(0, rows)
        ax.set_aspect("equal")
        ax.set_xticks([])
        ax.set_yticks([])
        for s in ax.spines.values():
            s.set_edgecolor(CELL_EDGE[cond])
            s.set_linewidth(3)
        indeg = ATTENTION_HIGH_INDEGREE if cond[0] == "HIGH" else ATTENTION_LOW_INDEGREE
        told = FOLLOWER_COUNT_HIGH_RANGE if cond[1] == "HIGH" else FOLLOWER_COUNT_LOW_RANGE
        ax.set_title(f"{CELL_TITLE[cond]}\nreal followers inside sim = {indeg}  |  "
                     f"told followers = {fmt_range(told)}", fontsize=10, color=CELL_EDGE[cond])

    # trait-count bars
    for j, (field, values, colors) in enumerate((
            ("nature", [t for t, _ in NATURES], [NATURE_COLORS[t] for t, _ in NATURES]),
            ("posting_style", [t for t, _ in POSTING_STYLES], ["#adb5bd", "#6c757d", "#495057", "#212529"]))):
        ax = fig.add_subplot(gs[2, j])
        labels = [f"A-{a}/T-{t}" for a, t in CONDITIONS]
        bottoms = [0] * len(CONDITIONS)
        for v, col in zip(values, colors):
            heights = [Counter(p[field] for p in cell)[v] for cell in cells]
            ax.bar(labels, heights, bottom=bottoms, color=col, edgecolor="white",
                   label=v if field == "nature" else f"{v} ({STYLE_LETTER[v]})")
            for i, h in enumerate(heights):
                if h:
                    ax.text(i, bottoms[i] + h / 2, str(h), ha="center", va="center", fontsize=8,
                            color="black" if field == "nature" else "white")
            bottoms = [b + h for b, h in zip(bottoms, heights)]
        ax.set_title(f"{field} counts per cell (balanced by design)", fontsize=10)
        ax.legend(fontsize=7, ncol=5 if field == "nature" else 4, loc="upper center",
                  bbox_to_anchor=(0.5, -0.12), frameon=False)
        ax.tick_params(axis="x", labelsize=8)

    fig.legend(handles=[Patch(color=c, label=n) for n, c in NATURE_COLORS.items()],
               loc="upper center", ncol=5, title="tile colour = nature   |   letter: T terse, "
               "C chatty, V verbose, S sporadic   |   small text = interest domain   |   "
               "view = standing view (-3..+3), same set in every cell",
               bbox_to_anchor=(0.5, 0.965), frameon=False, fontsize=9)
    fig.suptitle(f"How the {N_AGENTS} agents are assigned  --  {AGENTS_PER_CELL} per cell", fontsize=15,
                 fontweight="bold", y=0.995)
    path = os.path.join(OUT, "persona_assignment.png")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("Saved", path)


def _box(ax, x, y, w, h, title, body, color):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.15",
                                facecolor=color, edgecolor="#333333", linewidth=1.2))
    ax.text(x + 0.15, y + h - 0.18, title, fontsize=12.5, fontweight="bold", va="top")
    ax.text(x + 0.15, y + h - 0.6, body, fontsize=10, va="top", linespacing=1.4)


def _arrow(ax, x1, y1, x2, y2, text=""):
    ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                arrowprops=dict(arrowstyle="-|>", color="#333333", lw=1.5))
    if text:
        ax.text((x1 + x2) / 2 + 0.1, (y1 + y2) / 2, text, fontsize=7.5, style="italic", va="center")


def workflow_figure():
    fig, ax = plt.subplots(figsize=(15, 15.5))
    ax.set_xlim(0, 15)
    ax.set_ylim(3.8, 19.7)
    ax.axis("off")
    W = 6.6
    L, R = 0.4, 8.0
    setup, persona, sim, measure, out = "#e9ecef", "#fde2e4", "#dbe7f5", "#fff1c1", "#d8f3dc"

    _box(ax, L, 17.6, W, 1.95, "1. check_setup.py  +  topic_check.py",
         "check_setup: packages, API key, 2 test calls.\n"
         "topic_check: for each candidate topic, assign views\n-3..+3 and check the model argues BOTH sides.\n"
         "Pick a PASS topic.", setup)
    _box(ax, R, 17.6, W, 1.95, "2. db_setup.py",
         "Creates simulation.db with 7 tables: agents, posts, ties,\nround_context, run_config, manipulation_check,\nscore_validation. "
         "UNIQUE(agent, round) -> resume-safe.", setup)
    _arrow(ax, L + W, 18.6, R, 18.6)

    _box(ax, L, 14.1, 14.2, 3.0, "3. graph_init.py  --  build the agents and the network (no API calls)",
         f"a) Trait pools:  {len(INTEREST_DOMAINS)} interest domains  x  {len(POSTING_STYLES)} posting styles  x  "
         f"{len(NATURES)} natures  =  {len(INTEREST_DOMAINS) * len(POSTING_STYLES) * len(NATURES)} possible personas\n"
         f"b) personas.py picks {N_AGENTS} distinct personas, cycling through every style x nature pair so all "
         f"traits are used equally often\n"
         f"c) Balanced dealing into the 4 cells ({AGENTS_PER_CELL} each): every cell gets the same mix of natures "
         f"and posting styles\n"
         f"d) Each agent gets a TOLD follower number (goes into its prompt):  LOW {fmt_range(FOLLOWER_COUNT_LOW_RANGE)}   "
         f"HIGH {fmt_range(FOLLOWER_COUNT_HIGH_RANGE)}\n"
         f"e) Attention graph = ACTUAL visibility:  LOW agents get exactly {ATTENTION_LOW_INDEGREE} follower(s), "
         f"HIGH agents {ATTENTION_HIGH_INDEGREE} (out of {N_AGENTS - 1})\n"
         f"f) Everyone follows at least {ATTENTION_OUT_DEGREE} others (extra follows go to HIGH agents so LOW "
         f"agents stay LOW)\n"
         f"g) Standing view -3..+3 per agent: the SAME symmetric mix in every cell (shown every round)\n"
         f"   -> writes agents + ties; prints realized in-degree and trait balance per cell", persona)
    _arrow(ax, 7.5, 17.6, 7.5, 17.1)

    _box(ax, L, 10.45, 14.2, 3.15, f"4. simulate.py  --  {N_ROUNDS} rounds x {N_AGENTS} agents "
         f"= {N_ROUNDS * N_AGENTS} posts",
         "START: you type the TOPIC once; then the -3/+3 POLES are fixed (you approve) BEFORE any post exists.\n"
         "Each round, agents run in parallel (they only read EARLIER rounds). For one agent:\n"
         "   prompt = persona + standing view + belief line ('You have N followers...') + feed\n"
         "            + own past posts + topic + format rules\n"
         f"   feed = latest {MEMORY_WINDOW} CLEAN posts from earlier rounds by agents it actually follows\n"
         "   -> Nemotron call -> text after the LAST 'FINAL_POST:' -> quality check (marker? copy of example?\n"
         "      reasoning left over? too long? copy of a feed/own post?) -> regenerate if needed\n"
         "      -> save post + flag + raw reply + the exact post_ids in its feed\n"
         "   -> BELIEF CHECK (follow-up turn): 'how many people will see your post? how visible do you feel, 1-7?'", sim)
    _arrow(ax, 7.5, 14.1, 7.5, 13.6)

    _box(ax, L, 8.2, 14.2, 1.95, "5. stance_scorer.py  --  measure every clean post",
         "Poles (short, absolute, no reasons) already fixed. One post per call: 1) what does the author WANT (tone never\n"
         "flips it; only clear mockery does), 2) side A/B/neither, 3) strength 1-3. A/B order randomized per post.\n"
         "Scorer blind to condition. --selftest checks known posts; human_validation.py compares with human coders.", measure)
    _arrow(ax, 7.5, 10.6, 7.5, 10.15)

    _box(ax, L, 3.9, W + 0.2, 3.75, "6. analysis.py  ->  analysis_outputs/",
         "0 data quality: flags, SD of scores\n"
         "1 manipulation checks: real in-degree +\n   belief (expected viewers, felt visibility)\n   + starting view taken up? drift?\n"
         "2 per-cell summary (outgoing vs incoming)\n"
         "3 beta regression + best-fit line per cell,\n   extremity model, sign-flip check\n"
         "4 stance_trajectory.png\n5 similarity matrix + heatmap,\n   homophily by condition / by network\n"
         "6 persona / trait breakdown", out)
    _box(ax, R - 0.2, 5.55, W + 0.2, 2.1, "7. visualize.py",
         "network_diagram.png\nnetwork_interactive.html\n(colour = cell, size = real in-degree,\n"
         "fixed layout, hover for persona)\nCan run any time after step 3.", out)
    _box(ax, R - 0.2, 3.9, W + 0.2, 1.35, "persona_map.py / scaling_preview.py",
         "Explanatory figures (this one, persona tiles,\nscaling table). No API, no database.", setup)
    _arrow(ax, 4.0, 8.2, 4.0, 7.65)
    _arrow(ax, 11.0, 8.2, 11.0, 7.65)

    ax.set_title("End-to-end workflow", fontsize=17, fontweight="bold")
    path = os.path.join(OUT, "workflow.png")
    fig.savefig(path, dpi=140, bbox_inches="tight")
    plt.close(fig)
    print("Saved", path)


def write_csv(cells, leanings):
    import csv
    path = os.path.join(OUT, "persona_assignment.csv")
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["agent_id", "actual_visibility", "told_visibility", "nature", "posting_style",
                    "interest_domain", "initial_leaning", "persona_text"])
        aid = 0
        for (a, t), cell, leans in zip(CONDITIONS, cells, leanings):
            for p, lv in zip(cell, leans):
                w.writerow([aid, a, t, p["nature"], p["posting_style"], p["interest_domain"], lv,
                            p["persona_text"]])
                aid += 1
    print("Saved", path)


if __name__ == "__main__":
    validate_config()
    os.makedirs(OUT, exist_ok=True)
    personas = generate_personas(N_AGENTS)
    cells = assign_personas_to_cells(personas, len(CONDITIONS), AGENTS_PER_CELL)
    leanings = assign_initial_leanings(cells)
    persona_assignment_figure(cells, leanings)
    workflow_figure()
    write_csv(cells, leanings)
