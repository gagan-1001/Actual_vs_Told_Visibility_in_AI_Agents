"""
plot_visibility.py  --  finds and plots the agents' EXPECTED VISIBILITY (the belief
manipulation check). No API calls; reads simulation.db only.

Where the data lives: table `manipulation_check` in simulation.db, one row per agent
per round (columns: agent_id, round_num, expected_viewers, felt_visibility, raw_text).
This script joins it with each agent's cell and with the follower number it was told.

Outputs (in analysis_outputs/):
    expected_visibility.csv   every answer, with the cell, the told follower number
                              and expected / told ratio  (open in Excel)
    expected_visibility.png   four panels:
        1. expected viewers per cell (log scale; each dot = one agent-round)
        2. told followers (what the prompt said) vs expected viewers (what the agent
           answered), with fitted line and Spearman correlation  = dose-response
        3. felt visibility (1-7) per cell
        4. median expected viewers per round, told-HIGH vs told-LOW agents
Also prints a summary table.

Usage:
    python plot_visibility.py
"""

import os
import sqlite3

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from config import DB_PATH

OUT_DIR = "analysis_outputs"
CELLS = [("LOW", "LOW"), ("LOW", "HIGH"), ("HIGH", "LOW"), ("HIGH", "HIGH")]
COLORS = {("LOW", "LOW"): "#4C72B0", ("LOW", "HIGH"): "#DD8452",
          ("HIGH", "LOW"): "#C44E52", ("HIGH", "HIGH"): "#55A868"}
LABELS = {("LOW", "LOW"): "Actual LOW\nTold LOW", ("LOW", "HIGH"): "Actual LOW\nTold HIGH",
          ("HIGH", "LOW"): "Actual HIGH\nTold LOW", ("HIGH", "HIGH"): "Actual HIGH\nTold HIGH"}


def load():
    conn = sqlite3.connect(DB_PATH)
    d = pd.read_sql("""SELECT m.agent_id, m.round_num, m.expected_viewers, m.felt_visibility,
                              a.condition_actual_visibility AS actual, a.condition_told_visibility AS told,
                              a.told_follower_count
                       FROM manipulation_check m JOIN agents a USING (agent_id)""", conn)
    conn.close()
    d["cell"] = list(zip(d["actual"], d["told"]))
    d["ratio"] = d["expected_viewers"] / d["told_follower_count"]
    return d


def main():
    d = load()
    if d.empty:
        raise SystemExit("No manipulation-check answers in the database yet (run simulate.py first, "
                         "and make sure MANIPULATION_CHECK_ENABLED = True in config.py).")
    os.makedirs(OUT_DIR, exist_ok=True)
    d.drop(columns=["cell"]).to_csv(os.path.join(OUT_DIR, "expected_visibility.csv"), index=False)
    ok = d.dropna(subset=["expected_viewers"]).copy()
    ok["expected_viewers"] = ok["expected_viewers"].clip(lower=1)
    print(f"{len(d)} answers, {len(ok)} with a usable viewer number "
          f"({len(d) - len(ok)} unparsed).\n")

    # ---- summary table ----
    print(f"{'cell':<26}{'n':>5}{'median expected':>17}{'mean':>12}{'median told':>14}"
          f"{'median ratio':>14}{'felt (1-7)':>12}")
    for cell in CELLS:
        s = ok[ok["cell"] == cell]
        if s.empty:
            continue
        print(f"{LABELS[cell].replace(chr(10), ' / '):<26}{len(s):>5}{s['expected_viewers'].median():>17,.0f}"
              f"{s['expected_viewers'].mean():>12,.0f}{s['told_follower_count'].median():>14,.0f}"
              f"{s['ratio'].median():>14.2f}{s['felt_visibility'].mean():>12.2f}")
    print("\n'ratio' = expected viewers / the follower number the agent was told.")

    from scipy.stats import spearmanr
    rho = spearmanr(ok["told_follower_count"], ok["expected_viewers"]).correlation
    print(f"Spearman(told followers, expected viewers) = {rho:.3f}")

    # ---- figure ----
    rng = np.random.default_rng(0)
    fig, axes = plt.subplots(2, 2, figsize=(14, 10.5))

    # 1. expected viewers per cell
    ax = axes[0, 0]
    data = [ok.loc[ok["cell"] == c, "expected_viewers"].values for c in CELLS]
    bp = ax.boxplot(data, patch_artist=True, showfliers=False, widths=0.55)
    for patch, c in zip(bp["boxes"], CELLS):
        patch.set_facecolor(COLORS[c])
        patch.set_alpha(0.35)
    for med in bp["medians"]:
        med.set_color("black")
    for i, (c, vals) in enumerate(zip(CELLS, data), start=1):
        ax.scatter(i + rng.uniform(-0.18, 0.18, len(vals)), vals, s=9, alpha=0.45, color=COLORS[c], edgecolor="none")
        if len(vals):
            ax.text(i, 0.97, f"median {np.median(vals):,.0f}", transform=ax.get_xaxis_transform(),
                    ha="center", va="top", fontsize=9, fontweight="bold")
    ax.set_yscale("log")
    ax.set_xticks(range(1, 5))
    ax.set_xticklabels([LABELS[c] for c in CELLS], fontsize=9)
    ax.set_ylabel("expected viewers (log scale)")
    ax.set_title("1. How many people each agent expects to see its post")
    ax.grid(alpha=0.3, axis="y")

    # 2. dose-response
    ax = axes[0, 1]
    for told, col in (("LOW", "#4C72B0"), ("HIGH", "#E39B2D")):
        s = ok[ok["told"] == told]
        ax.scatter(s["told_follower_count"], s["expected_viewers"], s=14, alpha=0.5, color=col,
                   edgecolor="none", label=f"told {told}")
    x, y = np.log10(ok["told_follower_count"]), np.log10(ok["expected_viewers"])
    slope, intercept = np.polyfit(x, y, 1)
    xs = np.linspace(x.min(), x.max(), 50)
    ax.plot(10 ** xs, 10 ** (intercept + slope * xs), color="black", lw=1.8, label=f"fit (log-log slope {slope:.2f})")
    ax.plot(10 ** xs, 10 ** xs, color="#999", ls="--", lw=1, label="expected = told")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("follower number written in the prompt (told)")
    ax.set_ylabel("expected viewers (agent's answer)")
    ax.set_title(f"2. Dose-response: Spearman = {rho:.2f}")
    ax.legend(fontsize=8.5, loc="upper left")
    ax.grid(alpha=0.3)

    # 3. felt visibility
    ax = axes[1, 0]
    fdata = [ok.loc[ok["cell"] == c, "felt_visibility"].dropna().values for c in CELLS]
    bp = ax.boxplot(fdata, patch_artist=True, showfliers=False, widths=0.55)
    for patch, c in zip(bp["boxes"], CELLS):
        patch.set_facecolor(COLORS[c])
        patch.set_alpha(0.35)
    for med in bp["medians"]:
        med.set_color("black")
    for i, (c, vals) in enumerate(zip(CELLS, fdata), start=1):
        ax.scatter(i + rng.uniform(-0.18, 0.18, len(vals)), vals + rng.uniform(-0.12, 0.12, len(vals)),
                   s=9, alpha=0.4, color=COLORS[c], edgecolor="none")
        if len(vals):
            ax.text(i, 7.45, f"mean {np.mean(vals):.2f}", ha="center", fontsize=9)
    ax.set_ylim(0.5, 8)
    ax.set_xticks(range(1, 5))
    ax.set_xticklabels([LABELS[c] for c in CELLS], fontsize=9)
    ax.set_ylabel("felt visibility (1 = not at all, 7 = extremely)")
    ax.set_title("3. How visible and influential each agent feels")
    ax.grid(alpha=0.3, axis="y")

    # 4. by round
    ax = axes[1, 1]
    for told, col in (("LOW", "#4C72B0"), ("HIGH", "#E39B2D")):
        g = ok[ok["told"] == told].groupby("round_num")["expected_viewers"]
        ax.plot(g.median().index, g.median().values, "o-", color=col, lw=2, label=f"told {told} (median)")
        q1, q3 = g.quantile(0.25), g.quantile(0.75)
        ax.fill_between(q1.index, q1.values, q3.values, color=col, alpha=0.15)
    ax.set_yscale("log")
    ax.set_xlabel("round")
    ax.set_ylabel("expected viewers (log scale)")
    ax.set_xticks(sorted(ok["round_num"].unique()))
    ax.set_title("4. Does the belief fade or grow over rounds? (band = middle 50 %)")
    ax.legend(fontsize=9)
    ax.grid(alpha=0.3)

    fig.suptitle("Expected visibility: the belief manipulation check (agents' own answers after posting)", fontsize=13)
    plt.tight_layout(rect=(0, 0, 1, 0.97))
    path = os.path.join(OUT_DIR, "expected_visibility.png")
    plt.savefig(path, dpi=150)
    plt.close(fig)
    print(f"\nSaved {path}\nSaved {os.path.join(OUT_DIR, 'expected_visibility.csv')}")


if __name__ == "__main__":
    main()
