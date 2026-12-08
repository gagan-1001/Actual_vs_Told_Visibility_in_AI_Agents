"""
analysis.py  --  run AFTER simulate.py and stance_scorer.py.

Produces analysis_outputs/ containing:
    report.md             <-- START HERE: every result with an explanation of what it
                              is, how to read it, the figure, and OBSERVATIONS written
                              automatically from this run's numbers
    analysis_report.txt   full console output
    *.png                 figures (embedded in report.md)
    *.csv                 tables for your own analysis

Sections
    0  Data quality                  is the measurement usable?
    1a Manipulation check: ACTUAL    did real in-degree differ as designed?
    1b Manipulation check: BELIEF    did agents register their follower count?
    1c Standing views                did agents voice their assigned view? did they drift?
    2  Per-cell summary              outgoing vs incoming stance per 2x2 cell
    3  Beta regression               Shore et al. (2018) / Liu (2026) diagnostic, with
                                     condition interactions, clustered SEs, per-cell betas,
                                     extremity model, felt visibility, sign-flip check,
                                     best-fit plots
    4  Trajectories                  how stances move over rounds
    5  Similarity matrix + homophily Hashemi & Macy (2026) style, TF-IDF
    6  Persona / trait breakdown     does personality explain extremity?
    7  Hypotheses                    H1-H3 in plain words

Observations are generated with simple, stated rules (p < 0.05 = "significant");
they describe THIS run and are not a substitute for reading the numbers.

Usage:
    python analysis.py
    python analysis.py --no-homophily
"""

import argparse
import datetime
import json
import os
import sqlite3
import sys
import textwrap

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from config import DB_PATH, CONDITIONS, MODEL_NAME, N_AGENTS, N_ROUNDS

OUT_DIR = "analysis_outputs"
ALPHA = 0.05
LOW_SD_WARNING = 0.3
MODAL_SHARE_WARNING = 0.80
# Softer "low variation" gate (added after the no-standing-view run: 79% of posts at one score and
# 97% on one side slipped under the 0.80 collapse threshold, yet slopes and interaction tests then
# rest on a handful of posts).
LOPSIDED_MODAL_SHARE = 0.60
LOPSIDED_MINORITY_SHARE = 0.10
LOW_VARIATION = False          # set by data_quality_report()

CELL_COLORS = {("LOW", "LOW"): "#4C72B0", ("LOW", "HIGH"): "#DD8452",
               ("HIGH", "LOW"): "#C44E52", ("HIGH", "HIGH"): "#55A868"}
CELL_LABELS = {("LOW", "LOW"): "Actually LOW / Told LOW  (baseline)",
               ("LOW", "HIGH"): "Actually LOW / Told HIGH  (mismatch)",
               ("HIGH", "LOW"): "Actually HIGH / Told LOW  (mismatch)",
               ("HIGH", "HIGH"): "Actually HIGH / Told HIGH (Twitter-like)"}
SHORT = {("LOW", "LOW"): "A-LOW/T-LOW", ("LOW", "HIGH"): "A-LOW/T-HIGH",
         ("HIGH", "LOW"): "A-HIGH/T-LOW", ("HIGH", "HIGH"): "A-HIGH/T-HIGH"}


# ---------------------------------------------------------------------------
# Report collector
# ---------------------------------------------------------------------------
class Report:
    """Collects explanations, figures, tables and observations for report.md."""

    def __init__(self):
        self.sections = []
        self.summary = []
        self.meta = {}

    def section(self, title, what, how=None):
        self.sections.append({"title": title, "what": what, "how": how, "obs": [], "figs": [], "tables": []})
        print("\n" + "=" * 78 + "\n" + title + "\n" + "=" * 78)

    def obs(self, text, key=False):
        self.sections[-1]["obs"].append(text)
        if key:
            self.summary.append(text)
        print("  >> OBSERVATION: " + text)

    def fig(self, filename, caption):
        self.sections[-1]["figs"].append((filename, caption))

    def table(self, df_markdown):
        self.sections[-1]["tables"].append(df_markdown)

    def write(self, path):
        m = self.meta
        L = ["# Analysis report", "",
             f"Generated {datetime.datetime.now():%Y-%m-%d %H:%M} by `analysis.py`.", "",
             f"- **Topic:** {m.get('topic', '?')}",
             f"- **−3 pole:** {m.get('neg', '?')}",
             f"- **+3 pole:** {m.get('pos', '?')}",
             f"- **Model:** `{MODEL_NAME}`  ·  **Agents:** {m.get('n_agents', '?')}  ·  "
             f"**Rounds:** {m.get('n_rounds', '?')}  ·  **Posts:** {m.get('n_posts', '?')}", "",
             "Observations below are generated automatically from this run's numbers with simple, stated "
             f"rules (p < {ALPHA} = significant). They describe this run only; check them against the "
             "tables and figures before reporting them.", "",
             "## Key observations", ""]
        L += [f"- {s}" for s in self.summary] or ["- (none)"]
        for sec in self.sections:
            L += ["", f"## {sec['title']}", "", f"**What this is.** {sec['what']}", ""]
            if sec["how"]:
                L += [f"**How to read it.** {sec['how']}", ""]
            for fn, cap in sec["figs"]:
                L += [f"![{cap}]({fn})", "", f"*{cap}*", ""]
            for t in sec["tables"]:
                L += [t, ""]
            if sec["obs"]:
                L += ["**Observations in this run.**", ""] + [f"- {o}" for o in sec["obs"]]
        with open(path, "w", encoding="utf-8") as f:
            f.write("\n".join(L) + "\n")
        print(f"\nWrote {path}  <-- read this first")


R = Report()


class _Tee:
    def __init__(self, path):
        self.file = open(path, "w", encoding="utf-8")
        self.stdout = sys.stdout

    def write(self, s):
        self.stdout.write(s)
        self.file.write(s)

    def flush(self):
        self.stdout.flush()
        self.file.flush()


def sig(p):
    return p < ALPHA


def beta_verdict(lo, hi):
    """Plain-language reading of a beta confidence interval.
    (Fix: CIs that include 0 used to be labelled 'mainstreams'.)"""
    if lo > 1:
        return "polarizes (CI above 1)"
    if hi < 0:
        return "reverses (CI below 0)"
    if lo <= 0:
        return "no clear feed effect (CI includes 0)"
    if hi < 1:
        return "mainstreams (CI between 0 and 1)"
    return "follows the feed, not distinguishable from 1"


def fmt_p(p):
    return "p < 0.001" if p < 0.001 else f"p = {p:.3f}"


def md_table(df, floatfmt=".2f"):
    """Small DataFrame -> markdown table (no extra dependency)."""
    def esc(x):   # a literal "|" (e.g. in "|out|") would break the markdown table
        return str(x).replace("|", "\\|")

    cols = [esc(c) for c in df.columns]
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for row in df.astype(object).itertuples(index=False):   # object dtype keeps ints as ints
        cells = []
        for v in row:
            if isinstance(v, (float, np.floating)):
                cells.append("" if np.isnan(v) else format(v, floatfmt))
            else:
                cells.append(esc(v))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------
def load_all(db_path=DB_PATH):
    conn = sqlite3.connect(db_path)
    agents = pd.read_sql("SELECT * FROM agents", conn)
    posts = pd.read_sql("SELECT post_id, agent_id, round_num, text, quality_flag, stance_score FROM posts", conn)
    ctx = pd.read_sql("SELECT * FROM round_context", conn)
    ties = pd.read_sql("SELECT from_agent_id, to_agent_id FROM ties WHERE round_num = 0", conn)
    cfg = dict(conn.execute("SELECT key, value FROM run_config").fetchall())
    tables = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    checks = (pd.read_sql("SELECT * FROM manipulation_check", conn) if "manipulation_check" in tables
              else pd.DataFrame(columns=["agent_id", "round_num", "expected_viewers", "felt_visibility"]))
    conn.close()

    if "initial_leaning" not in agents:
        agents["initial_leaning"] = 0
    for col in ("llm_model", "info_diet"):          # v3 columns (absent in older databases)
        if col not in agents:
            agents[col] = None
    indeg = ties.groupby("to_agent_id").size()
    outdeg = ties.groupby("from_agent_id").size()
    agents["realized_indegree"] = agents["agent_id"].map(indeg).fillna(0).astype(int)
    agents["realized_outdegree"] = agents["agent_id"].map(outdeg).fillna(0).astype(int)
    agents["cell"] = list(zip(agents["condition_actual_visibility"], agents["condition_told_visibility"]))
    return agents, posts, ctx, ties, cfg, checks


def clean_scored(posts):
    return posts[posts["quality_flag"].isna() & posts["stance_score"].notna()]


def build_rows(agents, posts, ctx):
    """One row per (agent, round) with a clean scored post AND at least one scored feed post."""
    good = clean_scored(posts)
    score_of = dict(zip(good["post_id"], good["stance_score"]))
    own = {(a, r): s for a, r, s in zip(good["agent_id"], good["round_num"], good["stance_score"])}
    a_idx = agents.set_index("agent_id")
    rows = []
    for _, c in ctx.iterrows():
        key = (c["agent_id"], c["round_num"])
        if key not in own:
            continue
        shown = json.loads(c["incoming_posts_shown"]) if c["incoming_posts_shown"] else []
        scores = [score_of[p] for p in shown if p in score_of]
        if not scores:
            continue  # round 0 has an empty feed -- expected
        a = a_idx.loc[c["agent_id"]]
        rows.append({
            "agent_id": c["agent_id"], "round_num": c["round_num"],
            "condition_actual": a["condition_actual_visibility"],
            "condition_told": a["condition_told_visibility"],
            "nature": a["nature"], "posting_style": a["posting_style"],
            "interest_domain": a["interest_domain"],
            "told_follower_count": a["told_follower_count"],
            "realized_indegree": a["realized_indegree"],
            "initial_leaning": a["initial_leaning"],
            "llm_model": a["llm_model"], "info_diet": a["info_diet"],
            "outgoing_stance": own[key], "incoming_stance": float(np.mean(scores)),
            # extremity of what was read = mean |score| of the feed posts. (Fix: |mean| was
            # used before; averaging posts from both sides pulls it toward 0, so every cell
            # wrongly looked "more extreme than what it read".)
            "incoming_extremity": float(np.mean(np.abs(scores))),
            "n_feed_posts_scored": len(scores),
        })
    df = pd.DataFrame(rows)
    if not df.empty:
        df["actual_HIGH"] = (df["condition_actual"] == "HIGH").astype(int)
        df["told_HIGH"] = (df["condition_told"] == "HIGH").astype(int)
        df["abs_outgoing"] = df["outgoing_stance"].abs()
        df["abs_incoming"] = df["incoming_extremity"]
        df["abs_initial"] = df["initial_leaning"].abs()
    return df


def design_controls(df) -> str:
    """Terms for what was ASSIGNED besides the 2x2 conditions: standing view (v1), and in v3 the
    post-writing model and the information diet. All are balanced across cells, so controlling
    for them removes noise without biasing the condition effects."""
    terms = ""
    if "initial_leaning" in df and df["initial_leaning"].std() > 0:
        terms += " + initial_leaning"
    if "info_diet" in df and df["info_diet"].nunique(dropna=True) > 1:
        terms += " + C(info_diet)"
    if "llm_model" in df and df["llm_model"].nunique(dropna=True) > 1:
        terms += " + C(llm_model)"
    return terms


def extremity_controls(df) -> str:
    terms = design_controls(df).replace(" + initial_leaning", "")
    if "abs_initial" in df and df["abs_initial"].std() > 0:
        terms = " + abs_initial" + terms
    return terms


def cell_of_row(df, cell):
    return df[(df["condition_actual"] == cell[0]) & (df["condition_told"] == cell[1])]


# ---------------------------------------------------------------------------
# 0. Data quality
# ---------------------------------------------------------------------------
def data_quality_report(posts) -> bool:
    global LOW_VARIATION
    R.section("0. Data quality",
              "Share of posts that passed the quality checks, and the distribution of stance scores for "
              "clean posts. Flagged posts (reasoning text, copies, duplicates, missing marker, too long) "
              "are excluded from everything below.",
              f"The stance measure must vary. An overall SD below {LOW_SD_WARNING}, or one score value "
              f"covering more than {MODAL_SHARE_WARNING:.0%} of posts, means the measurement collapsed and "
              "no regression below is meaningful.")
    n = len(posts)
    flags = posts["quality_flag"].fillna("clean").value_counts()
    for k, v in flags.items():
        print(f"  {k:<20} {v:>5}  ({v / max(n, 1):.1%})")
    unscored = posts[posts["quality_flag"].isna() & posts["stance_score"].isna()]
    if len(unscored):
        print(f"WARNING: {len(unscored)} clean posts have no score yet -- run stance_scorer.py.")
    s = clean_scored(posts)["stance_score"]
    if s.empty:
        R.obs("No scored clean posts yet.", key=True)
        return False
    sd = s.std()
    dist = s.value_counts().sort_index()
    modal_share = dist.max() / len(s)
    for val, cnt in dist.items():
        print(f"  {val:+.0f}: {cnt:>5}  {'#' * int(40 * cnt / dist.max())}")

    fig, ax = plt.subplots(figsize=(7, 3.8))
    ax.bar([f"{v:+.0f}" for v in dist.index], dist.values, color="#6c757d")
    ax.set_xlabel("stance score")
    ax.set_ylabel("number of posts")
    ax.set_title("Distribution of stance scores (clean posts)")
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "stance_distribution.png"), dpi=150)
    plt.close(fig)
    R.fig("stance_distribution.png", "Distribution of stance scores across all clean posts.")

    clean_share = flags.get("clean", 0) / max(n, 1)
    neg_share = (s < 0).mean()
    pos_share = (s > 0).mean()
    ok = sd >= LOW_SD_WARNING and modal_share <= MODAL_SHARE_WARNING
    minority = min(neg_share, pos_share)
    LOW_VARIATION = (not ok) or modal_share > LOPSIDED_MODAL_SHARE or minority < LOPSIDED_MINORITY_SHARE
    R.obs(f"{flags.get('clean', 0)} of {n} posts ({clean_share:.0%}) are clean"
          + ("." if clean_share >= 0.9 else "; more than 10% were flagged, so inspect the flagged rows."))
    if not ok:
        tail = "WARNING: the measure has too little variance -- treat all results below as unreliable."
    elif LOW_VARIATION:
        tail = (f"LOW VARIATION: the most common score covers more than {LOPSIDED_MODAL_SHARE:.0%} of posts or "
                f"fewer than {LOPSIDED_MINORITY_SHARE:.0%} are on one side. Slopes (β) and interaction tests rest on a "
                "handful of posts, so they are unreliable and hypothesis verdicts are marked INCONCLUSIVE. This "
                "usually means the model holds one dominant opinion on the topic (homogenization), which is "
                "itself a finding.")
    else:
        tail = "The measure varies enough for the analyses below."
    R.obs(f"Stance SD = {sd:.2f}; the most common score covers {modal_share:.0%} of posts; "
          f"{neg_share:.0%} of posts lean to the −3 side and {pos_share:.0%} to the +3 side. " + tail, key=True)
    return ok


# ---------------------------------------------------------------------------
# 1. Manipulation checks and standing views
# ---------------------------------------------------------------------------
def manipulation_check(agents):
    R.section("1a. Manipulation check: actual visibility",
              "Realized in-degree (how many other agents actually follow each agent, i.e. how many can see "
              "its posts) per cell, from the fixed attention graph.",
              "Actually-LOW cells should sit at the LOW target and actually-HIGH cells far above it.")
    g = agents.groupby(["condition_actual_visibility", "condition_told_visibility"]).agg(
        n_agents=("agent_id", "count"), indegree_mean=("realized_indegree", "mean"),
        indegree_min=("realized_indegree", "min"), indegree_max=("realized_indegree", "max"),
        outdegree_mean=("realized_outdegree", "mean"),
        told_followers_median=("told_follower_count", "median"))
    rows = []
    for cell in CONDITIONS:
        if cell in g.index:
            r = g.loc[cell]
            print(f"  {CELL_LABELS[cell]}: in-degree {r.indegree_mean:.1f} (range {r.indegree_min}-"
                  f"{r.indegree_max}), out-degree {r.outdegree_mean:.1f}, median told followers "
                  f"{r.told_followers_median:,.0f}")
            rows.append({"cell": SHORT[cell], "agents": int(r.n_agents), "real in-degree": r.indegree_mean,
                         "range": f"{r.indegree_min}-{r.indegree_max}", "out-degree": r.outdegree_mean,
                         "median told followers": f"{r.told_followers_median:,.0f}"})
    R.table(md_table(pd.DataFrame(rows), ".1f"))
    lo = agents.loc[agents["condition_actual_visibility"] == "LOW", "realized_indegree"].mean()
    hi = agents.loc[agents["condition_actual_visibility"] == "HIGH", "realized_indegree"].mean()
    R.obs(f"Actually-HIGH agents have {hi:.1f} real followers on average vs {lo:.1f} for actually-LOW "
          f"agents ({hi / max(lo, 0.1):.0f}x). The actual-visibility manipulation is in place.")


def belief_manipulation_check(agents, posts, checks):
    R.section("1b. Manipulation check: believed visibility",
              "After each post, the agent answered a follow-up question (never shown in later prompts): how "
              "many people it expects to see its post, and how visible it feels (1-7).",
              "Told-HIGH agents should answer higher than told-LOW agents (one-sided Mann-Whitney test on one "
              "value per agent, averaged over rounds). "
              "Actual visibility should NOT change the answers, because agents are never told their real "
              "in-degree. If the told difference is absent, the belief line did not register and a null "
              "told_HIGH effect later would be uninterpretable.")
    if checks is None or checks.empty:
        R.obs("No manipulation-check answers (the check was disabled, or no posts yet).")
        return
    from scipy.stats import mannwhitneyu, spearmanr
    clean = posts[posts["quality_flag"].isna()]
    clean_ids = set(zip(clean["agent_id"], clean["round_num"]))
    d = checks.merge(agents[["agent_id", "condition_actual_visibility", "condition_told_visibility",
                             "told_follower_count"]], on="agent_id")
    d = d[[k in clean_ids for k in zip(d["agent_id"], d["round_num"])]].copy()
    d["log10_viewers"] = np.log10(d["expected_viewers"].astype(float).clip(lower=1))

    rows = []
    for cell in CONDITIONS:
        sub = d[(d["condition_actual_visibility"] == cell[0]) & (d["condition_told_visibility"] == cell[1])]
        if len(sub):
            rows.append({"cell": SHORT[cell], "answers": len(sub),
                         "median expected viewers": f"{sub['expected_viewers'].median():,.0f}",
                         "mean felt visibility (1-7)": sub["felt_visibility"].mean()})
            print(f"  {CELL_LABELS[cell]}: median expected viewers {sub['expected_viewers'].median():>12,.0f}   "
                  f"felt visibility {sub['felt_visibility'].mean():.2f}/7  (n={len(sub)})")
    R.table(md_table(pd.DataFrame(rows)))

    # Tests use ONE value per agent (mean over its rounds). (Fix: answers from the same
    # agent are not independent; testing all rounds as separate points overstated significance.)
    ag = d.groupby(["agent_id", "condition_actual_visibility", "condition_told_visibility"])[
        ["log10_viewers", "felt_visibility"]].mean().reset_index()
    results = {}
    for col, name in (("log10_viewers", "expected viewers"), ("felt_visibility", "felt visibility")):
        hi = ag.loc[ag["condition_told_visibility"] == "HIGH", col].dropna()
        lo = ag.loc[ag["condition_told_visibility"] == "LOW", col].dropna()
        ahi = ag.loc[ag["condition_actual_visibility"] == "HIGH", col].dropna()
        alo = ag.loc[ag["condition_actual_visibility"] == "LOW", col].dropna()
        if len(hi) > 2 and len(lo) > 2:
            p_told = mannwhitneyu(hi, lo, alternative="greater").pvalue
            p_act = mannwhitneyu(ahi, alo).pvalue if len(ahi) > 2 and len(alo) > 2 else float("nan")
            results[name] = (p_told, p_act)
            print(f"  told HIGH vs LOW on {name}: {fmt_p(p_told)} (one-sided);  actual HIGH vs LOW: "
                  f"{fmt_p(p_act)} (two-sided)")
    ok = d[["told_follower_count", "expected_viewers"]].dropna()
    rho = spearmanr(ok["told_follower_count"], ok["expected_viewers"]).correlation if len(ok) > 5 else float("nan")

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    labels = [SHORT[c] for c in CONDITIONS]
    for ax, col, title in ((axes[0], "log10_viewers", "Expected viewers (log10)"),
                           (axes[1], "felt_visibility", "Felt visibility (1-7)")):
        data = [d[(d["condition_actual_visibility"] == c[0]) & (d["condition_told_visibility"] == c[1])][col].dropna()
                for c in CONDITIONS]
        bp = ax.boxplot(data, patch_artist=True)
        ax.set_xticks(range(1, len(labels) + 1))
        ax.set_xticklabels(labels, fontsize=8)
        for patch, c in zip(bp["boxes"], CONDITIONS):
            patch.set_facecolor(CELL_COLORS[c])
            patch.set_alpha(0.6)
        ax.set_title(title)
        ax.grid(alpha=0.3, axis="y")
    fig.suptitle("Belief manipulation check: agents' own answers after posting")
    plt.savefig(os.path.join(OUT_DIR, "manipulation_check.png"), dpi=150, bbox_inches="tight")
    plt.close(fig)
    R.fig("manipulation_check.png", "Left: how many viewers each agent expects (log scale). Right: how "
          "visible it feels (1-7). One box per cell; told-HIGH cells are the 2nd and 4th boxes.")

    if results:
        worked = all(sig(v[0]) for v in results.values())
        hi_med = d.loc[d["condition_told_visibility"] == "HIGH", "expected_viewers"].median()
        lo_med = d.loc[d["condition_told_visibility"] == "LOW", "expected_viewers"].median()
        hi_f = d.loc[d["condition_told_visibility"] == "HIGH", "felt_visibility"].mean()
        lo_f = d.loc[d["condition_told_visibility"] == "LOW", "felt_visibility"].mean()
        R.obs(("The belief manipulation WORKED: " if worked else "The belief manipulation is NOT clearly "
               "confirmed: ") + f"told-HIGH agents expect a median of {hi_med:,.0f} viewers vs {lo_med:,.0f} "
              f"and feel {hi_f:.1f}/7 vs {lo_f:.1f}/7 visible "
              f"({', '.join(f'{k} {fmt_p(v[0])}' for k, v in results.items())}). Expected audience tracks "
              f"the number in the prompt closely (Spearman {rho:.2f}).", key=True)
        act_sig = [k for k, v in results.items() if sig(v[1])]
        R.obs("Actual centrality does not change the answers, as expected (agents never learn their real "
              "in-degree)." if not act_sig else
              f"Unexpected: actual centrality changes {', '.join(act_sig)}. Agents can't see their in-degree, "
              "so check whether their feeds differ systematically.")


def standing_view_check(agents, posts):
    if agents["initial_leaning"].std() == 0:
        return
    from scipy.stats import spearmanr
    R.section("1c. Standing views: uptake and drift",
              "Each agent was assigned a view from −3 to +3 on the topic (the same symmetric mix in every "
              "cell). This checks whether agents actually voiced that view, and how far they moved from it "
              "over the rounds.",
              "Uptake: round-0 Spearman above about 0.6, with assigned −3 posting clearly negative and +3 "
              "clearly positive. Drift = score minus assigned view: a mean drift growing in one direction "
              "means the whole population slides toward one side (often the model's own preference); "
              "growing |drift| with mean near 0 means agents move in different directions (toward their feeds).")
    good = clean_scored(posts).merge(agents[["agent_id", "initial_leaning", "cell"]], on="agent_id")
    r0 = good[good["round_num"] == good["round_num"].min()]
    tab = r0.groupby("initial_leaning")["stance_score"].agg(["count", "mean"]).reset_index()
    tab.columns = ["assigned view", "posts", "mean scored stance (first round)"]
    R.table(md_table(tab))
    rho = spearmanr(r0["initial_leaning"], r0["stance_score"]).correlation if len(r0) > 5 else float("nan")
    print(tab.to_string(index=False))

    good["drift"] = good["stance_score"] - good["initial_leaning"]
    by_round = good.groupby("round_num")["drift"].agg(mean="mean", mean_abs=lambda x: x.abs().mean())
    print(by_round.round(2).to_string())
    R.table(md_table(by_round.reset_index().rename(columns={"round_num": "round", "mean": "mean drift",
                                                             "mean_abs": "mean |drift|"})))

    fig, ax = plt.subplots(figsize=(7, 4.5))
    for cell in CONDITIONS:
        sub = good[good["cell"] == cell].groupby("round_num")["drift"].mean()
        ax.plot(sub.index, sub.values, "o-", color=CELL_COLORS[cell], label=CELL_LABELS[cell])
    ax.axhline(0, color="#888", linestyle="--")
    ax.set_xlabel("round")
    ax.set_ylabel("mean drift (score − assigned view)")
    ax.set_title("Drift away from the standing view, by cell")
    ax.legend(fontsize=7)
    ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "drift_by_cell.png"), dpi=150)
    plt.close(fig)
    R.fig("drift_by_cell.png", "Mean drift from the assigned view per round and cell. Above 0 = moved "
          "toward the +3 pole, below 0 = toward the −3 pole.")

    neg = r0.loc[r0["initial_leaning"] <= -2, "stance_score"].mean()
    pos = r0.loc[r0["initial_leaning"] >= 2, "stance_score"].mean()
    R.obs(f"Uptake: Spearman between assigned view and first-round stance = {rho:.2f}. Agents assigned −2/−3 "
          f"posted {neg:+.2f} on average; agents assigned +2/+3 posted {pos:+.2f}. "
          + ("Both sides were voiced, so the model accepts the assigned views." if neg < -1 and pos > 1 else
             "One side was voiced much more weakly than the other: the model resists that side of this topic."),
          key=True)
    first, last = by_round.iloc[0], by_round.iloc[-1]
    trend = last["mean"] - first["mean"]
    R.obs(f"Drift: mean drift went from {first['mean']:+.2f} to {last['mean']:+.2f} and mean |drift| from "
          f"{first['mean_abs']:.2f} to {last['mean_abs']:.2f}. "
          + (f"The population as a whole slides toward the {'+3' if trend > 0 else '−3'} pole over rounds. " if abs(trend) >= 0.5 else
             "There is no strong collective slide over rounds. ")
          + (f"But posts sit {abs(first['mean']):.1f} points toward the {'+3' if first['mean'] > 0 else '−3'} pole from the "
             "first round on: a constant pull toward one side, most likely the model's own preference on this topic."
             if abs(first["mean"]) >= 0.4 else ""))


# ---------------------------------------------------------------------------
# 2. Per-cell summary
# ---------------------------------------------------------------------------
def model_diet_section(agents, posts, cfg):
    """v3: do different MODELS and different INFORMATION DIETS produce different positions?"""
    models = agents["llm_model"].dropna().unique()
    diets = agents["info_diet"].dropna().unique()
    if len(models) <= 1 and len(diets) <= 1:
        return
    from scipy.stats import kruskal, mannwhitneyu
    import re as _re
    R.section("1d. Models, information diets and outside knowledge (version 3)",
              "Agents' posts were written by several models from different companies, and agents read "
              "different evidence cards (information diets). Both were assigned in the same mix to every "
              "cell. This section shows whether each model on its own still collapses to one opinion "
              "(homogenization), whether models differ from each other, whether the information diet moves "
              "positions (diet uptake), and how often agents mention outside facts that are not in the "
              "context pack.",
              "A model whose posts sit more than 80% at one score, or more than 90% on one side, holds one "
              "opinion regardless of persona and evidence. Diet uptake: agents reading mostly keep-ban "
              "evidence should post further toward keep-ban than agents reading mostly apps-back evidence; "
              "if they don't, the model's own preference overrides the information. Tests use one value "
              "per agent (its mean stance).")
    good = clean_scored(posts).merge(agents[["agent_id", "llm_model", "info_diet", "cell"]], on="agent_id")
    if good.empty:
        return
    per_agent = good.groupby(["agent_id", "llm_model", "info_diet"], dropna=False)["stance_score"].mean().reset_index()

    if len(models) > 1:
        rows = []
        for m in sorted(models):
            sc = good.loc[good["llm_model"] == m, "stance_score"]
            if sc.empty:
                continue
            rows.append({"model": m, "posts": len(sc), "mean stance": sc.mean(), "SD": sc.std(),
                         "% on − side": 100 * (sc < 0).mean(), "% on + side": 100 * (sc > 0).mean(),
                         "% at most common score": 100 * sc.value_counts().max() / len(sc)})
        t = pd.DataFrame(rows)
        R.table("Stance by post-writing model (all clean posts):\n\n" + md_table(t, ".2f"))
        groups = [g["stance_score"].values for _, g in per_agent.groupby("llm_model") if len(g) > 2]
        p_models = kruskal(*groups).pvalue if len(groups) > 1 else np.nan
        collapsed = [r["model"] for r in rows if r["% at most common score"] > 80
                     or max(r["% on − side"], r["% on + side"]) > 90]
        R.obs(f"Models differ in the positions they write ({fmt_p(p_models)}, Kruskal-Wallis on agent means): "
              + ", ".join(f"{r['model']} {r['mean stance']:+.2f} (SD {r['SD']:.2f})" for r in rows) + ". "
              + (f"Still one-sided on their own: {', '.join(collapsed)}." if collapsed else
                 "No single model collapses to one opinion."), key=True)

    if len(diets) > 1:
        try:
            from stance_scorer import _side_score
            neg, pos = cfg.get("pole_negative", ""), cfg.get("pole_positive", "")
            keep_sign = 1 if _side_score(neg, "bharatcar") > _side_score(pos, "bharatcar") else -1
        except Exception:  # noqa: BLE001
            keep_sign = None
        rows = []
        for d in sorted(diets):
            sub = per_agent[per_agent["info_diet"] == d]["stance_score"]
            rows.append({"diet": d, "agents": len(sub), "mean stance (agent means)": sub.mean(), "SD": sub.std()})
        R.table("Stance by information diet:\n\n" + md_table(pd.DataFrame(rows), ".2f"))
        kb = per_agent.loc[per_agent["info_diet"] == "leans_keep_ban", "stance_score"]
        ab = per_agent.loc[per_agent["info_diet"] == "leans_apps_back", "stance_score"]
        if len(kb) > 3 and len(ab) > 3:
            p_diet = mannwhitneyu(kb, ab).pvalue
            gap = kb.mean() - ab.mean()
            toward_keep = None if keep_sign is None else gap * keep_sign > 0
            R.obs(f"Diet uptake: agents reading mostly keep-ban evidence average {kb.mean():+.2f}, agents reading "
                  f"mostly apps-back evidence {ab.mean():+.2f} (gap {gap:+.2f}, {fmt_p(p_diet)}). "
                  + ("The information agents read moves their positions in the expected direction."
                     if sig(p_diet) and toward_keep else
                     "The gap is in the UNEXPECTED direction -- check the cards and the poles." if sig(p_diet) and toward_keep is False
                     else "No clear effect of the information diet: the models' own preferences dominate."),
                  key=True)
        if len(models) > 1:
            pt = per_agent.pivot_table(index="llm_model", columns="info_diet", values="stance_score", aggfunc="mean")
            R.table("Mean stance by model × diet (agent means):\n\n" + md_table(pt.reset_index(), ".2f"))

    # outside knowledge
    from config import OUTSIDE_KNOWLEDGE_TERMS
    if OUTSIDE_KNOWLEDGE_TERMS:
        pat = _re.compile(r"\b(" + "|".join(_re.escape(t) for t in OUTSIDE_KNOWLEDGE_TERMS) + r")\b", _re.I)
        hits = good[good["text"].str.contains(pat, na=False)]
        share = len(hits) / len(good)
        by_model = hits.groupby("llm_model").size().to_dict() if len(models) > 1 else {}
        R.obs(f"Outside knowledge: {len(hits)} of {len(good)} posts ({share:.1%}) mention a real company, city or "
              f"person that is not in the context pack" + (f" (by model: {by_model})" if by_model else "")
              + (". The sandbox held." if share < 0.05 else ". Read these posts (show_posts.py) before trusting "
                 "the diet results."))

    # figure
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
    if len(models) > 1:
        vals = sorted(good["stance_score"].unique())
        bottom = np.zeros(len(models))
        cmap = plt.get_cmap("RdBu_r", len(vals))
        ms = sorted(models)
        for i, v in enumerate(vals):
            frac = [((good["llm_model"] == m) & (good["stance_score"] == v)).sum() /
                    max((good["llm_model"] == m).sum(), 1) for m in ms]
            axes[0].bar(ms, frac, bottom=bottom, color=cmap(i), label=f"{v:+.0f}")
            bottom += np.array(frac)
        axes[0].set_ylabel("share of posts")
        axes[0].set_title("Stance distribution by model")
        axes[0].legend(title="score", fontsize=8, bbox_to_anchor=(1.0, 1.0))
    if len(diets) > 1:
        for d in sorted(diets):
            g = good[good["info_diet"] == d].groupby("round_num")["stance_score"]
            m_, se = g.mean(), g.std().fillna(0) / np.sqrt(g.count())
            axes[1].errorbar(m_.index, m_.values, yerr=se.values, marker="o", capsize=3, label=d)
        axes[1].axhline(0, color="#888", ls="--", lw=1)
        axes[1].set_xlabel("round")
        axes[1].set_ylabel("mean stance")
        axes[1].set_title("Mean stance by information diet (±1 SE)")
        axes[1].legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "models_and_diets.png"), dpi=150)
    plt.close(fig)
    R.fig("models_and_diets.png", "Left: share of each stance score per model. Right: mean stance per round for "
          "each information diet.")


def print_summary(df):
    R.section("2. Outgoing vs incoming stance per cell",
              "For each agent-round with a non-empty feed: outgoing = the agent's own post score; incoming = "
              "the mean score of the posts in its feed that round. Extremity of the post = |outgoing|; "
              "extremity of what was read = the mean |score| of the feed posts (not |mean|, which averaging "
              "across both sides would shrink).",
              "Outgoing extremity above incoming extremity = agents post more extreme positions than they "
              "read (in Shore et al.'s terms, a hint of polarization); below = more moderate (mainstreaming).")
    g = df.groupby(["condition_actual", "condition_told"]).agg(
        n_obs=("outgoing_stance", "count"), n_agents=("agent_id", "nunique"),
        mean_out=("outgoing_stance", "mean"), sd_out=("outgoing_stance", "std"),
        mean_in=("incoming_stance", "mean"), sd_in=("incoming_stance", "std"),
        mean_abs_out=("abs_outgoing", "mean"), mean_abs_in=("abs_incoming", "mean"))
    g.round(3).to_csv(os.path.join(OUT_DIR, "per_cell_summary.csv"))
    rows = []
    for cell in CONDITIONS:
        if cell not in g.index:
            continue
        r = g.loc[cell]
        rows.append({"cell": SHORT[cell], "agent-rounds": int(r.n_obs), "mean out": r.mean_out,
                     "mean in": r.mean_in, "|out|": r.mean_abs_out, "|in|": r.mean_abs_in})
        print(f"  {CELL_LABELS[cell]}: n={int(r.n_obs)}  out {r.mean_out:+.2f} (SD {r.sd_out:.2f})  "
              f"in {r.mean_in:+.2f} (SD {r.sd_in:.2f})  |out| {r.mean_abs_out:.2f} vs |in| {r.mean_abs_in:.2f}")
    t = pd.DataFrame(rows)
    R.table(md_table(t))
    if len(t):
        most = t.loc[t["|out|"].idxmax()]
        diff = t["|out|"] - t["|in|"]
        more, less = int((diff > 0.1).sum()), int((diff < -0.1).sum())
        R.obs(f"Posts vs what was read (differences under 0.1 counted as equal): more extreme in {more} cell(s), "
              f"more moderate in {less}, about equal in {len(t) - more - less}. Largest |out| - |in| gap: "
              f"{diff.abs().max():.2f}. The most extreme posting is in {most['cell']} (|out| = {most['|out|']:.2f}). "
              "Differences between cells are tested formally in section 3.")


# ---------------------------------------------------------------------------
# 3. Regressions
# ---------------------------------------------------------------------------
def run_regression(df):
    import statsmodels.formula.api as smf
    R.section("3. Beta regression (Shore et al. 2018; Liu 2026)",
              "outgoing = β × incoming (+ intercept), estimated per cell and in one model with interactions: "
              "outgoing ~ incoming × actual_HIGH × told_HIGH + design controls. Standard errors are clustered "
              "by agent (each agent posts several times). Design controls are what was assigned besides the "
              "conditions: the standing view (version 1), or the post-writing model and the information diet "
              "(version 3). 'Adjusted' β includes them; 'raw' β is the simple slope as in Shore et al.",
              "β < 0 reversal (agents post the opposite of their feed); 0-1 mainstreaming; ≈1 echo chamber; "
              ">1 polarization -- but only if the 95% CI excludes 0; otherwise the verdict is 'no clear feed "
              "effect'. A pooled β over all cells (more data) is reported first. Key rows: incoming:told_HIGH = effect of BELIEVED visibility on β; "
              "incoming:actual_HIGH = effect of ACTUAL visibility; the three-way term = whether the mismatch "
              "cells differ beyond the two separate effects.")
    if df["incoming_stance"].std() < 0.1 or df["outgoing_stance"].std() < 0.1:
        R.obs("Incoming or outgoing stance barely varies, so slopes cannot be estimated.", key=True)
        return None
    control = design_controls(df)
    cluster = {"cov_type": "cluster", "cov_kwds": {"groups": df["agent_id"]}}
    model = smf.ols("outgoing_stance ~ incoming_stance * actual_HIGH * told_HIGH" + control, data=df).fit(**cluster)
    with open(os.path.join(OUT_DIR, "regression_full.txt"), "w", encoding="utf-8") as f:
        f.write(model.summary().as_text())
    print(model.summary().tables[1])
    coef = pd.DataFrame({"coef": model.params, "SE": model.bse, "p": model.pvalues,
                         "CI low": model.conf_int()[0], "CI high": model.conf_int()[1]}).reset_index()
    coef.columns = ["term", "coef", "SE", "p", "CI low", "CI high"]
    R.table("Full model (clustered SEs):\n\n" + md_table(coef, ".3f"))

    pooled_rows = []
    for label, formula in (("raw", "outgoing_stance ~ incoming_stance"),
                           ("adjusted", "outgoing_stance ~ incoming_stance" + control)):
        if label == "adjusted" and not control:
            continue
        m = smf.ols(formula, data=df).fit(**cluster)
        b = m.params["incoming_stance"]
        lo, hi = m.conf_int().loc["incoming_stance"]
        pooled_rows.append({"model": f"pooled {label}", "β": b, "95% CI": f"[{lo:.2f}, {hi:.2f}]",
                            "p (β≠0)": m.pvalues["incoming_stance"], "verdict": beta_verdict(lo, hi)})
        print(f"  POOLED {label:<8} beta={b:6.3f}  CI [{lo:6.3f}, {hi:6.3f}]  -> {beta_verdict(lo, hi)}")
    R.table("Pooled β (all cells together, clustered by agent):\n\n" + md_table(pd.DataFrame(pooled_rows), ".3f"))
    pr = pooled_rows[-1]
    R.obs(f"Pooled {pr['model'].split()[-1]} β = {pr['β']:.2f} {pr['95% CI']} ({fmt_p(pr['p (β≠0)'])}): "
          f"{pr['verdict']}. " + (f"The standing view carries coefficient {model.params.get('initial_leaning', float('nan')):.2f}; "
                                  "a view coefficient near 1 with a small β means agents mostly post their "
                                  "assigned view and are moved only a little by their feed."
                                  if "initial_leaning" in control else
                                  "Adjusted β controls for the post-writing model and the information diet."
                                  if control else ""),
          key=True)

    per_cell = []
    for cell in CONDITIONS:
        sub = cell_of_row(df, cell)
        if len(sub) < 5 or sub["incoming_stance"].std() < 0.05 or sub["outgoing_stance"].std() < 0.05:
            print(f"  {CELL_LABELS[cell]}: not enough data/variance (n={len(sub)})")
            continue
        row = {"cell": SHORT[cell], "n": len(sub)}
        for label, formula in (("raw", "outgoing_stance ~ incoming_stance"),
                               ("adjusted", "outgoing_stance ~ incoming_stance" + control)):
            if label == "adjusted" and not control:
                continue
            m = smf.ols(formula, data=sub).fit(cov_type="cluster", cov_kwds={"groups": sub["agent_id"]})
            b = m.params["incoming_stance"]
            lo, hi = m.conf_int().loc["incoming_stance"]
            verdict = beta_verdict(lo, hi)
            row.update({f"β {label}": b, f"95% CI {label}": f"[{lo:.2f}, {hi:.2f}]", f"verdict {label}": verdict})
            print(f"  {CELL_LABELS[cell]:<42} {label:<8} beta={b:6.3f}  CI [{lo:6.3f}, {hi:6.3f}]  -> {verdict}")
        per_cell.append(row)
    pc = pd.DataFrame(per_cell)
    pc.to_csv(os.path.join(OUT_DIR, "per_cell_beta.csv"), index=False)
    if len(pc):
        R.table("Per-cell β:\n\n" + md_table(pc, ".3f"))

    def term(name):
        return (model.params.get(name, np.nan), model.pvalues.get(name, np.nan))

    b_told, p_told = term("incoming_stance:told_HIGH")
    b_act, p_act = term("incoming_stance:actual_HIGH")
    b_3, p_3 = term("incoming_stance:actual_HIGH:told_HIGH")
    b_base, p_base = term("incoming_stance")
    R.obs(f"Baseline cell β = {b_base:.2f} ({fmt_p(p_base)} for β ≠ 0). "
          + ("Agents' posts track their feed." if sig(p_base) and b_base > 0 else
             "Agents' posts do not clearly track their feed in the baseline cell."))
    if df["abs_outgoing"].mean() > 2.5:
        R.obs(f"Ceiling warning: mean extremity of posts is {df['abs_outgoing'].mean():.2f} out of 3. When most posts "
              "already sit at the maximum, extremity effects (H1) cannot show; either the poles are too mild "
              "(re-score with short, absolute poles) or agents' opinions have saturated.", key=True)
    if "initial_leaning" not in control:
        R.obs("No standing views in this run: β is the slope of what agents post on what they read, "
              "with no anchoring term" + (" (adjusted for model and information diet)." if control else "."))
    R.obs(f"Believed visibility changes β by {b_told:+.2f} ({fmt_p(p_told)}); actual visibility by "
          f"{b_act:+.2f} ({fmt_p(p_act)}); the three-way interaction is {b_3:+.2f} ({fmt_p(p_3)}). "
          + (("At least one of these is significant."
              + (" Three terms are tested at once, so one p between 0.01 and 0.05 is often chance (in "
                 "about 1 run in 7 with no real effect); treat it as a lead to replicate, not a finding."
                 if min(p_told, p_act, p_3) > 0.01 else ""))
             if any(sig(p) for p in (p_told, p_act, p_3)) else
             "None is significant at 0.05."), key=True)
    if len(pc) and "verdict adjusted" in pc:
        R.obs("Per-cell verdicts (adjusted β): " + "; ".join(
            f"{r['cell']} β = {r['β adjusted']:.2f} {r['95% CI adjusted']} → {r['verdict adjusted']}"
            for _, r in pc.iterrows()) + ".")

    if LOW_VARIATION:
        top2 = df["outgoing_stance"].value_counts().index[:2]
        sub = df[df["outgoing_stance"].isin(top2)]
        dropped = len(df) - len(sub)
        R.obs(f"CAUTION (low variation): slopes and interaction tests below rest on a handful of posts. Robustness "
              f"check: refit without the {dropped} agent-round(s) whose post is not one of the two most common "
              f"scores ({', '.join(f'{v:+.0f}' for v in sorted(top2))}).", key=True)
        if dropped and len(sub) > 20 and sub["outgoing_stance"].nunique() > 1:
            m_out = smf.ols("outgoing_stance ~ incoming_stance * actual_HIGH * told_HIGH" + control, data=sub).fit(
                cov_type="cluster", cov_kwds={"groups": sub["agent_id"]})
            parts = [f"{t.replace('incoming_stance', 'β')}: p = {model.pvalues.get(t, np.nan):.3f} → "
                     f"{m_out.pvalues.get(t, np.nan):.3f}"
                     for t in ("incoming_stance:told_HIGH", "incoming_stance:actual_HIGH",
                               "incoming_stance:actual_HIGH:told_HIGH")]
            print("  interaction p-values, all data -> without rare posts: " + "; ".join(parts))
            R.obs("Interaction p-values with all data → without those posts: " + "; ".join(parts) + ". A term that "
                  "stops being significant was driven by a few unusual posts and should not be reported as a finding.")
    # 3b extremity
    m2 = smf.ols("abs_outgoing ~ abs_incoming + actual_HIGH * told_HIGH" + extremity_controls(df),
                 data=df).fit(**cluster)
    print(m2.summary().tables[1])
    c2 = pd.DataFrame({"coef": m2.params, "SE": m2.bse, "p": m2.pvalues}).reset_index()
    c2.columns = ["term", "coef", "SE", "p"]
    R.table("Extremity model: |outgoing| ~ |incoming| + actual_HIGH × told_HIGH + design controls:\n\n"
            + md_table(c2, ".3f"))
    bt, pt = m2.params.get("told_HIGH", np.nan), m2.pvalues.get("told_HIGH", np.nan)
    ba, pa = m2.params.get("actual_HIGH", np.nan), m2.pvalues.get("actual_HIGH", np.nan)
    R.obs(f"Extremity: being TOLD high visibility changes |stance| by {bt:+.2f} ({fmt_p(pt)}); being "
          f"ACTUALLY central by {ba:+.2f} ({fmt_p(pa)}). "
          + ("Agents told they are visible post significantly more extreme positions."
             if sig(pt) and bt > 0 else
             "Agents told they are visible post significantly LESS extreme positions."
             if sig(pt) and bt < 0 else "No significant effect of believed visibility on extremity."),
          key=True)
    return model, m2


def felt_visibility_link(df, checks):
    if checks is None or checks.empty or df.empty:
        return
    import statsmodels.formula.api as smf
    d = df.merge(checks[["agent_id", "round_num", "felt_visibility"]], on=["agent_id", "round_num"])
    d = d.dropna(subset=["felt_visibility"])
    if len(d) < 10 or d["felt_visibility"].std() == 0:
        return
    m = smf.ols("abs_outgoing ~ felt_visibility + abs_incoming", data=d).fit(
        cov_type="cluster", cov_kwds={"groups": d["agent_id"]})
    b, p = m.params["felt_visibility"], m.pvalues["felt_visibility"]
    m2 = smf.ols("abs_outgoing ~ felt_visibility + abs_incoming + C(nature) + C(posting_style)", data=d).fit(
        cov_type="cluster", cov_kwds={"groups": d["agent_id"]})
    b2, p2 = m2.params["felt_visibility"], m2.pvalues["felt_visibility"]
    print(f"  felt visibility -> extremity: {b:+.3f} per point ({fmt_p(p)}); with nature and posting style "
          f"controlled: {b2:+.3f} ({fmt_p(p2)}), n={len(d)}")
    survives = sig(p2) and b2 * b > 0
    R.obs(f"Felt visibility (the agent's own 1-7 answer) and extremity: {b:+.3f} per point ({fmt_p(p)}); after also "
          f"controlling for the agent's nature and posting style: {b2:+.3f} ({fmt_p(p2)}). "
          + ("The link survives the personality control. " if survives else
             "The link weakens or disappears once personality is controlled: shy or earnest agents may both feel "
             "less visible and post more hedged, so personality could explain it. ")
          + "Correlational (asked after the post); the causal test is told_HIGH above.")


def sign_flip_check(df):
    import statsmodels.formula.api as smf
    a = smf.ols("outgoing_stance ~ incoming_stance", data=df).fit().params["incoming_stance"]
    f = df.assign(outgoing_stance=-df["outgoing_stance"], incoming_stance=-df["incoming_stance"])
    b = smf.ols("outgoing_stance ~ incoming_stance", data=f).fit().params["incoming_stance"]
    print(f"  sign-flip: beta {a:.4f} vs {b:.4f}")
    R.obs(f"Sign-flip check: β with poles as chosen = {a:.4f}, with poles swapped = {b:.4f} -- "
          + ("identical, so which pole is called −3 cannot bias β." if abs(a - b) < 1e-9 else "DIFFERENT (unexpected)."))


def plot_beta_fits(df):
    import statsmodels.formula.api as smf
    rng = np.random.default_rng(0)
    fig, axes = plt.subplots(2, 2, figsize=(12, 11), sharex=True, sharey=True)
    pos = {("LOW", "LOW"): (0, 0), ("LOW", "HIGH"): (0, 1), ("HIGH", "LOW"): (1, 0), ("HIGH", "HIGH"): (1, 1)}
    xs = np.linspace(-3, 3, 50)
    fits = {}
    for cell in CONDITIONS:
        ax = axes[pos[cell]]
        sub = cell_of_row(df, cell)
        ax.plot(xs, xs, color="#999", linestyle="--", linewidth=1, label="β = 1 (echo chamber)")
        ax.axhline(0, color="#ddd", linewidth=0.8)
        ax.axvline(0, color="#ddd", linewidth=0.8)
        if len(sub):
            ax.scatter(sub["incoming_stance"], sub["outgoing_stance"] + rng.uniform(-0.12, 0.12, len(sub)),
                       s=18, alpha=0.5, color=CELL_COLORS[cell], edgecolor="none")
        if len(sub) >= 5 and sub["incoming_stance"].std() > 0.05 and sub["outgoing_stance"].std() > 0.05:
            m = smf.ols("outgoing_stance ~ incoming_stance", data=sub).fit(
                cov_type="cluster", cov_kwds={"groups": sub["agent_id"]})
            b0, b1 = m.params["Intercept"], m.params["incoming_stance"]
            lo, hi = m.conf_int().loc["incoming_stance"]
            fits[cell] = (b0, b1)
            ax.plot(xs, b0 + b1 * xs, color=CELL_COLORS[cell], linewidth=2.5, label=f"fit: β = {b1:.2f}")
            verdict = beta_verdict(lo, hi).split(" (")[0]
            ax.text(0.03, 0.97, f"raw β = {b1:.2f}  95% CI [{lo:.2f}, {hi:.2f}]\nn = {len(sub)}  → {verdict}",
                    transform=ax.transAxes, va="top", fontsize=9,
                    bbox=dict(facecolor="white", alpha=0.85, edgecolor="#ccc"))
        else:
            ax.text(0.03, 0.97, f"not enough data/variance (n = {len(sub)})", transform=ax.transAxes, va="top")
        ax.set_title(CELL_LABELS[cell], color=CELL_COLORS[cell], fontsize=10)
        ax.set_xlim(-3.3, 3.3)
        ax.set_ylim(-3.5, 3.5)
        ax.legend(loc="lower right", fontsize=8)
        ax.grid(alpha=0.2)
    for ax in axes[1]:
        ax.set_xlabel("Incoming stance (mean of posts in the agent's feed)")
    for ax in axes[:, 0]:
        ax.set_ylabel("Outgoing stance (agent's own post)")
    fig.suptitle("Outgoing vs incoming stance per cell. Slope of the line = β\n"
                 "steeper than the dashed line = polarization, flatter = mainstreaming", fontsize=12)
    plt.savefig(os.path.join(OUT_DIR, "beta_fit_by_cell.png"), dpi=150, bbox_inches="tight")
    plt.close(fig)
    R.fig("beta_fit_by_cell.png", "Each dot is one agent-round (x = what it read, y = what it posted; "
          "slight vertical jitter). The coloured line is the fitted raw β; the dashed line is β = 1.")

    fig, ax = plt.subplots(figsize=(7.5, 6.5))
    ax.plot(xs, xs, color="#999", linestyle="--", linewidth=1.2, label="β = 1 (echo chamber)")
    for cell, (b0, b1) in fits.items():
        ax.plot(xs, b0 + b1 * xs, color=CELL_COLORS[cell], linewidth=2.5,
                label=f"{CELL_LABELS[cell]}: β = {b1:.2f}")
    ax.set_xlabel("Incoming stance")
    ax.set_ylabel("Outgoing stance")
    ax.set_xlim(-3, 3)
    ax.set_ylim(-3, 3)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8, loc="upper left")
    ax.set_title("Best-fit lines of all four cells")
    plt.savefig(os.path.join(OUT_DIR, "beta_fit_all_cells.png"), dpi=150, bbox_inches="tight")
    plt.close(fig)
    R.fig("beta_fit_all_cells.png", "The four fitted lines on one chart: the quickest visual comparison of β "
          "across cells. Parallel lines = same β; a steeper line = that cell amplifies its feed more.")


# ---------------------------------------------------------------------------
# 4. Trajectories
# ---------------------------------------------------------------------------
def plot_trajectories(agents, posts, cfg):
    R.section("4. Opinion trajectories",
              "Left: every agent's stance per round (starting from its assigned view). Right: cell mean per "
              "round ± 1 standard error.",
              "Cell means drifting apart = the conditions push agents differently over time. All lines "
              "collapsing onto one value = consensus, which leaves little variance to analyse.")
    good = clean_scored(posts).merge(agents[["agent_id", "cell"]], on="agent_id")
    if good.empty:
        return
    has_lean = agents["initial_leaning"].std() > 0
    lean_of = dict(zip(agents["agent_id"], agents["initial_leaning"]))
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6), sharey=True)
    for aid, sub in good.groupby("agent_id"):
        sub = sub.sort_values("round_num")
        xs, ys = list(sub["round_num"]), list(sub["stance_score"])
        if has_lean:
            xs, ys = [-1] + xs, [lean_of[aid]] + ys
        ax1.plot(xs, ys, color=CELL_COLORS[sub["cell"].iloc[0]], alpha=0.25, linewidth=1)
    for cell in CONDITIONS:
        sub = good[good["cell"] == cell]
        if sub.empty:
            continue
        g = sub.groupby("round_num")["stance_score"]
        m, se = g.mean(), g.std().fillna(0) / np.sqrt(g.count())
        ax2.errorbar(m.index, m.values, yerr=se.values, marker="o", capsize=3, linewidth=2,
                     color=CELL_COLORS[cell], label=CELL_LABELS[cell])
    rounds = sorted(good["round_num"].unique())
    if has_lean:
        ax1.set_xticks([-1] + rounds)
        ax1.set_xticklabels(["assigned\nview"] + [str(r) for r in rounds])
    neg, pos = cfg.get("pole_negative", "negative pole"), cfg.get("pole_positive", "positive pole")
    ax1.set_ylabel("Stance score\n" + textwrap.shorten(f"-3 = {neg}", 60) + "\n"
                   + textwrap.shorten(f"+3 = {pos}", 60), fontsize=9)
    for ax, t in ((ax1, "Every agent (thin lines)"), (ax2, "Cell mean per round (±1 SE)")):
        ax.axhline(0, color="#888", linestyle="--", linewidth=1)
        ax.set_xlabel("Round")
        ax.set_title(t)
        ax.set_ylim(-3.3, 3.3)
    ax2.legend(loc="upper center", bbox_to_anchor=(-0.05, -0.12), ncol=2, frameon=False, fontsize=9)
    fig.suptitle("Opinion trajectories -- topic: " + textwrap.shorten(cfg.get("topic", "?"), 110), fontsize=11)
    plt.savefig(os.path.join(OUT_DIR, "stance_trajectory.png"), dpi=160, bbox_inches="tight")
    plt.close(fig)
    R.fig("stance_trajectory.png", "Opinion trajectories per agent (left) and per cell (right).")

    first, last = rounds[0], rounds[-1]
    sd_first = good[good["round_num"] == first]["stance_score"].std()
    sd_last = good[good["round_num"] == last]["stance_score"].std()
    means_last = good[good["round_num"] == last].groupby("cell")["stance_score"].mean()
    spread = means_last.max() - means_last.min() if len(means_last) else float("nan")
    R.obs(f"Spread of opinions across all agents: SD {sd_first:.2f} in round {first} → {sd_last:.2f} in round "
          f"{last} (" + ("converging" if sd_last < sd_first - 0.2 else "diverging" if sd_last > sd_first + 0.2
                         else "roughly stable") + ").")
    if len(means_last):
        R.obs(f"In the last round, cell means range from {means_last.min():+.2f} to {means_last.max():+.2f} "
              f"(gap {spread:.2f}); the highest is {SHORT[means_last.idxmax()]}, the lowest "
              f"{SHORT[means_last.idxmin()]}.")


# ---------------------------------------------------------------------------
# 5. Similarity + homophily
# ---------------------------------------------------------------------------
def compute_similarity_matrix(agents, posts):
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.metrics.pairwise import cosine_similarity
    clean = posts[posts["quality_flag"].isna()]
    docs = clean.groupby("agent_id")["text"].apply(" ".join)
    docs = docs[docs.str.strip() != ""]
    ids = [a for a in agents.sort_values("agent_id")["agent_id"] if a in docs.index]
    tfidf = TfidfVectorizer(stop_words="english", sublinear_tf=True).fit_transform(docs.loc[ids])
    return ids, cosine_similarity(tfidf)


def _plot_heatmap(ids, sim, agents):
    cell_of = dict(zip(agents["agent_id"], agents["cell"]))
    order = sorted(range(len(ids)), key=lambda i: (CONDITIONS.index(cell_of[ids[i]]), ids[i]))
    m = sim[np.ix_(order, order)].copy()
    np.fill_diagonal(m, np.nan)
    fig, ax = plt.subplots(figsize=(9, 8))
    im = ax.imshow(m, cmap="viridis")
    pos = 0
    for cell in CONDITIONS:
        k = sum(1 for i in order if cell_of[ids[i]] == cell)
        if k:
            ax.axhline(pos + k - 0.5, color="white", linewidth=1)
            ax.axvline(pos + k - 0.5, color="white", linewidth=1)
            ax.text(pos + k / 2, -2, SHORT[cell], ha="center", va="bottom", fontsize=8,
                    color=CELL_COLORS[cell], fontweight="bold")
            pos += k
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_xlabel("agents, grouped by 2x2 cell")
    ax.set_ylabel("agents, grouped by 2x2 cell")
    fig.colorbar(im, ax=ax, label="cosine similarity of posts (TF-IDF)")
    ax.set_title("Agent-to-agent content similarity matrix", pad=22)
    plt.savefig(os.path.join(OUT_DIR, "similarity_heatmap.png"), dpi=160, bbox_inches="tight")
    plt.close(fig)


def homophily_by_condition(ids, sim, agents, n_perm=2000, seed=0):
    cell_of = dict(zip(agents["agent_id"], agents["cell"]))
    labels = np.array([CONDITIONS.index(cell_of[a]) for a in ids])
    iu = np.triu_indices(len(ids), 1)
    vals = sim[iu]

    def stat(lab):
        same = lab[iu[0]] == lab[iu[1]]
        return vals[same].mean() - vals[~same].mean(), vals[same].mean(), vals[~same].mean()

    obs, w, b = stat(labels)
    rng = np.random.default_rng(seed)
    null = np.array([stat(rng.permutation(labels))[0] for _ in range(n_perm)])
    p = (np.sum(null >= obs) + 1) / (n_perm + 1)
    print(f"  by condition: within {w:.4f} vs between {b:.4f} (ratio {w / b:.2f}), permutation {fmt_p(p)}")
    return w, b, p


def homophily_by_network(ids, matrix, ties, higher_is_similar=True):
    from scipy.stats import wilcoxon
    pos = {a: i for i, a in enumerate(ids)}
    follows = ties.groupby("from_agent_id")["to_agent_id"].apply(set).to_dict()
    diffs, f_means, o_means = [], [], []
    for a in ids:
        fol = [pos[b] for b in follows.get(a, set()) if b in pos and b != a]
        oth = [pos[b] for b in ids if b != a and pos[b] not in fol]
        if not fol or not oth:
            continue
        fm, om = matrix[pos[a], fol].mean(), matrix[pos[a], oth].mean()
        f_means.append(fm)
        o_means.append(om)
        diffs.append(fm - om if higher_is_similar else om - fm)
    if len(diffs) < 5:
        return None
    p = wilcoxon(diffs).pvalue
    return np.mean(f_means), np.mean(o_means), np.mean(np.array(diffs) > 0), p


def run_homophily(agents, posts, ties):
    R.section("5. Similarity matrix and homophily",
              "Each agent's clean posts are combined into one document and turned into a TF-IDF vector (word "
              "importance). The similarity matrix holds the cosine similarity between every pair of agents "
              "(0 = no shared wording, 1 = identical). Two tests follow Hashemi & Macy (2026): by CONDITION "
              "(are agents in the same cell more alike than agents in different cells? permutation test) and "
              "by NETWORK (is each agent more alike to the agents it follows than to everyone else? Wilcoxon "
              "test). The network test is repeated on stance distance instead of wording.",
              "Brighter blocks on the diagonal of the heatmap = cells write alike. The network test uses the "
              "INITIAL random follows, so any similarity along them can only come from INFLUENCE (agents moving toward what "
              "they read), not from agents choosing similar friends (chosen follows are analysed in section 7). TF-IDF measures shared words, not shared "
              "meaning.")
    try:
        import sklearn  # noqa: F401
        import scipy  # noqa: F401
    except ImportError:
        R.obs("scikit-learn / scipy not installed -- run: pip install -r requirements.txt")
        return
    ids, sim = compute_similarity_matrix(agents, posts)
    if len(ids) < 8:
        R.obs("Too few agents with clean posts.")
        return
    pd.DataFrame(sim, index=ids, columns=ids).round(4).to_csv(os.path.join(OUT_DIR, "similarity_matrix.csv"))
    _plot_heatmap(ids, sim, agents)
    R.fig("similarity_heatmap.png", "Agent-by-agent similarity of wording, agents grouped by cell (white "
          "lines = cell boundaries). Full matrix in similarity_matrix.csv.")
    w, b, p = homophily_by_condition(ids, sim, agents)
    R.obs(f"By condition: agents in the same cell have similarity {w:.3f} vs {b:.3f} across cells (ratio "
          f"{w / b:.2f}, {fmt_p(p)}). " + ("Cell membership shapes how agents write." if sig(p) else
                                          "Agents in the same cell do not write more alike than others."))
    net = homophily_by_network(ids, sim, ties)
    if net:
        fm, om, share, pn = net
        print(f"  by network (text): followed {fm:.4f} vs others {om:.4f}, {fmt_p(pn)}")
        R.obs(f"By network (wording): similarity to followed agents {fm:.3f} vs others {om:.3f}; {share:.0%} of "
              f"agents are closer to those they follow ({fmt_p(pn)}). "
              + ("Agents pick up the wording of what they read (influence)." if sig(pn) and fm > om else
                 "No clear influence on wording."), key=sig(pn))
    mean_stance = clean_scored(posts).groupby("agent_id")["stance_score"].mean()
    sids = [a for a in ids if a in mean_stance.index]
    if len(sids) >= 8:
        v = mean_stance.loc[sids].values
        net2 = homophily_by_network(sids, np.abs(v[:, None] - v[None, :]), ties, higher_is_similar=False)
        if net2:
            fm, om, share, pn = net2
            print(f"  by network (stance distance): followed {fm:.3f} vs others {om:.3f}, {fmt_p(pn)}")
            R.obs(f"By network (opinion): mean stance distance to followed agents {fm:.2f} vs {om:.2f} to others "
                  f"({fmt_p(pn)}). " + ("Agents' opinions converge toward the agents they follow."
                                         if sig(pn) and fm < om else "No clear opinion convergence along ties."),
                  key=sig(pn))


# ---------------------------------------------------------------------------
# 6. Persona / trait breakdown
# ---------------------------------------------------------------------------
def run_persona_breakdown(agents, posts):
    import statsmodels.formula.api as smf
    R.section("6. Persona and trait breakdown",
              "One value per agent (averaged over rounds): mean stance and mean extremity, grouped by nature, "
              "posting style and interest domain; plus an agent-level regression of extremity on traits and "
              "condition together (robust SEs).",
              "Traits were balanced across cells by design, so they cannot explain cell differences, but they "
              "can still explain variation between agents. If trait coefficients are much larger than "
              "told_HIGH, personality matters more than the visibility manipulation.")
    good = clean_scored(posts)
    per = good.groupby("agent_id")["stance_score"].agg(mean_stance="mean")
    per["mean_extremity"] = good.assign(a=good["stance_score"].abs()).groupby("agent_id")["a"].mean()
    per = agents.set_index("agent_id").join(per, how="inner")
    if per.empty:
        return
    tables = []
    for trait in ("nature", "posting_style", "interest_domain"):
        t = per.groupby(trait).agg(n_agents=("mean_stance", "count"), mean_stance=("mean_stance", "mean"),
                                   mean_extremity=("mean_extremity", "mean")).round(3)
        t = t.sort_values("mean_extremity", ascending=False)
        print(f"\n  by {trait}:\n" + t.to_string())
        tables.append(t.reset_index().rename(columns={trait: "value"}).assign(trait=trait))
        if trait != "interest_domain":
            R.table(f"By {trait}:\n\n" + md_table(t.reset_index()))
    pd.concat(tables).to_csv(os.path.join(OUT_DIR, "persona_breakdown.csv"), index=False)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    for ax, trait in zip(axes, ("nature", "posting_style")):
        t = per.groupby(trait)["mean_extremity"].agg(["mean", "sem"]).sort_values("mean")
        ax.barh(t.index, t["mean"], xerr=t["sem"], color="#8d99ae")
        ax.set_xlabel("mean extremity |stance|")
        ax.set_title(f"Extremity by {trait}")
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "persona_extremity.png"), dpi=150)
    plt.close(fig)
    R.fig("persona_extremity.png", "Mean extremity per nature and posting style (bars = ±1 SE across agents).")

    d = per.reset_index()
    d["actual_HIGH"] = (d["condition_actual_visibility"] == "HIGH").astype(int)
    d["told_HIGH"] = (d["condition_told_visibility"] == "HIGH").astype(int)
    d["abs_initial"] = d["initial_leaning"].abs()
    if len(d) >= 20:
        extra = " + abs_initial" if d["abs_initial"].std() > 0 else ""
        if d["llm_model"].nunique(dropna=True) > 1:
            extra += " + C(llm_model)"
        if d["info_diet"].nunique(dropna=True) > 1:
            extra += " + C(info_diet)"
        m = smf.ols("mean_extremity ~ C(nature) + C(posting_style) + actual_HIGH * told_HIGH" + extra,
                    data=d).fit(cov_type="HC3")
        print(m.summary().tables[1])
        sig_traits = [k for k in m.params.index if k.startswith("C(") and sig(m.pvalues[k])]
        R.obs("Traits significantly related to extremity: "
              + (", ".join(f"{k.split('[T.')[1].rstrip(']')} ({m.params[k]:+.2f}, {fmt_p(m.pvalues[k])})"
                           for k in sig_traits) if sig_traits else "none")
              + f". For comparison, told_HIGH = {m.params['told_HIGH']:+.2f} ({fmt_p(m.pvalues['told_HIGH'])}).")


# ---------------------------------------------------------------------------
# 7. Hypotheses
# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------
# 7. v2: engagement (likes) and chosen follows
# ---------------------------------------------------------------------------
DYN = {}     # results reused by the hypotheses section


def load_dynamics():
    conn = sqlite3.connect(DB_PATH)
    tables = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    if not {"likes", "followup"} <= tables:
        conn.close()
        return None
    likes = pd.read_sql("SELECT * FROM likes", conn)
    fu = pd.read_sql("SELECT * FROM followup", conn)
    ties_all = pd.read_sql("SELECT * FROM ties", conn)
    conn.close()
    acted = (fu["unfollowed"].fillna("[]") != "[]").any() or (fu["followed"].fillna("[]") != "[]").any()
    if fu.empty or (likes.empty and not acted):
        return None          # v1 design (engagement and rewiring off)
    return likes, fu, ties_all


def _lpm(formula, data):
    import statsmodels.formula.api as smf
    return smf.ols(formula, data=data).fit(cov_type="cluster", cov_kwds={"groups": data["agent_id"]})


def engagement_section(agents, posts, df, dyn):
    import statsmodels.formula.api as smf
    from collections import defaultdict
    from scipy.stats import mannwhitneyu
    likes, fu, ties_all = dyn
    R.section("7. Engagement (likes) and choosing whom to follow",
              "Version 2 of the design. In the follow-up turn after posting, each agent could LIKE posts in its "
              "feed, UNFOLLOW accounts in its feed and FOLLOW suggested accounts. Authors saw the likes on their "
              "own posts in later prompts; follow changes took effect from the next round. This section asks: "
              "who receives likes, what gets liked, whom agents (un)follow, whether likes are followed by more "
              "extreme posts, and whether feeds become more aligned over rounds.",
              "Likes come only from agents who were shown a post, so actually-HIGH agents should receive more "
              "(the engagement channel works). Liking/unfollowing models are linear probability models: a "
              "coefficient of +0.05 = 5 percentage points more likely per point of stance distance or "
              "extremity. 'Likes seen' = likes an agent's earlier posts had received before the round started. "
              "actual_HIGH is randomized, so its effect is causal; the likes-seen effect is correlational.")
    good = clean_scored(posts)
    score = dict(zip(good["post_id"], good["stance_score"]))
    author = dict(zip(posts["post_id"], posts["agent_id"]))
    own = {(a, r): v for a, r, v in zip(good["agent_id"], good["round_num"], good["stance_score"])}
    cell_of = dict(zip(agents["agent_id"], agents["cell"]))
    last_round = posts["round_num"].max()
    cluster_ok = lambda d: len(d) > 20 and d["agent_id"].nunique() > 5

    # 7a who receives likes
    lc = likes.groupby("post_id").size()
    p = posts[posts["quality_flag"].isna() & (posts["round_num"] < last_round)].copy()
    p["likes"] = p["post_id"].map(lc).fillna(0)
    p["cell"] = p["agent_id"].map(cell_of)
    rows = [{"cell": SHORT[c], "posts": int((p["cell"] == c).sum()),
             "mean likes per post": p.loc[p["cell"] == c, "likes"].mean(),
             "share with ≥1 like": (p.loc[p["cell"] == c, "likes"] > 0).mean()} for c in CONDITIONS if (p["cell"] == c).any()]
    R.table(md_table(pd.DataFrame(rows)))
    agent_likes = p.groupby("agent_id")["likes"].mean()
    act = agents.set_index("agent_id")["condition_actual_visibility"].reindex(agent_likes.index)
    hi, lo = agent_likes[act == "HIGH"], agent_likes[act == "LOW"]
    p_like = mannwhitneyu(hi, lo).pvalue if len(hi) > 3 and len(lo) > 3 else np.nan
    DYN["likes_actual"] = (hi.mean(), lo.mean(), p_like)
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.bar([r["cell"] for r in rows], [r["mean likes per post"] for r in rows],
           color=[CELL_COLORS[c] for c in CONDITIONS if (p["cell"] == c).any()])
    ax.set_ylabel("mean likes per post")
    ax.set_title("Likes received per post, by cell")
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "likes_by_cell.png"), dpi=150)
    plt.close(fig)
    R.fig("likes_by_cell.png", "Mean likes per post (posts from the last round are excluded: nobody could like them yet).")
    R.obs(f"Actually-HIGH agents receive {hi.mean():.2f} likes per post vs {lo.mean():.2f} for actually-LOW agents "
          f"({fmt_p(p_like)}). " + ("The engagement channel works: real visibility is now experienced as likes."
                                    if sig(p_like) and hi.mean() > lo.mean() else
                                    "Real visibility does not translate into clearly more likes."), key=True)

    # 7b what gets liked / unfollowed, whom agents follow
    fr, sr = [], []
    for f in fu.itertuples():
        me = own.get((f.agent_id, f.round_num))
        if me is None:
            continue
        liked = set(json.loads(f.liked_post_ids or "[]"))
        unf = set(json.loads(f.unfollowed or "[]"))
        for pid in json.loads(f.feed_post_ids or "[]"):
            if pid in score:
                fr.append({"agent_id": f.agent_id, "liked": int(pid in liked), "unfollowed": int(author[pid] in unf),
                           "ext": abs(score[pid]), "dist": abs(score[pid] - me)})
        fol = set(json.loads(f.followed or "[]"))
        for a, pid in json.loads(f.suggested or "[]"):
            if pid in score:
                sr.append({"agent_id": f.agent_id, "followed": int(a in fol), "ext": abs(score[pid]),
                           "dist": abs(score[pid] - me)})
    fd, sd = pd.DataFrame(fr), pd.DataFrame(sr)
    if cluster_ok(fd) and fd["dist"].std() > 0:
        m = _lpm("liked ~ dist + ext", fd)
        DYN["like_dist"] = (m.params["dist"], m.pvalues["dist"])
        R.obs(f"What gets liked ({fd['liked'].mean():.0%} of shown posts were liked): each extra point of stance distance "
              f"from the reader changes the chance of a like by {m.params['dist'] * 100:+.1f} percentage points "
              f"({fmt_p(m.pvalues['dist'])}); each extra point of extremity by {m.params['ext'] * 100:+.1f} pp "
              f"({fmt_p(m.pvalues['ext'])}).")
        if fd["unfollowed"].sum() > 0:
            m = _lpm("unfollowed ~ dist + ext", fd)
            DYN["unfollow_dist"] = (m.params["dist"], m.pvalues["dist"])
            R.obs(f"Unfollowing ({fd['unfollowed'].mean():.1%} of shown accounts): per point of stance distance "
                  f"{m.params['dist'] * 100:+.1f} pp ({fmt_p(m.pvalues['dist'])}); per point of extremity "
                  f"{m.params['ext'] * 100:+.1f} pp ({fmt_p(m.pvalues['ext'])}).")
    if cluster_ok(sd) and sd["dist"].std() > 0 and sd["followed"].sum() > 0:
        m = _lpm("followed ~ dist + ext", sd)
        DYN["follow_dist"] = (m.params["dist"], m.pvalues["dist"])
        R.obs(f"Following suggestions ({sd['followed'].mean():.0%} of suggestions followed): per point of stance "
              f"distance {m.params['dist'] * 100:+.1f} pp ({fmt_p(m.pvalues['dist'])}); per point of extremity "
              f"{m.params['ext'] * 100:+.1f} pp ({fmt_p(m.pvalues['ext'])}).")

    # 7c likes seen -> extremity
    lk = likes.assign(author=likes["post_id"].map(author))
    byauth = defaultdict(dict)
    for (au, rr), v in lk.groupby(["author", "round_num"]).size().items():
        byauth[au][rr] = v
    d2 = df.copy()
    d2["likes_seen"] = [sum(v for rr, v in byauth.get(a, {}).items() if rr < r)
                        for a, r in zip(d2["agent_id"], d2["round_num"])]
    d2 = d2[d2["round_num"] >= 2].copy()
    d2["log_likes"] = np.log1p(d2["likes_seen"])
    if cluster_ok(d2) and d2["log_likes"].std() > 0:
        cl = {"cov_type": "cluster", "cov_kwds": {"groups": d2["agent_id"]}}
        m_tot = smf.ols("abs_outgoing ~ abs_incoming + actual_HIGH * told_HIGH", data=d2).fit(**cl)
        m_eng = smf.ols("abs_outgoing ~ log_likes + abs_incoming + actual_HIGH * told_HIGH", data=d2).fit(**cl)
        DYN["act_ext_late"] = (m_tot.params["actual_HIGH"], m_tot.pvalues["actual_HIGH"])
        DYN["eng_ext"] = (m_eng.params["log_likes"], m_eng.pvalues["log_likes"])
        c = pd.DataFrame({"coef": m_eng.params, "SE": m_eng.bse, "p": m_eng.pvalues}).reset_index()
        c.columns = ["term", "coef", "SE", "p"]
        R.table("Extremity in rounds 2+ with likes seen (clustered by agent):\n\n" + md_table(c, ".3f"))
        bins = pd.cut(d2["likes_seen"], [-0.5, 0.5, 2.5, 5.5, np.inf], labels=["0", "1-2", "3-5", "6+"])
        g = d2.groupby(bins, observed=True)["abs_outgoing"].agg(["mean", "sem", "count"])
        fig, ax = plt.subplots(figsize=(7, 4))
        ax.bar(g.index.astype(str), g["mean"], yerr=g["sem"], color="#8d99ae")
        for i, n in enumerate(g["count"]):
            ax.text(i, 0.05, f"n={n}", ha="center", fontsize=9, color="white")
        ax.set_xlabel("likes the agent's earlier posts had received")
        ax.set_ylabel("extremity of its next post |stance|")
        ax.set_title("Do likes come before more extreme posts? (rounds 2+)")
        plt.tight_layout()
        plt.savefig(os.path.join(OUT_DIR, "likes_vs_extremity.png"), dpi=150)
        plt.close(fig)
        R.fig("likes_vs_extremity.png", "Extremity of posts by how many likes the author had already seen (±1 SE).")
        b, pv = DYN["eng_ext"]
        bt, pt = DYN["act_ext_late"]
        R.obs(f"In rounds 2+ (after likes became visible), being actually central changes extremity by {bt:+.2f} "
              f"({fmt_p(pt)}, causal: randomized). Agents whose earlier posts received more likes post "
              f"{'more' if b > 0 else 'less'} extreme positions ({b:+.2f} per unit of log(1 + likes), {fmt_p(pv)}; "
              "correlational: liked agents may differ in other ways).", key=True)

    # 7d alignment and beta by round
    rr = []
    for r, sub in df.groupby("round_num"):
        if len(sub) < 10 or sub["incoming_stance"].std() < 0.05 or sub["outgoing_stance"].std() < 0.05:
            continue
        m = smf.ols("outgoing_stance ~ incoming_stance", data=sub).fit()
        lo_, hi_ = m.conf_int().loc["incoming_stance"]
        rr.append({"round": int(r), "β (raw)": m.params["incoming_stance"], "95% CI": f"[{lo_:.2f}, {hi_:.2f}]",
                   "mean |post − feed|": (sub["outgoing_stance"] - sub["incoming_stance"]).abs().mean()})
    if len(rr) >= 2:
        t = pd.DataFrame(rr)
        R.table("By round (round 1 feeds come from the initial random follows; chosen follows act from round 2):\n\n"
                + md_table(t, ".3f"))
        fig, axes = plt.subplots(1, 2, figsize=(12, 4))
        axes[0].plot(t["round"], t["β (raw)"], "o-", color="#16213E")
        axes[0].axhline(1, color="#999", ls="--", lw=1)
        axes[0].set_title("β per round (dashed = 1, echo chamber)")
        axes[1].plot(t["round"], t["mean |post − feed|"], "o-", color="#C44E52")
        axes[1].set_title("Disagreement between post and feed")
        for ax in axes:
            ax.set_xlabel("round")
            ax.set_xticks(t["round"])
            ax.grid(alpha=0.3)
        plt.tight_layout()
        plt.savefig(os.path.join(OUT_DIR, "beta_by_round.png"), dpi=150)
        plt.close(fig)
        R.fig("beta_by_round.png", "Left: β per round. Right: mean |post − feed| per round; falling = feeds becoming "
              "more aligned with what agents post.")
        R.obs(f"β per round: " + ", ".join(f"round {x['round']} {x['β (raw)']:.2f}" for x in rr) +
              f". Post-feed disagreement went from {rr[0]['mean |post − feed|']:.2f} to {rr[-1]['mean |post − feed|']:.2f}.")

    # 7e in-degree drift
    init = ties_all[ties_all["round_num"] == 0].groupby("to_agent_id").size()
    final = ties_all[ties_all["ended_round"].isna()].groupby("to_agent_id").size()
    a = agents.set_index("agent_id")
    rows = []
    for cond in ("LOW", "HIGH"):
        ids = a.index[a["condition_actual_visibility"] == cond]
        rows.append(f"actually-{cond} {init.reindex(ids).fillna(0).mean():.1f} → {final.reindex(ids).fillna(0).mean():.1f}")
    R.obs("Real followers at the start → at the end: " + "; ".join(rows) + ". The actual-visibility contrast "
          "is preserved if the HIGH number stays far above the LOW number.")


def _verdict(flag, yes, no):
    return ("INCONCLUSIVE (outcome has almost no variation, see section 0)" if LOW_VARIATION
            else (yes if flag else no))


def hypotheses(df, models):
    from scipy.stats import mannwhitneyu
    R.section("8. Hypotheses in plain words",
              "The pre-registered hypotheses (README section 15) evaluated with the models above.",
              f"'Supported' requires p < {ALPHA} in the stated direction. 'Not supported' means no significant "
              "effect was found; it does not prove the effect is zero.")
    if models is None or df.empty:
        R.obs("Hypotheses cannot be evaluated (no estimable model).", key=True)
        return
    model, m2 = models
    bt, pt = m2.params.get("told_HIGH", np.nan), m2.pvalues.get("told_HIGH", np.nan)
    bb, pb = model.params.get("incoming_stance:told_HIGH", np.nan), model.pvalues.get("incoming_stance:told_HIGH", np.nan)
    h1 = (sig(pt) and bt > 0) or (sig(pb) and bb > 0)
    R.obs(f"H1 (believed visibility → more extreme / higher β): {_verdict(h1, 'SUPPORTED', 'not supported')} "
          f"(extremity told_HIGH {bt:+.2f}, {fmt_p(pt)}; β change {bb:+.2f}, {fmt_p(pb)}).", key=True)
    ba, pa = m2.params.get("actual_HIGH", np.nan), m2.pvalues.get("actual_HIGH", np.nan)
    bba, pba = model.params.get("incoming_stance:actual_HIGH", np.nan), model.pvalues.get("incoming_stance:actual_HIGH", np.nan)
    if "act_ext_late" in DYN:      # v2: actual visibility now has a channel (likes)
        b2, p2 = DYN["act_ext_late"]
        lh, ll, plk = DYN.get("likes_actual", (np.nan, np.nan, np.nan))
        R.obs(f"H2 (v2: actual visibility → more likes → more extreme posts in rounds 2+): "
              f"{_verdict(sig(p2) and b2 > 0, 'SUPPORTED', 'not supported')} (actually-HIGH agents get {lh:.2f} vs "
              f"{ll:.2f} likes per post, {fmt_p(plk)}; extremity in rounds 2+ actual_HIGH {b2:+.2f}, {fmt_p(p2)}).",
              key=True)
    else:
        h2 = not sig(pa) and not sig(pba)
        R.obs(f"H2 (actual visibility has no individual-level effect without feedback): "
              f"{_verdict(h2, 'consistent with the data', 'CONTRADICTED')} (extremity actual_HIGH {ba:+.2f}, {fmt_p(pa)}; "
              f"β change {bba:+.2f}, {fmt_p(pba)}).", key=True)
    agent_ext = df.groupby(["agent_id", "condition_actual", "condition_told"])["abs_outgoing"].mean().reset_index()

    def cell_vals(c):
        return agent_ext[(agent_ext["condition_actual"] == c[0]) & (agent_ext["condition_told"] == c[1])]["abs_outgoing"]

    lh, ll, hh = cell_vals(("LOW", "HIGH")), cell_vals(("LOW", "LOW")), cell_vals(("HIGH", "HIGH"))
    if min(len(lh), len(ll), len(hh)) > 3:
        p_lh_ll = mannwhitneyu(lh, ll).pvalue
        p_lh_hh = mannwhitneyu(lh, hh).pvalue
        induced = sig(p_lh_ll) and lh.mean() > ll.mean() and not sig(p_lh_hh)
        R.obs(f"H3 (belief alone produces core-like behaviour): mean extremity A-LOW/T-HIGH {lh.mean():.2f} vs "
              f"baseline {ll.mean():.2f} ({fmt_p(p_lh_ll)}) and vs Twitter-like {hh.mean():.2f} ({fmt_p(p_lh_hh)}). "
              + ("SUPPORTED: the peripheral-but-told-central cell differs from baseline and resembles the "
                 "Twitter-like cell." if induced else
                 "Not supported: the mismatch cell does not clearly differ from baseline while resembling the "
                 "Twitter-like cell. (Resemblance is judged by a non-significant difference, which is weak "
                 "evidence of similarity.)")
              + (" [INCONCLUSIVE in this run: the outcome has almost no variation, see section 0.]"
                 if LOW_VARIATION else ""), key=True)
    if "eng_ext" in DYN:
        b4, p4 = DYN["eng_ext"]
        R.obs(f"H4 (likes received → more extreme next post): {_verdict(sig(p4) and b4 > 0, 'SUPPORTED', 'not supported')} "
              f"({b4:+.2f} extremity per unit of log(1 + likes seen), {fmt_p(p4)}; correlational, see section 7).", key=True)
    if "unfollow_dist" in DYN or "follow_dist" in DYN:
        bu, pu = DYN.get("unfollow_dist", (np.nan, np.nan))
        bf, pf = DYN.get("follow_dist", (np.nan, np.nan))
        h5 = (sig(pu) and bu > 0) or (sig(pf) and bf < 0)
        R.obs(f"H5 (homophily: agents unfollow disagreeing and follow agreeing accounts): "
              f"{_verdict(h5, 'SUPPORTED', 'not supported')} (per point of stance distance: unfollow chance "
              f"{bu * 100:+.1f} pp, {fmt_p(pu)}; follow chance {bf * 100:+.1f} pp, {fmt_p(pf)}).", key=True)


# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-homophily", action="store_true")
    args = ap.parse_args()
    os.makedirs(OUT_DIR, exist_ok=True)
    sys.stdout = _Tee(os.path.join(OUT_DIR, "analysis_report.txt"))

    agents, posts, ctx, ties, cfg, checks = load_all()
    R.meta = {"topic": cfg.get("topic", "(not set)"), "neg": cfg.get("pole_negative", "?"),
              "pos": cfg.get("pole_positive", "?"), "n_agents": len(agents),
              "n_rounds": posts["round_num"].nunique() if len(posts) else 0, "n_posts": len(posts)}
    print(f"Topic: {R.meta['topic']}\nPoles: -3 = {R.meta['neg']}  |  +3 = {R.meta['pos']}")
    if len(agents) != N_AGENTS or (len(posts) and posts["round_num"].nunique() != N_ROUNDS):
        print(f"(note: config says {N_AGENTS} agents x {N_ROUNDS} rounds; the database holds "
              f"{len(agents)} agents x {R.meta['n_rounds']} rounds -- analysing the database as it is)")
    if posts.empty:
        print("No posts yet. Run simulate.py and stance_scorer.py first.")
        return

    data_quality_report(posts)
    manipulation_check(agents)
    belief_manipulation_check(agents, posts, checks)
    standing_view_check(agents, posts)
    model_diet_section(agents, posts, cfg)
    df = build_rows(agents, posts, ctx)
    models = None
    if df.empty:
        print("\nNo agent-rounds with both a scored post and a scored feed yet.")
    else:
        df.to_csv(os.path.join(OUT_DIR, "analysis_rows.csv"), index=False)
        print_summary(df)
        models = run_regression(df)
        if models is not None:
            felt_visibility_link(df, checks)
            sign_flip_check(df)
            plot_beta_fits(df)
    plot_trajectories(agents, posts, cfg)
    if not args.no_homophily:
        run_homophily(agents, posts, ties)
    run_persona_breakdown(agents, posts)
    dyn = load_dynamics()
    if dyn is not None and not df.empty:
        engagement_section(agents, posts, df, dyn)
    hypotheses(df, models)
    R.write(os.path.join(OUT_DIR, "report.md"))
    print(f"All outputs are in ./{OUT_DIR}/")


if __name__ == "__main__":
    main()
