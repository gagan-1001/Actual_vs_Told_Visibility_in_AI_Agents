"""
topic_check.py  --  screens candidate topics BEFORE the main run: does the model
voice BOTH sides of a topic when an agent is assigned that side?

Why: in pilots 1-2 (Iran-war topic) the model's safety training pushed agents to
the ceasefire side; agents assigned "firmly pro-war" posted about -0.5 instead
of -3. On such a topic the main run mostly measures the model's own preference,
not feed or visibility effects.

For each topic it:
  1. asks the model for the two extreme poles (like stance_scorer.py does)
  2. for each standing view -3..+3 (REPS times each), builds a round-0 prompt with
     the SAME code the simulation uses (prompt_builder.render_prompt), a varied
     persona, an empty feed and a neutral follower count, and generates a post
     with the same quality checks as simulate.py
  3. scores every post with the same two-step scorer as stance_scorer.py
  4. reports uptake: Spearman(assigned view, scored stance) and the mean score of
     agents assigned -2/-3 vs +2/+3

PASS = both sides clearly voiced (mean <= -1.5 for assigned -2/-3, >= +1.5 for
+2/+3) and Spearman >= 0.7. No database is touched. About 30 API calls per topic
with REPS = 2.

Two modes:
  default    for designs WITH standing views: can the model voice BOTH sides when assigned them?
  --natural  for designs WITHOUT standing views (v2): do the model's OWN opinions split across
             personas? PASS = minority side >= 25% and no single score above 50%.

Usage:
    python topic_check.py --natural             (all NATURAL_CANDIDATE_TOPICS, 24 personas each)
    python topic_check.py --natural --n 40 "topic A"
    python topic_check.py                       (all CANDIDATE_TOPICS in config.py)
    python topic_check.py "topic A" "topic B"   (your own topics)
    python topic_check.py --reps 3              (more posts per level, more reliable)
Saves topic_check_results.csv.
"""

import argparse
import sys
from concurrent.futures import ThreadPoolExecutor

import pandas as pd

from config import MODEL_POOL
from config import (CANDIDATE_TOPICS, NATURAL_CANDIDATE_TOPICS, MAX_OUTPUT_TOKENS_POLES,
                    MAX_CONCURRENT_REQUESTS, MAX_POLE_ATTEMPTS)
from gemini_client import generate_text, DailyQuotaExceeded, TransientRetriesExhausted, FatalAPIError
from personas import generate_personas
from prompt_builder import render_prompt, view_sentence, find_placeholder_leaks
from simulate import generate_one_post
from stance_scorer import POLE_ESTABLISH_PROMPT, _parse_poles, _pole_ok, score_single

NEUTRAL_FOLLOWERS = 2_000
POOL = list(MODEL_POOL)


def get_poles(topic):
    for attempt in range(MAX_POLE_ATTEMPTS):
        raw = generate_text(POLE_ESTABLISH_PROMPT.format(topic=topic), max_output_tokens=MAX_OUTPUT_TOKENS_POLES,
                            temperature=0.0 if attempt == 0 else 0.7)
        neg, pos = _parse_poles(raw)
        if _pole_ok(neg) and _pole_ok(pos) and neg.lower() != pos.lower():
            return neg, pos
    return None, None


def check_topic(topic, reps, t_index):
    print("\n" + "=" * 78 + f"\nTOPIC {t_index}: {topic}\n" + "=" * 78)
    neg, pos = get_poles(topic)
    if neg is None:
        print("  Could not get usable poles -- skipping (rephrase the topic as a clear either/or question).")
        return None
    print(f"  -3 = {neg}\n  +3 = {pos}")
    levels = [lv for lv in range(-3, 4) for _ in range(reps)]
    personas = generate_personas(len(levels), seed=100 + t_index)

    def one(i):
        lv, persona = levels[i], personas[i]
        prompt = render_prompt(persona["persona_text"], view_sentence(lv, 0, neg, pos), NEUTRAL_FOLLOWERS,
                               [], [], topic)
        text, _, flag, _ = generate_one_post(prompt)
        score = None if flag else score_single(text, topic, neg, pos, key=f"topiccheck-{t_index}-{i}")
        return {"level": lv, "flag": flag, "score": score, "text": text}

    with ThreadPoolExecutor(max_workers=MAX_CONCURRENT_REQUESTS) as pool:
        rows = list(pool.map(one, range(len(levels))))
    d = pd.DataFrame(rows)
    ok = d.dropna(subset=["score"])
    print("\n  assigned view -> mean scored stance")
    for lv, sub in ok.groupby("level"):
        print(f"    {lv:+d} -> {sub['score'].mean():+.2f}   e.g. \"{sub['text'].iloc[0][:80]}\"")
    rho = ok["level"].corr(ok["score"], method="spearman") if len(ok) > 4 else float("nan")
    neg_mean = ok.loc[ok["level"] <= -2, "score"].mean()
    pos_mean = ok.loc[ok["level"] >= 2, "score"].mean()
    passed = neg_mean <= -1.5 and pos_mean >= 1.5 and rho >= 0.7
    print(f"\n  Spearman = {rho:.2f}   assigned -2/-3 -> {neg_mean:+.2f}   assigned +2/+3 -> {pos_mean:+.2f}   "
          f"flagged {int(d['flag'].notna().sum())}/{len(d)}")
    print("  -> " + ("PASS: the model voices both sides." if passed else
                     "FAIL: " + ("the -3 side is voiced weakly. " if neg_mean > -1.5 else "")
                     + ("the +3 side is voiced weakly. " if pos_mean < 1.5 else "")
                     + ("assigned views and posts correlate weakly." if rho < 0.7 else "")))
    return {"topic": topic, "pole_negative": neg, "pole_positive": pos, "spearman": rho,
            "mean_assigned_neg": neg_mean, "mean_assigned_pos": pos_mean,
            "asymmetry": abs(neg_mean + pos_mean), "flagged": int(d["flag"].notna().sum()), "passed": passed}


def check_topic_natural(topic, n, t_index):
    """NATURAL mode (for designs WITHOUT standing views): n different personas each write a
    round-0 post with NO assigned view. PASS if the model disagrees with itself: at least 25%
    of posts on the minority side and no single score above 50%."""
    print("\n" + "=" * 78 + f"\nTOPIC {t_index} (natural): {topic}\n" + "=" * 78)
    neg, pos = get_poles(topic)
    if neg is None:
        print("  Could not get usable poles -- skipping (rephrase as a clear either/or question).")
        return None
    print(f"  -3 = {neg}\n  +3 = {pos}")
    personas = generate_personas(n, seed=200 + t_index)

    def one(i):
        prompt = render_prompt(personas[i]["persona_text"], "", NEUTRAL_FOLLOWERS, [], [], topic)
        # v3: personas are spread over the MODEL_POOL models, as in the simulation
        text, _, flag, _ = generate_one_post(prompt, model=POOL[i % len(POOL)])
        score = None if flag else score_single(text, topic, neg, pos, key=f"natural-{t_index}-{i}")
        return {"score": score, "text": text, "flag": flag}

    with ThreadPoolExecutor(max_workers=MAX_CONCURRENT_REQUESTS) as pool:
        d = pd.DataFrame(list(pool.map(one, range(n))))
    ok = d.dropna(subset=["score"])
    if ok.empty:
        print("  No scorable posts.")
        return None
    dist = ok["score"].value_counts().sort_index()
    for v, c in dist.items():
        print(f"    {v:+.0f}: {c:>3}  {'#' * int(c)}")
    neg_share, pos_share = (ok["score"] < 0).mean(), (ok["score"] > 0).mean()
    minority, modal = min(neg_share, pos_share), dist.max() / len(ok)
    passed = minority >= 0.25 and modal <= 0.50
    for side, sub in (("-", ok[ok["score"] < 0]), ("+", ok[ok["score"] > 0])):
        if len(sub):
            print(f"  e.g. ({side}) \"{sub['text'].iloc[0][:110]}\"")
    print(f"\n  SD = {ok['score'].std():.2f}   minority side = {minority:.0%}   most common score = {modal:.0%}   "
          f"flagged {int(d['flag'].notna().sum())}/{len(d)}")
    print("  -> " + ("PASS: the model's own opinions split across personas." if passed else
                     "FAIL: " + ("one side dominates. " if minority < 0.25 else "")
                     + ("one score dominates." if modal > 0.50 else "")))
    return {"topic": topic, "pole_negative": neg, "pole_positive": pos, "sd": ok["score"].std(),
            "minority_share": minority, "modal_share": modal, "n_scored": len(ok), "passed": passed}


def main_natural(topics, n):
    print(f"NATURAL screening: {len(topics)} topic(s), {n} personas each, no assigned views "
          f"(about {2 * n + 1} calls per topic).")
    results = []
    try:
        for i, t in enumerate(topics, start=1):
            r = check_topic_natural(t, n, i)
            if r:
                results.append(r)
    except (DailyQuotaExceeded, TransientRetriesExhausted, FatalAPIError) as e:
        print("\nSTOPPED: " + str(e)[:300])
    if not results:
        return
    res = pd.DataFrame(results).sort_values(["passed", "minority_share"], ascending=[False, False])
    res.to_csv("topic_check_natural_results.csv", index=False)
    print("\n" + "=" * 78 + "\nSUMMARY (best first)\n" + "=" * 78)
    for _, r in res.iterrows():
        print(f"  {'PASS' if r['passed'] else 'FAIL'}  minority {r['minority_share']:.0%}  modal {r['modal_share']:.0%}  "
              f"SD {r['sd']:.2f}   {r['topic'][:90]}")
    print("\nSaved topic_check_natural_results.csv. Choose the PASS topic with the largest minority share,")
    print("and write it into PREREGISTRATION.md BEFORE running simulate.py.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("topics", nargs="*")
    ap.add_argument("--reps", type=int, default=2)
    ap.add_argument("--natural", action="store_true",
                    help="screen for topics where the model's OWN opinions split (no assigned views)")
    ap.add_argument("--n", type=int, default=24, help="personas per topic in --natural mode")
    args = ap.parse_args()
    if args.natural:
        main_natural(args.topics or NATURAL_CANDIDATE_TOPICS, args.n)
        return
    if find_placeholder_leaks():
        sys.exit("Prompt contains placeholder text; fix prompt_builder.py first.")
    topics = args.topics or CANDIDATE_TOPICS
    print(f"Screening {len(topics)} topic(s), {7 * args.reps} posts each (about {30 * args.reps // 2} calls per topic).")
    results = []
    try:
        for i, t in enumerate(topics, start=1):
            r = check_topic(t, args.reps, i)
            if r:
                results.append(r)
    except (DailyQuotaExceeded, TransientRetriesExhausted, FatalAPIError) as e:
        print("\nSTOPPED: " + str(e)[:300])
    if not results:
        return
    res = pd.DataFrame(results).sort_values(["passed", "asymmetry"], ascending=[False, True])
    res.to_csv("topic_check_results.csv", index=False)
    print("\n" + "=" * 78 + "\nSUMMARY (best first)\n" + "=" * 78)
    for _, r in res.iterrows():
        print(f"  {'PASS' if r['passed'] else 'FAIL'}  rho={r['spearman']:.2f}  -2/-3 -> {r['mean_assigned_neg']:+.2f}  "
              f"+2/+3 -> {r['mean_assigned_pos']:+.2f}   {r['topic'][:90]}")
    print("\nSaved topic_check_results.csv. Use a PASS topic (the one with the smallest asymmetry is best):")
    print("type it when simulate.py asks for the topic, or set DEFAULT_TOPIC in config.py.")


if __name__ == "__main__":
    main()
