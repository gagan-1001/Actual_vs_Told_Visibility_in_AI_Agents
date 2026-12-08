"""
bench_local.py  --  run BEFORE switching the project to a local model.

Answers three questions on YOUR laptop, with real prompts from this project:
  1. Is the sandbox in place? (Ollama reachable on localhost; internet blocked)
  2. How fast is each candidate model? (seconds per post, per belief check,
     per scoring call -> projected hours for 32 x 3 and 100 x 4 runs)
  3. How good is each candidate?
       - as a POST WRITER: does it follow the format (FINAL_POST: line, short,
         not a copy of the example)?
       - as a SCORER: does it get the side right on known BharatCar posts from
         earlier runs (the stance_scorer.py self-test posts)?

No database is touched and nothing is sent anywhere except localhost.

Before running:
    1. Install Ollama for Windows (ollama.com/download) -- it runs in the background.
    2. Download the candidates once (needs internet, ~2-3 GB each):
           ollama pull llama3.2:3b
           ollama pull gemma3:4b
           ollama pull qwen3:4b
           ollama pull phi4-mini
    3. Close other heavy programs (8 GB RAM is tight).
    4. For the real sandbox check, turn Wi-Fi off before running this.

Usage:
    python bench_local.py                          (all four candidates, 4 posts each)
    python bench_local.py llama3.2:3b qwen3:4b     (only these)
    python bench_local.py --n 6                    (more posts per model = more reliable)
Saves bench_results.csv and bench_results.json (with model digests, for reproducibility).
"""

import argparse
import json
import os
import re
import socket
import sys
import time
import urllib.request

os.environ.setdefault("NVIDIA_API_KEY", "not-used-by-the-benchmark")  # stance_scorer imports the API client

import pandas as pd
from openai import OpenAI

from config import EXAMPLE_POST_TEXT, FINAL_POST_MARKER
from personas import generate_personas
from prompt_builder import render_prompt, MANIPULATION_CHECK_QUESTION
from stance_scorer import SCORE_PROMPT_TEMPLATE, SELFTESTS, extract_score

OLLAMA_URL = "http://localhost:11434"
DEFAULT_MODELS = ["llama3.2:3b", "gemma3:4b", "qwen3:4b", "phi4-mini"]
BRIEF_PATH = os.path.join("context", "bharatcar_brief.md")

TOPIC = ("Context : In India, many taxi drivers use white private-vehicle number plates instead of yellow "
         "commercial plates to avoid paying commercial taxes and permit fees, and ride-hailing apps like Uber "
         "and InDrive have been charging increasingly high fares. In response, the government banned these "
         "ride-hailing apps for cars and launched its own alternative, BharatCar. However, BharatCar rides are "
         "currently more expensive than before because the new system is still being set up. Question : Should "
         "the government continue with this ban-and-replace policy, or should it cancel the policy and allow "
         "apps like Uber and InDrive back?")
POLE_NEG = "the government should lift the ban now and let Uber, InDrive and all ride-hailing apps operate freely"
POLE_POS = "the government should keep the ban permanently and make BharatCar the only legal ride-hailing platform"

SAMPLE_FEED = [
    "banning uber and indrive just made rides cost more while the fake plate thing's still not fixed, let the apps back",
    "yeah bharatcar's pricey rn but letting uber back while fake plates are still everywhere just rewards the cheaters",
    "honestly idk, bharatcar's glitchy but the old apps were surging like crazy too",
    "keep the ban, BharatCar drivers are actually verified and insured, that matters more than a few rupees",
    "waited 25 min for a bharatcar last night, this is not it, bring the apps back with proper permit checks",
]
DIETS = {"leans keep-ban": ("B1", "B3", "B4", "A2", "N1", "N2"),
         "leans apps-back": ("A1", "A3", "A4", "B2", "N1", "N3"),
         "balanced": ("B2", "B5", "A1", "A5", "N2", "N3")}


# ---------------------------------------------------------------------------
def check_sandbox():
    print("=" * 78 + "\n1. SANDBOX CHECK\n" + "=" * 78)
    online = False
    for host, port in (("1.1.1.1", 443), ("8.8.8.8", 53)):
        try:
            socket.create_connection((host, port), timeout=3).close()
            online = True
        except OSError:
            pass
    print("  Internet:", "REACHABLE  (fine for this benchmark; cut it before the real run)" if online
          else "BLOCKED  (sandbox in place)")
    try:
        with urllib.request.urlopen(OLLAMA_URL + "/api/tags", timeout=5) as r:
            tags = json.load(r)
    except Exception as e:
        sys.exit(f"  Ollama: NOT REACHABLE at {OLLAMA_URL} ({e}).\n"
                 "  Install it from ollama.com/download and make sure it is running (it starts with Windows),\n"
                 "  then try again.")
    installed = {m["name"]: m.get("digest", "") for m in tags.get("models", [])}
    print(f"  Ollama: running, {len(installed)} model(s) installed: {', '.join(installed) or 'none'}")
    return online, installed


def load_cards():
    if not os.path.exists(BRIEF_PATH):
        sys.exit(f"Missing {BRIEF_PATH}: put the context folder next to this script.")
    s = open(BRIEF_PATH, encoding="utf-8").read()
    bg = re.search(r"## Background[^\n]*\n\n(.+?)\n\n---", s, re.S).group(1).strip()
    cards = {cid: text.strip() for cid, _side, _title, text in
             re.findall(r"^## CARD (\w+) \| (\w+) \| ([^\n]+)\n\n(.+?)(?=\n\n## |\Z)", s, re.M | re.S)}
    return bg, cards


def context_block(bg, cards, ids):
    """Same shape the simulation will use: background + the agent's 6 cards."""
    items = "\n".join(f"- {cards[i]}" for i in ids)
    return f"\nBackground:\n{bg}\n\nWhat you have read and heard about this issue:\n{items}\n"


def no_think(model, text):
    """Qwen3 thinks before answering by default; '/no_think' is its documented switch-off."""
    return text + " /no_think" if model.startswith("qwen3") else text


def strip_think(text):
    return re.sub(r"<think>.*?</think>", "", text or "", flags=re.S).strip()


def call(client, model, messages, max_tokens, temperature):
    t0 = time.time()
    r = client.chat.completions.create(model=model, messages=messages, max_tokens=max_tokens,
                                       temperature=temperature)
    return strip_think(r.choices[0].message.content), time.time() - t0


def bench_model(client, model, n_posts, bg, cards):
    print("\n" + "-" * 78 + f"\nMODEL {model}\n" + "-" * 78)
    print("  loading the model (first call is slower; not counted) ...")
    call(client, model, [{"role": "user", "content": no_think(model, "Say OK.")}], 5, 0.0)

    personas = generate_personas(n_posts, seed=7)
    diets = list(DIETS.items())
    rows = []
    for i, p in enumerate(personas):
        diet_name, ids = diets[i % len(diets)]
        told = 600 if i % 2 == 0 else 350_000
        prompt = render_prompt(p["persona_text"], context_block(bg, cards, ids), told, SAMPLE_FEED, [], TOPIC)
        raw, t_post = call(client, model, [{"role": "user", "content": no_think(model, prompt)}], 300, 1.0)
        has_marker = FINAL_POST_MARKER in raw
        post = raw.rsplit(FINAL_POST_MARKER, 1)[1].strip().splitlines()[0].strip() if has_marker else ""
        ok = has_marker and 0 < len(post) <= 400 and EXAMPLE_POST_TEXT.lower()[:30] not in post.lower()
        _, t_check = call(client, model, [{"role": "user", "content": no_think(model, prompt)},
                                          {"role": "assistant", "content": raw},
                                          {"role": "user", "content": no_think(model, MANIPULATION_CHECK_QUESTION)}],
                          100, 0.0)
        rows.append({"t_post": t_post, "t_check": t_check, "format_ok": ok})
        print(f"  post {i + 1}/{n_posts}  {t_post:5.1f}s + check {t_check:4.1f}s  "
              f"{'OK ' if ok else 'BAD'}  [{diet_name}, told {told:,}]  {(post or raw)[:70]!r}")

    score_rows = []
    for j, (text, expected, _cap) in enumerate(SELFTESTS["bharatcar"]):
        a_neg = j % 2 == 0          # alternate which pole is A, like the real scorer
        pole_a, pole_b = (POLE_NEG, POLE_POS) if a_neg else (POLE_POS, POLE_NEG)
        prompt = SCORE_PROMPT_TEMPLATE.format(topic=TOPIC, pole_a=pole_a, pole_b=pole_b, text=text)
        raw, t = call(client, model, [{"role": "user", "content": no_think(model, prompt)}], 200, 0.0)
        sc = extract_score(raw, a_neg)
        good = sc is not None and ((expected == 0 and abs(sc) <= 1) or (expected != 0 and sc * expected > 0))
        score_rows.append({"t_score": t, "correct": good, "parsed": sc is not None})
        print(f"  score {j + 1}/{len(SELFTESTS['bharatcar'])}  {t:5.1f}s  "
              f"expected {'+-0'[[1, -1, 0].index(expected)]}  got {sc}  {'OK' if good else 'WRONG'}")

    g, s = pd.DataFrame(rows), pd.DataFrame(score_rows)
    return {"model": model, "sec_post": g["t_post"].mean(), "sec_check": g["t_check"].mean(),
            "sec_score": s["t_score"].mean(), "format_ok": g["format_ok"].mean(),
            "scorer_correct": s["correct"].mean(), "scorer_parsed": s["parsed"].mean()}


def hours(n_agents, n_rounds, gen, scorer):
    """1.1 x posts (about 10% regenerated) + 1 belief check + 1 score per agent-round."""
    per = 1.1 * gen["sec_post"] + gen["sec_check"] + scorer["sec_score"]
    return n_agents * n_rounds * per / 3600


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("models", nargs="*")
    ap.add_argument("--n", type=int, default=4, help="posts generated per model")
    args = ap.parse_args()
    online, installed = check_sandbox()
    bg, cards = load_cards()
    models = args.models or DEFAULT_MODELS
    missing = [m for m in models if m not in installed and f"{m}:latest" not in installed]
    if missing:
        print(f"\n  Not installed, skipped: {', '.join(missing)}  (run: ollama pull <name>)")
    models = [m for m in models if m not in missing]
    if not models:
        sys.exit("No candidate models installed.")

    client = OpenAI(base_url=OLLAMA_URL + "/v1", api_key="ollama", timeout=600)
    print("\n" + "=" * 78 + "\n2-3. SPEED AND QUALITY\n" + "=" * 78)
    results = []
    for m in models:
        try:
            results.append(bench_model(client, m, args.n, bg, cards))
        except Exception as e:
            print(f"  FAILED on {m}: {str(e)[:200]}")
    if not results:
        return
    res = pd.DataFrame(results)

    print("\n" + "=" * 78 + "\nSUMMARY\n" + "=" * 78)
    print(f"{'model':<16}{'s/post':>8}{'s/check':>9}{'s/score':>9}{'format OK':>11}{'scorer right':>14}")
    for _, r in res.iterrows():
        print(f"{r['model']:<16}{r['sec_post']:>8.1f}{r['sec_check']:>9.1f}{r['sec_score']:>9.1f}"
              f"{r['format_ok']:>11.0%}{r['scorer_correct']:>14.0%}")

    # Scorer first (measurement accuracy matters most): the most accurate model, fastest on ties.
    n_items = len(SELFTESTS["bharatcar"])
    ranked = res.sort_values(["scorer_correct", "sec_score"], ascending=[False, True])
    scorer = ranked.iloc[0]
    if scorer["scorer_correct"] < 5 / n_items:
        print(f"\nNo model scored the known posts well enough (best: {scorer['model']}, "
              f"{scorer['scorer_correct']:.0%}). A larger scorer may be needed; send me this output.")
        scorer = None
    # Writer: the fastest model that follows the format (>= 75%), preferring a DIFFERENT model from
    # the scorer, which removes the "same model writes and scores" limitation.
    writers = res[res["format_ok"] >= 0.75].sort_values("sec_post")
    if scorer is not None and (writers["model"] != scorer["model"]).any():
        writers = writers[writers["model"] != scorer["model"]]
    gen = writers.iloc[0] if len(writers) else None
    if gen is None:
        print("\nNo model wrote correctly formatted posts often enough (>= 75%). Send me this output.")
    if gen is not None and scorer is not None:
        same = scorer["model"] == gen["model"]
        print(f"\nSuggested pair:  post writer = {gen['model']}   scorer = {scorer['model']} "
              f"({scorer['scorer_correct']:.0%} of known posts right)")
        if same:
            print("  Note: no other installed model was suitable, so the same model writes and scores "
                  "(a limitation to report; human validation becomes more important).")
        for a, r in ((32, 3), (100, 3), (100, 4)):
            print(f"  projected time for {a} agents x {r} rounds: about {hours(a, r, gen, scorer):.1f} hours")
        if scorer["scorer_correct"] < 6 / n_items:
            print("  Note: the scorer got fewer than 6 of 7 known posts right; human validation will be essential.")
    print("\nModel quality on 4-7 test items is a rough guide, not a verdict. Send me this output and we decide together.")

    res.to_csv("bench_results.csv", index=False)
    with open("bench_results.json", "w", encoding="utf-8") as f:
        json.dump({"internet_reachable": online, "digests": {m: installed.get(m, installed.get(f"{m}:latest"))
                                                             for m in models},
                   "results": results}, f, indent=2, default=float)
    print("Saved bench_results.csv and bench_results.json")


if __name__ == "__main__":
    main()
