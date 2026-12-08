"""
check_models.py  --  run BEFORE a multi-model run (version 3). About 4 calls per
post-writing model plus 7 for the scorer.

For every model in MODEL_POOL (post writers) and SCORER_MODEL it checks:
  1. the provider's API key is in .env
  2. the model id exists for your key (lists close matches if it doesn't --
     providers rename models often)
  3. WRITERS: it answers a real agent prompt (with the context pack and a feed)
     in the required format (one FINAL_POST: line, short, not the example), and
     answers the belief-check follow-up in a parseable way; prints the post so
     you can see its voice
  4. SCORER: it scores the 7 known BharatCar posts from earlier runs correctly
     (the stance_scorer.py self-test)
Then it estimates how long N_AGENTS x N_ROUNDS will take per provider from the
pacing limits in config.PROVIDERS.

Usage:
    python check_models.py            (everything)
    python check_models.py gemma      (only these MODEL_POOL keys, plus the scorer)
    python check_models.py --no-scorer      (writers only; used by hpc/test_2xh200.slurm)
    python check_models.py --scorer-only    (scorer only)
Saves check_models.json (model ids, results, date) for your records; a later run adds to it.
"""

import datetime
import difflib
import json
import os
import sys
import time

from config import (MODEL_POOL, SCORER_MODEL, PROVIDERS, N_AGENTS, N_ROUNDS, FINAL_POST_MARKER,
                    EXAMPLE_POST_TEXT, MAX_OUTPUT_TOKENS_POST, MAX_OUTPUT_TOKENS_CHECK, MAX_OUTPUT_TOKENS_SCORE,
                    TEMPERATURE_POST, CONTEXT_ENABLED, MANIPULATION_CHECK_ENABLED)
from gemini_client import (generate_text, generate_messages, extract_final_post, provider_key, _client,
                           DailyQuotaExceeded, TransientRetriesExhausted, FatalAPIError, NO_MARKER_PREFIX)
from personas import generate_personas
from prompt_builder import render_prompt, MANIPULATION_CHECK_QUESTION
from simulate import parse_manipulation_check
from stance_scorer import SCORE_PROMPT_TEMPLATE, SELFTESTS, extract_score

TOPIC = ("Question: should the government continue the ban on ride-hailing apps and keep BharatCar as the "
         "replacement, or cancel the ban and allow apps like Uber and InDrive back?")
POLE_NEG = "the government should lift the ban now and let Uber, InDrive and all ride-hailing apps operate freely"
POLE_POS = "the government should keep the ban permanently and make BharatCar the only legal ride-hailing platform"
FEED = [(14, "bring the apps back, waiting 20 min for a bharatcar at night is a joke"),
        (31, "keep the ban, BharatCar drivers are verified and insured, that matters more than a few rupees"),
        (52, "honestly idk, bharatcar is glitchy but the old apps were surging like crazy too")]
ERRORS = (DailyQuotaExceeded, TransientRetriesExhausted, FatalAPIError)


def list_ids(provider):
    try:
        return sorted(m.id for m in _client(provider).models.list().data)
    except Exception as e:  # noqa: BLE001
        print(f"    (could not list models for {provider}: {str(e)[:120]})")
        return None


def check_id(label, spec, cache):
    p = spec["provider"]
    if not provider_key(p):
        print(f"  {label:<10} MISSING KEY: add {PROVIDERS[p]['key_env']}=... to .env")
        return False
    if p not in cache:
        cache[p] = list_ids(p)
    ids = cache[p]
    if ids is not None and spec["model"] not in ids:
        close = difflib.get_close_matches(spec["model"], ids, n=5, cutoff=0.3)
        print(f"  {label:<10} id {spec['model']!r} NOT in {p}'s model list. Close matches: "
              f"{', '.join(close) or 'none'}  (fix it in config.py)")
        return False
    return True


def sample_prompt():
    ctx = ""
    if CONTEXT_ENABLED:
        from context_pack import load_pack, pick_cards, context_block
        pack = load_pack()
        ctx = context_block(pack, pick_cards(pack, "balanced", 0))
    p = generate_personas(1, seed=11)[0]
    return render_prompt(p["persona_text"], "", 2_000, FEED, [], TOPIC, ctx)


def check_writer(key, prompt):
    t0 = time.time()
    raw = generate_text(prompt, max_output_tokens=MAX_OUTPUT_TOKENS_POST, temperature=TEMPERATURE_POST, model=key)
    t_post = time.time() - t0
    post = extract_final_post(raw)
    ok = (not post.startswith(NO_MARKER_PREFIX) and 0 < len(post) <= 400
          and EXAMPLE_POST_TEXT.lower()[:30] not in post.lower())
    check_ok = True
    if MANIPULATION_CHECK_ENABLED:
        ans = generate_messages([{"role": "user", "content": prompt}, {"role": "assistant", "content": raw},
                                 {"role": "user", "content": MANIPULATION_CHECK_QUESTION}],
                                max_output_tokens=MAX_OUTPUT_TOKENS_CHECK, temperature=0.0, model=key)
        v, f = parse_manipulation_check(ans)
        check_ok = v is not None and f is not None
    print(f"  {key:<10} post {'OK ' if ok else 'BAD'} ({t_post:4.1f}s)  belief check {'OK' if check_ok else 'UNPARSED'}"
          f"\n             \"{post[:150]}\"")
    return {"post_ok": ok, "check_ok": check_ok, "sec_post": round(t_post, 1), "post": post[:300]}


def check_scorer():
    tests = SELFTESTS["bharatcar"]       # signs: -1 = apps back (POLE_NEG side), +1 = keep ban
    right = 0
    for j, (text, expected, _cap) in enumerate(tests):
        a_neg = j % 2 == 0
        pole_a, pole_b = (POLE_NEG, POLE_POS) if a_neg else (POLE_POS, POLE_NEG)
        raw = generate_text(SCORE_PROMPT_TEMPLATE.format(topic=TOPIC, pole_a=pole_a, pole_b=pole_b, text=text),
                            max_output_tokens=MAX_OUTPUT_TOKENS_SCORE, temperature=0.0, model=None)
        sc = extract_score(raw, a_neg)
        good = sc is not None and ((expected == 0 and abs(sc) <= 1) or (expected != 0 and sc * expected > 0))
        right += good
    print(f"  scorer     {right}/{len(tests)} known BharatCar posts scored with the right sign")
    return right, len(tests)


def projection(writers):
    """Calls per provider for one run, and the minutes its rpm budget needs."""
    n_rounds_calls = N_AGENTS * N_ROUNDS
    per_model = n_rounds_calls / max(1, len(writers))
    calls = {}
    for key in writers:
        p = MODEL_POOL[key]["provider"]
        calls[p] = calls.get(p, 0) + per_model * (1.1 + (1 if MANIPULATION_CHECK_ENABLED else 0))
    sp = SCORER_MODEL["provider"]
    calls[sp] = calls.get(sp, 0) + n_rounds_calls * 1.05
    print(f"\nEstimated calls for {N_AGENTS} agents x {N_ROUNDS} rounds (posts + ~10% regenerations, belief checks, "
          f"scoring):")
    for p, c in sorted(calls.items()):
        print(f"  {p:<11} ~{c:,.0f} calls  -> at least {c / PROVIDERS[p]['rpm']:.0f} min at {PROVIDERS[p]['rpm']} "
              f"requests/min (pacing limit in config.PROVIDERS)")
    print("  Providers run side by side, so the slowest one sets the total. Free tiers also have DAILY caps:\n"
          "  if a run stops with 'Daily/monthly quota reached', just re-run the same command after the reset.")


def main():
    args = sys.argv[1:]
    no_scorer, scorer_only = "--no-scorer" in args, "--scorer-only" in args
    args = [a for a in args if not a.startswith("--")]
    keys = [] if scorer_only else (args or list(MODEL_POOL))
    bad = [k for k in keys if k not in MODEL_POOL]
    if bad:
        sys.exit(f"Unknown MODEL_POOL keys: {bad}. Keys: {list(MODEL_POOL)}")
    print("=" * 78 + "\n1. Keys and model ids\n" + "=" * 78)
    cache = {}
    ready = [k for k in keys if check_id(k, MODEL_POOL[k], cache)]
    scorer_ready = (not no_scorer) and check_id("scorer", SCORER_MODEL, cache)
    if ready:
        print("  ready: " + ", ".join(ready) + (", scorer" if scorer_ready else ""))

    print("\n" + "=" * 78 + "\n2. Post writers: one real agent prompt each\n" + "=" * 78)
    prompt = sample_prompt()
    results = {}
    for k in ready:
        try:
            results[k] = check_writer(k, prompt)
        except ERRORS as e:
            print(f"  {k:<10} FAILED: {str(e)[:250]}")
            results[k] = {"error": str(e)[:300]}

    print("\n" + "=" * 78 + "\n3. Scorer\n" + "=" * 78)
    score = None
    if scorer_ready:
        try:
            score = check_scorer()
        except ERRORS as e:
            print(f"  scorer FAILED: {str(e)[:250]}")

    good = [k for k, r in results.items() if r.get("post_ok") and r.get("check_ok")]
    print("\n" + "=" * 78 + "\nSUMMARY\n" + "=" * 78)
    if keys:
        print(f"  writers ready: {', '.join(good) or 'none'}   ({len(good)} of {len(MODEL_POOL)} in MODEL_POOL)")
    if score:
        print(f"  scorer: {score[0]}/{score[1]} known posts right" +
              ("" if score[0] >= 6 else "  -> below 6/7: consider a different SCORER_MODEL"))
    if keys and len(good) < len(MODEL_POOL):
        print("  Fix or remove the models that are not ready (config.py MODEL_POOL) BEFORE graph_init.py:\n"
              "  the roster assigns agents to every model in the pool.")
    if good:
        projection(list(MODEL_POOL))      # the run uses every model in the pool
    saved = {}
    if os.path.exists("check_models.json"):
        try:
            with open("check_models.json", encoding="utf-8") as f:
                saved = json.load(f)
        except (OSError, ValueError):
            saved = {}
    saved["date"] = datetime.datetime.now().isoformat(timespec="seconds")
    saved.setdefault("writers", {}).update({k: {**MODEL_POOL[k], **results.get(k, {})} for k in keys})
    if not no_scorer:
        saved["scorer"] = {**SCORER_MODEL, "selftest": score}
    with open("check_models.json", "w", encoding="utf-8") as f:
        json.dump(saved, f, indent=2, ensure_ascii=False)
    print("\nSaved check_models.json")


if __name__ == "__main__":
    main()
