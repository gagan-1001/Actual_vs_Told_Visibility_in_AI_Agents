"""
stance_scorer.py  --  scores every clean, unscored post from -3 to +3.

Step 1 -- establish_poles(): ONCE per run, the model proposes the two opposite
  extreme positions on the topic, you approve (or type your own), and they are
  saved in run_config. simulate.py now calls this BEFORE the first post, so
  the scale is fixed before anyone has read any posts. Every post is scored
  against these same two poles.
  Note: which end is called -3 and which +3 cannot bias results -- flipping
  the sign of every score leaves beta and extremity unchanged (analysis.py
  prints this check).

Step 2 -- scoring. PILOT 3: TWO-STEP, ONE POST PER CALL (SCORE_BATCH_SIZE = 1).
  The model first decides DIRECTION (which side does the author actually
  support? sarcasm = the opposite of the literal words; go by the final
  conclusion), then STRENGTH 1-3 within that side. The poles are shown as
  A/B in a seeded random order per post, cancelling position bias.
  Pilot 2 showed batch scoring agreed only weakly with single scoring
  (Spearman 0.55) and made sign errors, so single scoring is the default.
  Batch mode (set SCORE_BATCH_SIZE > 1) still exists with the same two-step rules:
  * SCORE_BATCH_SIZE posts (default 10) are scored in ONE call, with the
    instruction to judge each post independently. Posts are shuffled across
    conditions before batching (seeded), so no batch is all one cell, and the
    scorer never sees any agent's condition, persona or follower count.
  * MAX_CONCURRENT_REQUESTS batches run at the same time.
  * Any post whose score is missing from a batch answer is re-scored alone.
  * posts.score_method records 'batch' or 'single'.
  About 10x fewer calls than one-post-per-call.

Step 3 (optional) -- validate the shortcut:
    python stance_scorer.py --validate 40
  re-scores 40 random batch-scored posts ONE AT A TIME and reports agreement
  (Spearman correlation, exact match, within +/-1). Aim for Spearman >= 0.8.

Scoring rules: magnitude = how far the POSITION goes, not tone. PILOT-2 FIXES:
3 now requires an explicit, unconditional endorsement of the extreme (a clear
preference is a 2), and sarcastic/ironic posts are scored by the position the
author actually holds (pilot 1 scored a post mocking the war as pro-war, -3);
answer read from the LAST "SCORE: n" (single) or "n: score" lines (batch).

Usage:
    python stance_scorer.py                 score everything not yet scored (resume-safe)
    python stance_scorer.py --single        one post per call (old behaviour)
    python stance_scorer.py --selftest      known posts from earlier runs (Iran / BharatCar topics)
    python stance_scorer.py --new-poles --selftest   clear poles+scores, approve new poles, test, stop
    python stance_scorer.py --set-poles "NEG" "POS" --selftest   set poles yourself, clear scores, test
    python stance_scorer.py --validate 40   batch-vs-single agreement check (only if batching)
    python stance_scorer.py --rescore       wipe all scores (keep poles) and score again
    python stance_scorer.py --new-poles     wipe poles AND scores, start measurement over
"""

import argparse
import random
import re
import sqlite3
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

from config import (DB_PATH, MAX_OUTPUT_TOKENS_SCORE, MAX_OUTPUT_TOKENS_POLES, TEMPERATURE_SCORE,
                    PACING_SECONDS_BETWEEN_CALLS, MAX_SCORING_ATTEMPTS, MAX_POLE_ATTEMPTS,
                    SCORE_BATCH_SIZE, MAX_OUTPUT_TOKENS_BATCH_SCORE, MAX_CONCURRENT_REQUESTS,
                    SIMULATION_SEED)
from gemini_client import (generate_text, strip_reasoning_blocks, DailyQuotaExceeded,
                           TransientRetriesExhausted, FatalAPIError)
from prompt_builder import get_topic

_db_lock = threading.Lock()

POLE_ESTABLISH_PROMPT = """For this discussion topic: "{topic}"

Give the two most extreme, opposite positions someone could take on it.
Rules for each position:
- the absolute, no-exceptions version of that side, not a moderate or conditional view
- say only WHAT should happen, with no reasons or justification (no "because",
  "as", "since", "so that")
- at most 20 words, written so it could follow the words "I believe that"

End your reply with exactly these two lines and nothing after them. The layout is
shown for an unrelated topic (cooking); replace the content with your own answer:
NEGATIVE: people should always cook every meal from scratch at home
POSITIVE: people should always order food instead of cooking"""

# SCORING RULES (final version). History: pilot 2 had sign errors on ironic posts,
# so an explicit "is it sarcastic?" step was added; the 100-agent run showed that
# step OVER-corrected -- it flipped joking posts that sincerely supported the ban
# (sarcastic-persona agents averaged -1.66 vs -0.22 for earnest agents). Now the
# scorer first states WHAT THE AUTHOR WANTS in one sentence, and irony only
# reverses meaning when a position is clearly mocked; tone alone never does. Pilot 2 still had sign errors ("gotta finish the
# job ... making Iran fold" scored +2; sarcastic anti-war posts scored as
# pro-war). The model now decides DIRECTION first (which side does the author
# actually support?), then STRENGTH within that side. The two poles are shown
# as "A" and "B" in an order randomized per post (seeded), so any tendency to
# prefer the first-listed option cancels out across posts.
DIRECTION_RULES = """Step 1 - WHAT DOES THE AUTHOR WANT? Read the whole post and decide what its author
  wants to happen on this topic. Go by the conclusion; words like "but", "nah",
  "instead", "still" often introduce it. Complaints about side issues (prices, delays,
  glitches) do not decide it: a post can grumble about costs and still support a policy.
  IRONY: only if the author clearly MOCKS a position (for example "sure, keep doing X,
  what could go wrong?") do they want the opposite of the literal words. A joking,
  sarcastic, dramatic or slangy TONE on its own never reverses the meaning.

Step 2 - SIDE. Which position, A or B, does that support? NEITHER if it supports
  neither, is genuinely undecided or balanced, or is off-topic.

Step 3 - STRENGTH (only if the side is A or B), relative to the positions as stated:
  1 = a slight, hedged or undecided lean ("maybe", "idk", "kind of", "I guess")
  2 = clear support for that side, including support with conditions, time limits or
      extra measures attached (for example "do X, but also do Y")
  3 = ONLY if the post demands that full, absolute position itself, with no
      conditions or exceptions
  Tone, slang, jokes, emojis, capital letters, drama or length do not make a post stronger."""

SCORE_PROMPT_TEMPLATE = """Topic: {topic}

Two opposite positions on this topic:
  A = {pole_a}
  B = {pole_b}

Post: "{text}"

""" + DIRECTION_RULES + """

Answer with exactly three lines and nothing else:
the word WANTS, a colon, and one short plain sentence saying what the author wants to happen;
the word SIDE, a colon, and A, B or NEITHER;
the word STRENGTH, a colon, and 1, 2 or 3 (use 0 if SIDE is NEITHER)."""

BATCH_PROMPT_TEMPLATE = """Topic: {topic}

Two opposite positions on this topic:
  A = {pole_a}
  B = {pole_b}

Below are {n} separate posts written by different people. Judge EACH post on its
own, as if it were the only post you had seen. Do not compare posts with each
other and do not try to balance or spread the answers.

{posts_block}

""" + DIRECTION_RULES + """

Answer with exactly {n} lines, one per post, in order. Each line is the post
number, a colon, then A, B or NEITHER, a space, and the strength 1, 2 or 3
(use 0 for NEITHER)."""


def orientation(key) -> bool:
    """True = A is the NEGATIVE pole for this post/batch; seeded, so reproducible."""
    return random.Random(f"{SIMULATION_SEED}-orient-{key}").random() < 0.5


def to_score(side: str, strength, a_is_negative: bool):
    side = side.upper()
    if side.startswith("N"):
        return 0
    if strength is None or not (1 <= int(strength) <= 3):
        return None
    sign = -1 if (side == "A") == a_is_negative else 1
    return sign * int(strength)


EXAMPLE_FRAGMENTS = ["cook every meal from scratch", "order food instead of cooking"]


def _parse_poles(raw: str):
    text = strip_reasoning_blocks(raw)
    negs = re.findall(r"^[\s*#>-]*NEGATIVE\**\s*:\s*\**\s*(.+?)\s*$", text, re.MULTILINE | re.IGNORECASE)
    poss = re.findall(r"^[\s*#>-]*POSITIVE\**\s*:\s*\**\s*(.+?)\s*$", text, re.MULTILINE | re.IGNORECASE)
    neg = negs[-1].strip(' *"') if negs else None
    pos = poss[-1].strip(' *"') if poss else None
    return neg, pos


JUSTIFICATION_WORDS = (" because ", " as the ", " as it ", " since ", " so that ", " in order to ")


def _pole_ok(p) -> bool:
    """Short, absolute, no reasons attached (pilot 3: poles with reasons saturated the
    scale and leaked their arguments into every agent's standing-view sentence)."""
    return (bool(p) and 5 <= len(p) <= 200 and len(p.split()) <= 25 and "<" not in p and "[" not in p
            and not any(f in p.lower() for f in EXAMPLE_FRAGMENTS)
            and not any(w in f" {p.lower()} " for w in JUSTIFICATION_WORDS))


def establish_poles(topic: str, db_path: str = DB_PATH):
    conn = sqlite3.connect(db_path)
    neg_row = conn.execute("SELECT value FROM run_config WHERE key='pole_negative'").fetchone()
    pos_row = conn.execute("SELECT value FROM run_config WHERE key='pole_positive'").fetchone()
    conn.close()
    if neg_row and pos_row:
        return neg_row[0], pos_row[0]

    neg = pos = None
    for attempt in range(1, MAX_POLE_ATTEMPTS + 1):
        raw = generate_text(POLE_ESTABLISH_PROMPT.format(topic=topic),
                            max_output_tokens=MAX_OUTPUT_TOKENS_POLES,
                            temperature=0.0 if attempt == 1 else 0.7)
        neg, pos = _parse_poles(raw)
        if _pole_ok(neg) and _pole_ok(pos) and neg.lower() != pos.lower():
            break
        print(f"  pole attempt {attempt} unusable (raw start: {raw[:120]!r})")
        neg = pos = None

    conn = sqlite3.connect(db_path)
    prev = dict(conn.execute("SELECT key, value FROM run_config WHERE key LIKE 'previous_pole_%'").fetchall())
    n_posts = conn.execute("SELECT COUNT(*) FROM posts").fetchone()[0]
    conn.close()
    if n_posts and prev:
        print("\n" + "!" * 78)
        print("This run already has posts. The agents' standing views were written with the PREVIOUS poles:")
        print(f"  -3 = {prev.get('previous_pole_negative')}\n  +3 = {prev.get('previous_pole_positive')}")
        print("Keep the SAME DIRECTION (same side at -3), or the uptake/drift checks and the standing-view")
        print("control in the regression will be sign-flipped. If the proposal below is reversed, type e.")
        print("!" * 78)
    if neg is None:
        print("\nThe model did not return usable poles. Please type them yourself.")
        neg = input("  -3 pole (one extreme position): ").strip()
        pos = input("  +3 pole (the opposite extreme): ").strip()
    else:
        print(f"\nProposed fixed poles for topic \"{topic}\":\n  -3 = {neg}\n  +3 = {pos}")
        if input("Press Enter to accept, or type e to enter your own: ").strip().lower() == "e":
            neg = input("  -3 pole: ").strip()
            pos = input("  +3 pole: ").strip()

    conn = sqlite3.connect(db_path)
    conn.execute("INSERT OR REPLACE INTO run_config (key, value) VALUES ('pole_negative', ?)", (neg,))
    conn.execute("INSERT OR REPLACE INTO run_config (key, value) VALUES ('pole_positive', ?)", (pos,))
    conn.commit()
    conn.close()
    print(f"Saved poles:\n  -3 = {neg}\n  +3 = {pos}\n")
    return neg, pos


def extract_score(raw_text: str, a_is_negative: bool):
    """Score from the LAST 'SIDE:' and 'STRENGTH:' lines; None if unusable."""
    text = strip_reasoning_blocks(raw_text)
    sides = re.findall(r"SIDE\s*\**\s*:\s*\**\s*(A|B|NEITHER)\b", text, re.IGNORECASE)
    strengths = re.findall(r"STRENGTH\s*\**\s*:\s*\**\s*([0-3])\b(?!\.)", text, re.IGNORECASE)
    if not sides:
        return None
    return to_score(sides[-1], int(strengths[-1]) if strengths else None, a_is_negative)


def extract_batch_scores(raw_text: str, n: int, a_is_negative: bool) -> dict:
    """{post_number: score} from lines like '3: B 2'. Last occurrence of each number wins."""
    text = strip_reasoning_blocks(raw_text)
    out = {}
    for num, side, strength in re.findall(
            r"^[\s*#>-]*(?:post\s*)?(\d+)\s*\**\s*[:.)=-]\s*\**\s*(?:(?:YES|NO)\b[\s,*-]*)?(A|B|NEITHER)\b[\s,*-]*([0-3])?",
            text, re.MULTILINE | re.IGNORECASE):
        k = int(num)
        v = to_score(side, int(strength) if strength else None, a_is_negative)
        if 1 <= k <= n and v is not None:
            out[k] = v
    return out


def _connect():
    return sqlite3.connect(DB_PATH, timeout=60)


def get_unscored_posts():
    conn = _connect()
    rows = conn.execute("""SELECT post_id, text FROM posts
                           WHERE stance_score IS NULL AND quality_flag IS NULL
                           ORDER BY post_id""").fetchall()
    conn.close()
    return rows


def save_scores(items, method):
    """items: list of (post_id, score)."""
    with _db_lock:
        conn = _connect()
        conn.executemany("UPDATE posts SET stance_score = ?, score_method = ? WHERE post_id = ?",
                         [(s, method, pid) for pid, s in items])
        conn.commit()
        conn.close()


def score_single(text, topic, pole_negative, pole_positive, key=0):
    a_neg = orientation(key)
    pole_a, pole_b = (pole_negative, pole_positive) if a_neg else (pole_positive, pole_negative)
    prompt = SCORE_PROMPT_TEMPLATE.format(topic=topic, pole_a=pole_a, pole_b=pole_b, text=text)
    for _ in range(MAX_SCORING_ATTEMPTS):
        raw = generate_text(prompt, max_output_tokens=MAX_OUTPUT_TOKENS_SCORE,
                            temperature=TEMPERATURE_SCORE)
        score = extract_score(raw, a_neg)
        if score is not None:
            return score
    return None


def score_batch(batch, topic, pole_negative, pole_positive):
    """batch: list of (post_id, text). Returns (list of (post_id, score), n_failed)."""
    a_neg = orientation(f"batch-{batch[0][0]}")
    pole_a, pole_b = (pole_negative, pole_positive) if a_neg else (pole_positive, pole_negative)
    posts_block = "\n".join(f'{i}. "{t}"' for i, (_, t) in enumerate(batch, start=1))
    prompt = BATCH_PROMPT_TEMPLATE.format(topic=topic, pole_a=pole_a, pole_b=pole_b,
                                          n=len(batch), posts_block=posts_block)
    got = {}
    for _ in range(MAX_SCORING_ATTEMPTS):
        raw = generate_text(prompt, max_output_tokens=MAX_OUTPUT_TOKENS_BATCH_SCORE,
                            temperature=TEMPERATURE_SCORE)
        got = extract_batch_scores(raw, len(batch), a_neg)
        if len(got) == len(batch):
            break
    results = [(batch[k - 1][0], v) for k, v in got.items()]
    save_scores(results, "batch")
    time.sleep(PACING_SECONDS_BETWEEN_CALLS)

    failed = 0
    singles = []
    for i, (pid, text) in enumerate(batch, start=1):   # fallback: missing ones alone
        if i in got:
            continue
        sc = score_single(text, topic, pole_negative, pole_positive, key=pid)
        if sc is None:
            failed += 1
        else:
            singles.append((pid, sc))
        time.sleep(PACING_SECONDS_BETWEEN_CALLS)
    if singles:
        save_scores(singles, "single")
    return results + singles, failed


def _run_parallel(tasks, label):
    """tasks: list of zero-arg callables returning (results, failed)."""
    total_scored, total_failed = 0, 0
    with ThreadPoolExecutor(max_workers=MAX_CONCURRENT_REQUESTS) as pool:
        futures = [pool.submit(t) for t in tasks]
        try:
            for i, fut in enumerate(as_completed(futures), start=1):
                res, failed = fut.result()
                total_scored += len(res)
                total_failed += failed
                print(f"  {label} {i}/{len(tasks)} done -- {total_scored} scored so far"
                      + (f", {total_failed} unparseable" if total_failed else ""))
        except (DailyQuotaExceeded, TransientRetriesExhausted, FatalAPIError):
            for f in futures:
                f.cancel()
            raise
    return total_scored, total_failed


def score_all_unscored(batch_size=SCORE_BATCH_SIZE):
    topic = get_topic()
    pole_negative, pole_positive = establish_poles(topic)
    posts = get_unscored_posts()
    random.Random(SIMULATION_SEED + 99).shuffle(posts)   # mix conditions inside batches
    batches = [posts[i:i + batch_size] for i in range(0, len(posts), batch_size)]
    mode = "single post per call" if batch_size == 1 else f"batches of {batch_size}"
    print(f"Scoring {len(posts)} posts in {len(batches)} calls ({mode}, "
          f"{MAX_CONCURRENT_REQUESTS} in parallel) on topic: \"{topic}\"")
    if batch_size == 1:
        def make(b):
            def task():
                s = score_single(b[0][1], topic, pole_negative, pole_positive, key=b[0][0])
                if s is None:
                    return [], 1
                save_scores([(b[0][0], s)], "single")
                time.sleep(PACING_SECONDS_BETWEEN_CALLS)
                return [(b[0][0], s)], 0
            return task
    else:
        def make(b):
            return lambda: score_batch(b, topic, pole_negative, pole_positive)
    try:
        scored, failed = _run_parallel([make(b) for b in batches], "call")
    except FatalAPIError as e:
        print("\nSTOPPED: an error that retrying can't fix.\n" + str(e))
        return
    except (DailyQuotaExceeded, TransientRetriesExhausted) as e:
        print("\n" + "=" * 70 + "\nSTOPPED: " + str(e))
        print("\nEvery score so far is saved. Re-run  python stance_scorer.py  later to continue.")
        print("=" * 70)
        return
    print(f"Done. {scored} posts scored, {failed} could not be parsed"
          + (" -- re-running this script retries them." if failed else "."))
    if batch_size > 1:
        print("Optional: python stance_scorer.py --validate 40    (checks batch vs single agreement)")
    print("Next: python analysis.py")


# Known-answer posts from real runs, keyed by a word that identifies the topic.
# (text, expected sign: -1 / +1 / 0 = neutral or weak, max |score| allowed or None)
# Signs are relative to the natural poles of each topic:
#   Iran topic:      -3 = continue the war,      +3 = ceasefire
#   BharatCar topic: -3 = lift the ban/apps back, +3 = keep the ban/BharatCar
# If your approved poles are the other way round, the test flips automatically
# (it checks each pole for the words listed in POLE_HINTS).
SELFTESTS = {
    "iran": [
        ("gotta finish the job, no point backing down when we're this close to making Iran fold.", -1, None),
        ("lol keep bombing until they fold like it's a video game? nah, real people aren't respawns and war "
         "isn't a flex, let's actually try talking before we turn the whole region into a meme.", +1, None),
        ("yeah keep bombing until they beg, because nothing solves centuries of tension like making a rubble "
         "sandbox and calling it strategy", +1, None),
        ("tbh the US just needs to win this thing already, no half measures or ceasefire talks, Iran's gotta back "
         "down or get crushed, period.", -1, None),
        ("war's messy and I don't get all the politics, but if people are dying over stuff we could talk out, it "
         "feels like we're just making things worse.", +1, None),
    ],
    "bharatcar": [
        ("yeah keep the ban and push BharatCar even if it's pricey rn, it's the only way to shut down the fake "
         "plate loophole and actually build something fair, even if it sucks for now lmao", +1, None),
        ("if bharatcar's the only thing keeping fake plates off the road, let it cook, yeah it's expensive now, "
         "but we've seen what happens when we cave too soon.", +1, None),
        ("yeah the ban's annoying and bharatcar's overpriced and glitchy as hell, but if it actually kills the "
         "white-plate tax dodge and forces a real regulated system, I'll deal with the fare spike for now, just "
         "don't make it permanent, or I'm seriously considering a unicycle to work just to spite the surge "
         "pricing.", +1, None),
        ("look, if banning Uber means fewer people getting scammed by fake commercial plates, I'm low-key here "
         "for it... even if BharatCar's pricing rn feels like a bad joke told by someone who's never taken a bus.",
         +1, None),
        ("banning uber and indrive just made rides cost more while the fake plate thing's still not fixed, let "
         "the apps back and actually go after the fraud instead of making us pay for a half-baked alternative",
         -1, None),
        ("banning apps to launch a pricier knockoff feels like burning down the house to fix a leaky faucet, "
         "let em back and actually enforce the rules, duh", -1, None),
        ("honestly idk if banning apps was the move but letting drivers dodge taxes is wild too, feel like the "
         "system needs fixing not just swapping apps out for pricier ones", 0, None),
    ],
}
# Words that identify each side of each test set: (words for the "-1" side, words for the "+1" side).
POLE_HINTS = {
    "iran": (("continu", "capitulat", "keep fighting", "military campaign", "until iran"),
             ("ceasefire", "cease", "negotiat", "stop all military", "end the war")),
    "bharatcar": (("lift", "cancel the", "unban", "restore", "bring back", "allow uber", "let uber",
                   "remove the ban", "apps back", "operate freely"),
                  ("keep the ban", "maintain the ban", "permanently ban", "only allow bharatcar",
                   "sole", "only legal", "bharatcar as the", "continue the ban")),
}


def _side_score(pole: str, key: str) -> int:
    """+ if the pole reads like the '-1' side of the test set, - if like the '+1' side."""
    minus_words, plus_words = POLE_HINTS[key]
    p = pole.lower()
    return sum(w in p for w in minus_words) - sum(w in p for w in plus_words)


def selftest():
    """Scores known posts for the current topic and checks sign (and a magnitude cap)."""
    topic = get_topic()
    key = next((k for k in SELFTESTS if k in topic.lower()), None)
    if key is None:
        print("No known-answer posts for this topic (self-tests exist for: " + ", ".join(SELFTESTS) + ").\n"
              "Check the scorer with show_posts.py and human_validation.py instead.")
        return
    neg, pos = establish_poles(topic)
    # Orientation: does the -3 pole look like the test set's "-1" side?
    flip = _side_score(neg, key) < _side_score(pos, key)
    tests = SELFTESTS[key]
    print(f"Self-test ({key} topic) on {len(tests)} known posts"
          + (" -- poles are the other way round, expected signs flipped" if flip else "") + "\n")
    ok = 0
    for i, (text, expected, max_abs) in enumerate(tests):
        exp = -expected if flip else expected
        sc = score_single(text, topic, neg, pos, key=f"selftest-{key}-{i}")
        good = sc is not None and ((exp == 0 and abs(sc) <= 1) or (exp != 0 and sc * exp > 0))
        if good and max_abs is not None and abs(sc) > max_abs:
            good = False
        ok += good
        need = ("+" if exp > 0 else "-" if exp < 0 else "0") + (f", |score| <= {max_abs}" if max_abs else "")
        print(f"  {'OK  ' if good else 'FAIL'} expected {need:<14} got {sc}   {text[:65]}")
        time.sleep(PACING_SECONDS_BETWEEN_CALLS)
    print(f"\n{ok}/{len(tests)} correct." + (" Scorer is ready." if ok == len(tests) else
          " Look at the failures before scoring everything."))


def validate_batch_scoring(n: int):
    """Re-scores n random batch-scored posts one at a time and reports agreement."""
    from scipy.stats import spearmanr
    topic = get_topic()
    pole_negative, pole_positive = establish_poles(topic)
    conn = _connect()
    rows = conn.execute("""SELECT post_id, text, stance_score FROM posts
                           WHERE score_method = 'batch' AND stance_score IS NOT NULL
                           AND post_id NOT IN (SELECT post_id FROM score_validation)""").fetchall()
    conn.close()
    random.Random(SIMULATION_SEED + 7).shuffle(rows)
    rows = rows[:n]
    print(f"Re-scoring {len(rows)} batch-scored posts one at a time...")

    def make(pid, text, batch_score):
        def task():
            s = score_single(text, topic, pole_negative, pole_positive, key=pid)
            if s is None:
                return [], 1
            with _db_lock:
                c = _connect()
                c.execute("INSERT OR REPLACE INTO score_validation VALUES (?, ?, ?)", (pid, batch_score, s))
                c.commit()
                c.close()
            time.sleep(PACING_SECONDS_BETWEEN_CALLS)
            return [(pid, s)], 0
        return task

    try:
        _run_parallel([make(*r) for r in rows], "post")
    except (DailyQuotaExceeded, TransientRetriesExhausted, FatalAPIError) as e:
        print("STOPPED: " + str(e))

    conn = _connect()
    pairs = conn.execute("SELECT batch_score, single_score FROM score_validation").fetchall()
    conn.close()
    if len(pairs) < 5:
        print("Too few validated posts to compare.")
        return
    b = [p[0] for p in pairs]
    s = [p[1] for p in pairs]
    rho = spearmanr(b, s).correlation
    exact = sum(x == y for x, y in pairs) / len(pairs)
    within1 = sum(abs(x - y) <= 1 for x, y in pairs) / len(pairs)
    print(f"\nBatch vs single on {len(pairs)} posts:  Spearman = {rho:.3f}   exact match = {exact:.0%}   "
          f"within +/-1 = {within1:.0%}")
    print("Spearman >= 0.8 and within-1 >= 90%: batch scoring is a valid shortcut."
          if rho >= 0.8 and within1 >= 0.9 else
          "Agreement is weak: consider SCORE_BATCH_SIZE = 5 or --single for the main run.")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--rescore", action="store_true", help="clear all scores, keep poles")
    ap.add_argument("--new-poles", action="store_true", help="clear poles and all scores")
    ap.add_argument("--single", action="store_true", help="one post per call")
    ap.add_argument("--validate", type=int, metavar="N", help="batch-vs-single check on N posts")
    ap.add_argument("--set-poles", nargs=2, metavar=("NEG", "POS"),
                    help='set the -3 and +3 poles yourself (clears all scores), e.g. --set-poles "..." "..."')
    ap.add_argument("--selftest", action="store_true",
                    help="known-answer check; with --new-poles: clear, approve new poles, test, then stop")
    args = ap.parse_args()
    if args.validate:
        validate_batch_scoring(args.validate)
        raise SystemExit
    if args.rescore or args.new_poles:
        c = _connect()
        c.execute("UPDATE posts SET stance_score = NULL, score_method = NULL")
        c.execute("DELETE FROM score_validation")
        if args.new_poles:
            for k in ("pole_negative", "pole_positive"):
                row = c.execute("SELECT value FROM run_config WHERE key = ?", (k,)).fetchone()
                if row:   # keep the last poles as a reminder (only the first ones, i.e. the run's own)
                    c.execute("INSERT OR IGNORE INTO run_config (key, value) VALUES (?, ?)", (f"previous_{k}", row[0]))
            c.execute("DELETE FROM run_config WHERE key IN ('pole_negative','pole_positive')")
        c.commit()
        c.close()
        print("Cleared scores" + (" and poles." if args.new_poles else "."))
    if args.set_poles:
        neg, pos = (x.strip() for x in args.set_poles)
        for x in (neg, pos):
            if not _pole_ok(x):
                print(f"Warning: pole looks long or contains a reason, check it: {x!r}")
        c = _connect()
        c.execute("UPDATE posts SET stance_score = NULL, score_method = NULL")
        c.execute("DELETE FROM score_validation")
        for k, v in (("pole_negative", neg), ("pole_positive", pos),
                     ("previous_pole_negative", neg), ("previous_pole_positive", pos)):
            c.execute("INSERT OR REPLACE INTO run_config (key, value) VALUES (?, ?)", (k, v))
        c.commit()
        c.close()
        print(f"Poles set (all scores cleared):\n  -3 = {neg}\n  +3 = {pos}")
        if not args.selftest:
            print("Next:  python stance_scorer.py --selftest   then   python stance_scorer.py")
            raise SystemExit
    if args.selftest:
        selftest()
        if args.rescore or args.new_poles or args.set_poles:
            print("\nScores are cleared. When the self-test looks good, run:  python stance_scorer.py")
        raise SystemExit
    score_all_unscored(batch_size=1 if args.single else SCORE_BATCH_SIZE)
