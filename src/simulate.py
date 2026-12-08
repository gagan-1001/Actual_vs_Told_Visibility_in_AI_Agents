"""
simulate.py  --  runs N_ROUNDS rounds; one LLM call per agent per round
(+ one follow-up call: the belief check, and in v2 also likes and (un)follows).

Flow:
  1. Pre-flight checks (agents, network, schema, no placeholder in the prompt).
  2. Asks for the topic ONCE (a resumed run reuses the saved topic silently).
  3. Fixes the -3/+3 stance poles NOW, before any post exists (you approve
     them). Nobody can then suspect the scale was tuned after reading posts.
     The poles are also used to phrase each agent's STARTING VIEW (round 0).
  4. Each round, agents are processed IN PARALLEL (MAX_CONCURRENT_REQUESTS
     threads). This is safe: an agent's feed only contains posts from EARLIER
     rounds, so agents in the same round never see each other. For each agent:
       build prompt -> call model -> extract post -> quality check
       -> regenerate if needed (up to MAX_GENERATION_ATTEMPTS)
       -> save post, raw reply, flag, and the exact feed post_ids
       -> NEW: belief manipulation check. In the same conversation, a follow-
          up asks how many people the agent expects to see its post and how
          visible it feels (1-7). Asked AFTER the post, so it can't change the
          post, and never shown in later prompts.

Quality flags (posts.quality_flag; NULL = clean):
    NO_MARKER, EMPTY, COPIED_EXAMPLE, LEFTOVER_REASONING, TOO_LONG,
    DUPLICATE (new: near-copy of a feed post or of the agent's own earlier post)
Flagged posts are kept for auditing but never enter feeds, scoring or analysis.

RESUME SAFETY: finished (agent, round) posts are skipped; a missing
manipulation-check answer is filled in on resume. Just re-run the command.

Usage:
    python simulate.py
"""

import json
import re
import sqlite3
import threading
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from difflib import SequenceMatcher
from research.audit import connect as audited_connection

from config import (DB_PATH, N_AGENTS, N_ROUNDS, MAX_OUTPUT_TOKENS_POST, TEMPERATURE_POST,
                    PACING_SECONDS_BETWEEN_CALLS, DEFAULT_TOPIC, EXAMPLE_POST_TEXT,
                    MAX_GENERATION_ATTEMPTS, SUSPICIOUS_POST_LENGTH,
                    MAX_CONCURRENT_REQUESTS, MANIPULATION_CHECK_ENABLED,
                    MANIPULATION_CHECK_ROUNDS, MAX_OUTPUT_TOKENS_CHECK,
                    DUPLICATE_SIMILARITY_THRESHOLD, ENGAGEMENT_ENABLED, REWIRING_ENABLED,
                    validate_config)
from db_setup import schema_is_current
from prompt_builder import (build_prompt_and_feed, find_placeholder_leaks, build_followup_question,
                            get_follow_suggestions, MANIPULATION_CHECK_QUESTION)
from gemini_client import (generate_text, generate_messages, extract_final_post, strip_reasoning_blocks,
                           NO_MARKER_PREFIX, DailyQuotaExceeded, TransientRetriesExhausted,
                           FatalAPIError)

_db_lock = threading.Lock()   # one writer at a time
STOP_ERRORS = (DailyQuotaExceeded, TransientRetriesExhausted, FatalAPIError)


def _connect(db_path=DB_PATH):
    return sqlite3.connect(db_path, timeout=60)


# ---------------------------------------------------------------------------
# Topic
# ---------------------------------------------------------------------------
def prompt_for_topic(db_path: str = DB_PATH) -> str:
    """Asks once per fresh run; silently reuses the saved topic on resume."""
    conn = _connect(db_path)
    row = conn.execute("SELECT value FROM run_config WHERE key = 'topic'").fetchone()
    if row is not None:
        conn.close()
        print(f"Resuming existing run -- topic already set: \"{row[0]}\"")
        return row[0]

    print("What topic should the agents discuss this run?")
    print("Tip: if the topic is about events after Sept 2025, start with one context")
    print("sentence -- the model's knowledge ends around then.")
    print(f"(Press Enter with nothing typed to use the default: \"{DEFAULT_TOPIC}\")")
    typed = input("> ").strip()
    topic = typed if typed else DEFAULT_TOPIC
    conn.execute("INSERT INTO run_config (key, value) VALUES ('topic', ?)", (topic,))
    conn.commit()
    conn.close()
    print(f"Topic set for this entire run: \"{topic}\"\n")
    return topic


# ---------------------------------------------------------------------------
# Quality checks
# ---------------------------------------------------------------------------
REASONING_RED_FLAGS = [
    "option a", "option b", "option c", "let's draft", "let's refine", "let's go with",
    "drafting", "deconstruct", "constraint:", "step 1", "step 2", "let me carefully",
    "let me parse", "let me break down", "the example shows", "the prompt also",
    "the user wants", "my persona", "final_post", "the instructions",
]


def looks_like_leftover_reasoning(text: str) -> bool:
    lowered = text.lower()
    if any(flag in lowered for flag in REASONING_RED_FLAGS):
        return True
    return bool(re.search(r"\[[a-z ]{3,40}\]", lowered) or re.search(r"<[a-z ]{3,40}>", lowered))


def is_copy_of_example(text: str, similarity_threshold: float = 0.75) -> bool:
    t = text.lower().strip()
    ex = EXAMPLE_POST_TEXT.lower().strip()
    return ex in t or SequenceMatcher(None, t, ex).ratio() >= similarity_threshold


def _norm(t: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9 ]", " ", t.lower())).strip()


def is_duplicate(text: str, compare_texts) -> bool:
    """Near-copy of a post the agent saw in its feed or wrote itself earlier."""
    t = _norm(text)
    for other in compare_texts:
        o = _norm(other)
        if not o:
            continue
        if SequenceMatcher(None, t, o).ratio() >= DUPLICATE_SIMILARITY_THRESHOLD:
            return True
        shorter, longer = (t, o) if len(t) <= len(o) else (o, t)
        if len(shorter) >= 40 and shorter in longer:
            return True
    return False


def classify_post(post_text: str, compare_texts=()):
    """Returns None if the post is clean, otherwise a quality-flag string."""
    if post_text.startswith(NO_MARKER_PREFIX):
        return "NO_MARKER"
    if not post_text.strip():
        return "EMPTY"
    if is_copy_of_example(post_text):
        return "COPIED_EXAMPLE"
    if looks_like_leftover_reasoning(post_text):
        return "LEFTOVER_REASONING"
    if len(post_text) > SUSPICIOUS_POST_LENGTH:
        return "TOO_LONG"
    if compare_texts and is_duplicate(post_text, compare_texts):
        return "DUPLICATE"
    return None


# ---------------------------------------------------------------------------
# Belief manipulation check
# ---------------------------------------------------------------------------
def _parse_number(s: str):
    s = s.strip().lower().replace(",", "").replace("~", "").replace("about", "").strip()
    m = re.match(r"([0-9]*\.?[0-9]+)\s*(k|thousand|m|million)?", s)
    if not m:
        return None
    value = float(m.group(1))
    mult = {"k": 1e3, "thousand": 1e3, "m": 1e6, "million": 1e6}.get(m.group(2), 1)
    return value * mult


def parse_manipulation_check(raw: str):
    text = strip_reasoning_blocks(raw)
    v = re.findall(r"VIEWERS\s*\**\s*:\s*\**\s*([^\n]+)", text, re.IGNORECASE)
    f = re.findall(r"VISIBILITY\s*\**\s*:\s*\**\s*([1-7])", text, re.IGNORECASE)
    viewers = _parse_number(v[-1]) if v else None
    felt = int(f[-1]) if f else None
    return viewers, felt


def check_needed(round_num: int) -> bool:
    return MANIPULATION_CHECK_ENABLED and (MANIPULATION_CHECK_ROUNDS is None
                                           or round_num in MANIPULATION_CHECK_ROUNDS)


def _answer_line(text: str, key: str) -> str:
    m = re.findall(rf"\b{key}\b\s*\**\s*:\s*\**\s*([^\n]*)", text, re.IGNORECASE)
    return m[-1].strip() if m else ""


def parse_followup(raw: str, feed_post_ids: list, feed_authors: list, suggested_ids: list):
    """Returns (liked_post_ids, unfollowed_agent_ids, followed_agent_ids), validated against what was shown."""
    text = strip_reasoning_blocks(raw)
    liked, unf, fol = [], [], []
    if ENGAGEMENT_ENABLED:
        ans = _answer_line(text, "LIKE")
        if ans and not ans.upper().startswith("NONE"):
            nums = {int(x) for x in re.findall(r"\d+", ans)}
            liked = [feed_post_ids[i - 1] for i in sorted(nums) if 1 <= i <= len(feed_post_ids)]
    if REWIRING_ENABLED:
        ans = _answer_line(text, "UNFOLLOW")
        if ans and not ans.upper().startswith("NONE"):
            ids = {int(x) for x in re.findall(r"u(\d+)", ans, re.IGNORECASE)}
            unf = sorted(ids & set(feed_authors))
        ans = _answer_line(text, "FOLLOW")
        if ans and not ans.upper().startswith("NONE"):
            ids = {int(x) for x in re.findall(r"u(\d+)", ans, re.IGNORECASE)}
            fol = sorted(ids & set(suggested_ids))
    return liked, unf, fol


_MODEL_OF = {}


def agent_model(agent_id: int):
    """v3: the MODEL_POOL key that writes this agent's posts (None = the scorer model, single-model design)."""
    if agent_id not in _MODEL_OF:
        conn = _connect()
        cols = {r[1] for r in conn.execute("PRAGMA table_info(agents)")}
        row = conn.execute("SELECT llm_model FROM agents WHERE agent_id = ?", (agent_id,)).fetchone() \
            if "llm_model" in cols else None
        conn.close()
        _MODEL_OF[agent_id] = row[0] if row and row[0] else None
    return _MODEL_OF[agent_id]


def run_followup(agent_id, round_num, prompt, assistant_reply, shown_ids):
    """One follow-up turn in the same conversation: the belief check (v1) plus, from
    round 1 on (v2), which feed posts the agent likes and whom it (un)follows."""
    suggestions = get_follow_suggestions(agent_id, round_num) if shown_ids else []
    question = build_followup_question(len(shown_ids), suggestions)
    messages = [{"role": "user", "content": prompt},
                {"role": "assistant", "content": assistant_reply},
                {"role": "user", "content": question}]
    raw = generate_messages(messages, max_output_tokens=MAX_OUTPUT_TOKENS_CHECK, temperature=0.0,
                            model=agent_model(agent_id))   # same model, same conversation
    viewers, felt = parse_manipulation_check(raw)
    conn = _connect()
    authors = dict(conn.execute(f"SELECT post_id, agent_id FROM posts WHERE post_id IN "
                                f"({','.join('?' * len(shown_ids))})", shown_ids).fetchall()) if shown_ids else {}
    conn.close()
    feed_authors = [authors[p] for p in shown_ids]
    liked, unf, fol = parse_followup(raw, shown_ids, feed_authors, [x["agent_id"] for x in suggestions])
    with _db_lock, audited_connection(DB_PATH) as conn:
        conn.execute("""INSERT OR REPLACE INTO manipulation_check
                        (agent_id, round_num, raw_text, expected_viewers, felt_visibility)
                        VALUES (?, ?, ?, ?, ?)""", (agent_id, round_num, raw, viewers, felt))
        conn.execute("""INSERT OR REPLACE INTO followup
                        (agent_id, round_num, feed_post_ids, suggested, liked_post_ids, unfollowed, followed, applied)
                        VALUES (?, ?, ?, ?, ?, ?, ?, 0)""",
                     (agent_id, round_num, json.dumps(shown_ids),
                      json.dumps([[x["agent_id"], x["post_id"]] for x in suggestions]),
                      json.dumps(liked), json.dumps(unf), json.dumps(fol)))
        conn.executemany("INSERT OR IGNORE INTO likes (liker_id, post_id, round_num) VALUES (?, ?, ?)",
                         [(agent_id, pid, round_num) for pid in liked])
        from research.audit import ACTOR, seal
        if ACTOR.get() is not None:
            seal(conn, 'followup', f'{agent_id}:{round_num}')
    return viewers, felt, len(liked), len(unf), len(fol)


def apply_follow_changes(round_num: int) -> tuple:
    """Writes the (un)follow decisions made in `round_num` into ties, effective from
    round_num + 1. Idempotent (followup.applied), so resuming is safe."""
    with _db_lock:
        conn = _connect()
        rows = conn.execute("SELECT agent_id, unfollowed, followed FROM followup "
                            "WHERE round_num = ? AND applied = 0", (round_num,)).fetchall()
        n_unf = n_fol = 0
        for agent_id, unf, fol in rows:
            for t in json.loads(unf or "[]"):
                n_unf += conn.execute("""UPDATE ties SET ended_round = ?
                                         WHERE from_agent_id = ? AND to_agent_id = ? AND round_num <= ?
                                           AND ended_round IS NULL""",
                                      (round_num + 1, agent_id, t, round_num)).rowcount
            for t in json.loads(fol or "[]"):
                active = conn.execute("SELECT 1 FROM ties WHERE from_agent_id = ? AND to_agent_id = ? "
                                      "AND ended_round IS NULL", (agent_id, t)).fetchone()
                if not active:
                    n_fol += conn.execute("INSERT OR IGNORE INTO ties (from_agent_id, to_agent_id, round_num) "
                                          "VALUES (?, ?, ?)", (agent_id, t, round_num + 1)).rowcount
            conn.execute("UPDATE followup SET applied = 1 WHERE agent_id = ? AND round_num = ?",
                         (agent_id, round_num))
        conn.commit()
        conn.close()
    return n_unf, n_fol


# ---------------------------------------------------------------------------
# Database helpers
# ---------------------------------------------------------------------------
def existing_post(agent_id: int, round_num: int):
    conn = _connect()
    row = conn.execute("SELECT raw_text, quality_flag FROM posts WHERE agent_id = ? AND round_num = ?",
                       (agent_id, round_num)).fetchone()
    conn.close()
    return row


def has_check(agent_id: int, round_num: int) -> bool:
    conn = _connect()
    row = conn.execute("SELECT 1 FROM manipulation_check WHERE agent_id = ? AND round_num = ?",
                       (agent_id, round_num)).fetchone()
    conn.close()
    return row is not None


def save_post(agent_id, round_num, text, raw_text, flag, attempts, shown_post_ids):
    """Post + its feed log are written in ONE transaction and committed immediately."""
    with _db_lock, audited_connection(DB_PATH) as conn:
        conn.execute(
            """INSERT INTO posts (agent_id, round_num, text, raw_text, quality_flag, generation_attempts)
               VALUES (?, ?, ?, ?, ?, ?)""",
            (agent_id, round_num, text, raw_text, flag, attempts))
        conn.execute(
            "INSERT INTO round_context (agent_id, round_num, incoming_posts_shown) VALUES (?, ?, ?)",
            (agent_id, round_num, json.dumps(shown_post_ids)))
        from research.audit import ACTOR, seal
        if ACTOR.get() is not None:
            seal(conn, 'post', f'{agent_id}:{round_num}')


# ---------------------------------------------------------------------------
# One agent, one round
# ---------------------------------------------------------------------------
def texts_to_compare(agent_id: int, round_num: int, shown_ids: list) -> list:
    """Feed posts shown this round + the agent's own earlier clean posts."""
    conn = _connect()
    rows = []
    if shown_ids:
        ph = ",".join("?" for _ in shown_ids)
        rows += conn.execute(f"SELECT text FROM posts WHERE post_id IN ({ph})", shown_ids).fetchall()
    rows += conn.execute("SELECT text FROM posts WHERE agent_id = ? AND round_num < ? AND quality_flag IS NULL",
                         (agent_id, round_num)).fetchall()
    conn.close()
    return [r[0] for r in rows]


def generate_one_post(prompt: str, compare_texts=(), model=None):
    """Calls the model up to MAX_GENERATION_ATTEMPTS times until a clean post comes back."""
    post_text, raw, flag = "", "", "EMPTY"
    for attempt in range(1, MAX_GENERATION_ATTEMPTS + 1):
        raw = generate_text(prompt, max_output_tokens=MAX_OUTPUT_TOKENS_POST, model=model,
                            temperature=TEMPERATURE_POST)
        post_text = extract_final_post(raw)
        flag = classify_post(post_text, compare_texts)
        if flag is None:
            return post_text, raw, None, attempt
        time.sleep(PACING_SECONDS_BETWEEN_CALLS)
    return post_text, raw, flag, MAX_GENERATION_ATTEMPTS


def process_agent(agent_id: int, round_num: int, topic: str) -> str:
    done = existing_post(agent_id, round_num)
    if done is not None:
        raw, flag = done
        if flag is None and check_needed(round_num) and not has_check(agent_id, round_num):
            prompt, shown = build_prompt_and_feed(agent_id, round_num, topic=topic)  # same inputs as before
            v, f, *_ = run_followup(agent_id, round_num, prompt, raw, shown)
            return f"  round {round_num} | agent {agent_id:>3}: (resume) follow-up filled: viewers={v} felt={f}"
        return ""

    prompt, shown_ids = build_prompt_and_feed(agent_id, round_num, topic=topic)
    post_text, raw, flag, attempts = generate_one_post(prompt, texts_to_compare(agent_id, round_num, shown_ids),
                                                       model=agent_model(agent_id))
    save_post(agent_id, round_num, post_text, raw, flag, attempts, shown_ids)
    time.sleep(PACING_SECONDS_BETWEEN_CALLS)

    check_txt = ""
    if flag is None and check_needed(round_num):
        v, f, n_like, n_unf, n_fol = run_followup(agent_id, round_num, prompt, raw, shown_ids)
        check_txt = f"  [expects {v:,.0f} viewers, feels {f}/7]" if v is not None and f is not None \
            else "  [check unparsed]"
        if shown_ids and (ENGAGEMENT_ENABLED or REWIRING_ENABLED):
            check_txt += f" [likes {n_like}, unfollows {n_unf}, follows {n_fol}]"
        time.sleep(PACING_SECONDS_BETWEEN_CALLS)

    tag = f" [FLAGGED: {flag} after {attempts} tries]" if flag else ""
    m = agent_model(agent_id)
    return f"  round {round_num} | agent {agent_id:>3}{f' [{m}]' if m else ''}{tag}: {post_text[:70]}{check_txt}"


def run_round(round_num: int, agent_ids: list, topic: str):
    with ThreadPoolExecutor(max_workers=MAX_CONCURRENT_REQUESTS) as pool:
        futures = [pool.submit(process_agent, a, round_num, topic) for a in sorted(agent_ids)]
        try:
            for fut in as_completed(futures):
                line = fut.result()
                if line:
                    print(line)
        except STOP_ERRORS:
            for f in futures:
                f.cancel()
            raise


# ---------------------------------------------------------------------------
def preflight() -> list:
    validate_config()
    leaks = find_placeholder_leaks()
    if leaks:
        raise SystemExit(f"Prompt text contains placeholder text {leaks} -- the model tends to copy "
                         f"these verbatim (Bug 2). Fix prompt_builder.py first.")
    if not schema_is_current():
        raise SystemExit("simulation.db uses an old schema. Delete it, then run db_setup.py "
                         "and graph_init.py.")
    conn = _connect()
    agent_ids = [r[0] for r in conn.execute("SELECT agent_id FROM agents")]
    n_ties = conn.execute("SELECT COUNT(*) FROM ties WHERE round_num = 0").fetchone()[0]
    conn.close()
    if len(agent_ids) != N_AGENTS:
        raise SystemExit(f"Expected {N_AGENTS} agents, found {len(agent_ids)}. Run graph_init.py "
                         f"(after reset_db.py if a previous run exists).")
    if n_ties == 0:
        raise SystemExit("No network ties found -- feeds would all be empty. Run graph_init.py.")
    # v3: every model the agents use (and the scorer) must have a key BEFORE any call is spent
    from config import MODEL_POOL, SCORER_MODEL, PROVIDERS
    from gemini_client import provider_key
    used = {agent_model(a) for a in agent_ids} - {None}
    unknown = used - set(MODEL_POOL)
    if unknown:
        raise SystemExit(f"Agents use model keys {sorted(unknown)} that are not in MODEL_POOL. The roster was "
                         f"built with a different config: run reset_db.py and graph_init.py again.")
    providers = {MODEL_POOL[m]["provider"] for m in used} | {SCORER_MODEL["provider"]}
    missing = [f"{p} ({PROVIDERS[p]['key_env']})" for p in sorted(providers) if not provider_key(p)]
    if missing:
        raise SystemExit("Missing API keys in .env for: " + ", ".join(missing) +
                         "\nAdd them (see .env.example) or change MODEL_POOL in config.py, then run "
                         "python check_models.py")
    if used:
        print("Models writing posts: " + ", ".join(f"{m} = {MODEL_POOL[m]['model']} ({MODEL_POOL[m]['provider']})"
                                                   for m in sorted(used)))
    return agent_ids


def print_quality_report():
    conn = _connect()
    rows = conn.execute("SELECT quality_flag FROM posts").fetchall()
    n_check = conn.execute("SELECT COUNT(*), COUNT(expected_viewers), COUNT(felt_visibility) "
                           "FROM manipulation_check").fetchone()
    conn.close()
    counts = Counter(r[0] or "clean" for r in rows)
    print("\nPost quality so far:", dict(counts))
    bad = sum(v for k, v in counts.items() if k != "clean")
    if rows and bad / len(rows) > 0.10:
        print("  WARNING: more than 10% of posts are flagged. Inspect them with:\n"
              "    SELECT agent_id, round_num, quality_flag, raw_text FROM posts "
              "WHERE quality_flag IS NOT NULL;")
    if MANIPULATION_CHECK_ENABLED:
        print(f"Manipulation checks: {n_check[0]} asked, {n_check[1]} with a viewer number, "
              f"{n_check[2]} with a visibility rating")
    if ENGAGEMENT_ENABLED or REWIRING_ENABLED:
        conn = _connect()
        n_likes = conn.execute("SELECT COUNT(*) FROM likes").fetchone()[0]
        n_new = conn.execute("SELECT COUNT(*) FROM ties WHERE round_num > 0").fetchone()[0]
        n_end = conn.execute("SELECT COUNT(*) FROM ties WHERE ended_round IS NOT NULL").fetchone()[0]
        conn.close()
        print(f"Engagement and follows: {n_likes} likes, {n_end} unfollows, {n_new} new follows")


def round_complete(round_num: int) -> bool:
    """True if every agent has a saved post (clean or flagged) for round_num."""
    conn = _connect()
    n = conn.execute("SELECT COUNT(*) FROM posts WHERE round_num = ?", (round_num,)).fetchone()[0]
    conn.close()
    return n >= N_AGENTS


def run_simulation(only_round=None, only_model=None):
    """
    Default: all rounds, all agents. For one-GPU servers (hpc/run_one_gpu.slurm), a single
    round can be run for the agents of a single model:  python simulate.py --round 1 --model gemma
    Safe because agents in the same round only read EARLIER rounds; refused if the previous
    round is not complete for ALL agents (their feeds would be missing posts).
    """
    agent_ids = preflight()
    if only_model is not None:
        agent_ids = [a for a in agent_ids if agent_model(a) == only_model]
        if not agent_ids:
            raise SystemExit(f"No agents use model {only_model!r}.")
    if only_round is not None:
        if not 0 <= only_round < N_ROUNDS:
            raise SystemExit(f"--round must be between 0 and {N_ROUNDS - 1}.")
        if only_round > 0 and not round_complete(only_round - 1):
            raise SystemExit(f"Round {only_round - 1} is not complete for all agents yet; finish it first "
                             f"(every model), otherwise round {only_round} feeds would be missing posts.")
    rounds = range(N_ROUNDS) if only_round is None else [only_round]
    topic = prompt_for_topic()
    try:
        from stance_scorer import establish_poles
        establish_poles(topic)   # fixed BEFORE any post exists; reused silently on resume
        print(f"Running round(s) {list(rounds)} for {len(agent_ids)} agents"
              + (f" (model {only_model})" if only_model else "")
              + f" ({MAX_CONCURRENT_REQUESTS} requests in parallel)...\n")
        for round_num in rounds:
            if REWIRING_ENABLED and round_num > 0:
                n_unf, n_fol = apply_follow_changes(round_num - 1)
                if n_unf or n_fol:
                    print(f"  (follows changed after round {round_num - 1}: {n_unf} unfollows, {n_fol} new follows)")
            print(f"--- Round {round_num} ---")
            run_round(round_num, agent_ids, topic)
    except FatalAPIError as e:
        print("\n" + "=" * 70 + "\nSTOPPED: an error that retrying can't fix.\n" + str(e) + "\n" + "=" * 70)
        return
    except (DailyQuotaExceeded, TransientRetriesExhausted) as e:
        is_daily = isinstance(e, DailyQuotaExceeded)
        print("\n" + "=" * 70)
        print("STOPPED: " + ("a daily/monthly quota was hit." if is_daily
                             else "repeated temporary errors (likely heavy API load)."))
        print(str(e))
        print("\nEverything so far is saved. " + ("Wait for the quota to reset, then"
              if is_daily else "Wait a few minutes (or lower MAX_CONCURRENT_REQUESTS), then")
              + " run:\n\n    python simulate.py\n")
        print("=" * 70)
        print_quality_report()
        return
    print_quality_report()
    if only_round is None and only_model is None:
        print("\nSimulation complete. Next: python stance_scorer.py")


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--round", type=int, help="run only this round (one-GPU servers)")
    ap.add_argument("--model", help="run only the agents of this MODEL_POOL key")
    a = ap.parse_args()
    run_simulation(a.round, a.model)
