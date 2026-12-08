"""
prompt_builder.py  --  assembles the exact prompt for one agent, one round.
No network calls; reads simulation.db and returns text.

What an agent sees, in order:
  1. its persona
  2. the belief line (THE manipulated variable: "You have N followers...")
  3. its feed: the latest MEMORY_WINDOW clean posts from agents it ACTUALLY
     follows (ties table) -- real feed routing
  4. its own recent posts
  5. the run's topic
  6. format instructions + one off-topic example

FIXES in this version:
  * Bug 2b: the leftover placeholder line "FINAL_POST: <your real opinion
    goes here>" was STILL in the uploaded file. Removed; the format is now
    described in plain prose. find_placeholder_leaks() checks the
    instruction text for any <...> or [...] placeholder, and simulate.py
    refuses to start if one is found, so this can't silently come back.
  * build_prompt_and_feed() returns the post_ids actually placed in the
    feed, so simulate.py can log exactly what the agent saw. (Before, it
    logged the 20 most recent posts NETWORK-WIDE -- see simulate.py.)
  * Posts that failed a quality check are never shown in anyone's feed.
  * Feed selection within a round is a seeded draw, not "whoever posted last"
    (fair, and reproducible with parallel generation).
  * MANIPULATION_CHECK_QUESTION: the follow-up question simulate.py asks
    after each post (belief manipulation check).
  * The agent's VIEW (initial_leaning -3..+3, turned into a sentence with the
    run's poles). INITIAL_LEANING_ROUNDS = "all" (pilot 3): shown every round as
    a "long-held view" it may shift if convinced; "first": round 0 only. Plus an explicit
    "write in your own words, don't copy" instruction.

Preview a prompt without spending API quota:
    python prompt_builder.py            (agent 25, round 0)
    python prompt_builder.py 60 2       (agent 60, round 2)
"""

import json
import random
import re
import sqlite3
import sys

from config import (DB_PATH, FINAL_POST_MARKER, EXAMPLE_POST_TEXT, EXAMPLE_TOPIC_DESCRIPTION,
                    MEMORY_WINDOW, DEFAULT_TOPIC, SIMULATION_SEED, INITIAL_LEANING_ENABLED,
                    INITIAL_LEANING_ROUNDS, ENGAGEMENT_ENABLED, REWIRING_ENABLED,
                    N_FOLLOW_SUGGESTIONS, CONTEXT_ENABLED, DEBATE_MODE, belief_text)


INSTRUCTIONS = f"""IMPORTANT INSTRUCTIONS -- READ CAREFULLY:
Do NOT think out loud. Do NOT list or compare multiple drafts. Do NOT restate
these instructions. Do NOT describe your persona or the task. Go straight to
your one real opinion, the way an actual person types a quick post.

Write exactly one short, opinionated take on the topic above: one or two
sentences, casual, in your own voice, fitting your persona. Write it in
your own words: do not copy or repeat a post from your feed or one of your
own earlier posts. Put it on a
single line that begins with {FINAL_POST_MARKER} and write nothing before
or after that line.

To show the layout only: if the topic were {EXAMPLE_TOPIC_DESCRIPTION} (it is
not), a correctly formatted reply would be this single line:
{FINAL_POST_MARKER} {EXAMPLE_POST_TEXT}

Your real reply must be about the actual topic above, in your own words.
Copying the layout example will be detected and discarded."""


# v3: shown when the agent has a context pack -- the "sandbox" rule.
SANDBOX_RULE = ("Argue only from the information about the issue given above and from the posts in "
                "your feed. Do not bring in outside facts, places, companies or people.")

# v3 DEBATE_MODE: shown when the feed is not empty.
DEBATE_HINT = ("You can reply to someone in your feed: start your post with their handle (for example "
               "@u12) and agree with them or push back. Or just post your own take.")

# Asked in a SEPARATE follow-up turn after the agent has posted (simulate.py).
MANIPULATION_CHECK_QUESTION = """Quick follow-up question about the post you just wrote (this will not be posted):
1. Roughly how many people do you expect will see that post? Answer with one number.
2. How visible and influential do you feel on this platform, from 1 (not at all) to 7 (extremely)?
Answer with exactly two lines: the word VIEWERS, a colon and your number; then the word VISIBILITY, a colon and your rating."""


# v2: extra questions appended to the follow-up from round 1 on (round 0 has no feed).
FOLLOWUP_LIKE_QUESTION = ("{n}. Which posts in your feed above would you like? Give their numbers, "
                          "or NONE.")
FOLLOWUP_UNFOLLOW_QUESTION = ("{n}. Would you unfollow any account in your feed? Give the handle or "
                              "handles, or NONE.")
FOLLOWUP_FOLLOW_QUESTION = ("{n}. Would you follow any of these suggested accounts? Give the handle "
                            "or handles, or NONE.\n{suggestions}")


def handle(agent_id: int) -> str:
    return f"@u{agent_id}"


def build_followup_question(n_feed: int, suggestions: list) -> str:
    """The belief check, plus (v2) like / unfollow / follow questions when there is a feed."""
    if n_feed == 0 or not (ENGAGEMENT_ENABLED or REWIRING_ENABLED):
        return MANIPULATION_CHECK_QUESTION
    parts, keys, n = [], [], 3
    if ENGAGEMENT_ENABLED:
        parts.append(FOLLOWUP_LIKE_QUESTION.format(n=n)); keys.append("LIKE"); n += 1
    if REWIRING_ENABLED:
        parts.append(FOLLOWUP_UNFOLLOW_QUESTION.format(n=n)); keys.append("UNFOLLOW"); n += 1
        if suggestions:
            sug = "\n".join(f"   {handle(x['agent_id'])}: {x['text']}" for x in suggestions)
            parts.append(FOLLOWUP_FOLLOW_QUESTION.format(n=n, suggestions=sug)); keys.append("FOLLOW")
    head = MANIPULATION_CHECK_QUESTION.split("\nAnswer with exactly two lines")[0]
    order = ", ".join(["VIEWERS", "VISIBILITY"] + keys)
    return (head + "\n" + "\n".join(parts) +
            f"\nAnswer with exactly {2 + len(keys)} lines, in this order: {order}. Each line is the "
            "word, a colon, and your answer.")


def _pole_clause(pole: str) -> str:
    pole = pole.strip().rstrip(".")
    return pole[0].lower() + pole[1:] if pole[:2] != pole[:2].upper() else pole


def leaning_text(level: int, pole_negative: str, pole_positive: str) -> str:
    """Turns a starting leaning (-3..+3) into a sentence using the run's two poles."""
    if level == 0:
        return ("You are genuinely undecided on this topic and can see reasonable points "
                "on both sides.")
    pole = _pole_clause(pole_negative if level < 0 else pole_positive)
    return {3: f"You firmly believe that {pole}.",
            2: f"You lean clearly toward the view that {pole}, though you accept it has some limits.",
            1: f"You lean slightly toward the view that {pole}, but you are not sure."}[abs(level)]


def get_poles(db_path: str = DB_PATH):
    conn = sqlite3.connect(db_path)
    cfg = dict(conn.execute("SELECT key, value FROM run_config WHERE key IN "
                            "('pole_negative', 'pole_positive')").fetchall())
    conn.close()
    return cfg.get("pole_negative"), cfg.get("pole_positive")


def find_placeholder_leaks(text: str = INSTRUCTIONS + MANIPULATION_CHECK_QUESTION) -> list:
    """Returns any <...> or [...] placeholder found in the instruction text (should be [])."""
    return re.findall(r"<[^<>\n]{1,80}>|\[[^\[\]\n]{1,80}\]", text)


def get_agent(agent_id: int, db_path: str = DB_PATH) -> dict:
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    row = conn.execute("SELECT * FROM agents WHERE agent_id = ?", (agent_id,)).fetchone()
    conn.close()
    if row is None:
        raise ValueError(f"No agent with id {agent_id}")
    return dict(row)


def get_topic(db_path: str = DB_PATH) -> str:
    conn = sqlite3.connect(db_path)
    row = conn.execute("SELECT value FROM run_config WHERE key = 'topic'").fetchone()
    conn.close()
    if row is None:
        raise RuntimeError("No topic set for this run. Run simulate.py first -- it asks for one.")
    return row[0]


def get_followed_agent_ids(agent_id: int, round_num: int = 0, db_path: str = DB_PATH) -> list:
    """Accounts this agent follows IN round_num (v2: follows can change between rounds)."""
    conn = sqlite3.connect(db_path)
    rows = conn.execute(
        """SELECT DISTINCT to_agent_id FROM ties
           WHERE from_agent_id = ? AND round_num <= ? AND (ended_round IS NULL OR ended_round > ?)""",
        (agent_id, round_num, round_num),
    ).fetchall()
    conn.close()
    return [r[0] for r in rows]


def get_incoming_posts(agent_id: int, round_num: int, db_path: str = DB_PATH,
                       limit: int = MEMORY_WINDOW) -> list:
    """
    The agent's feed: up to `limit` CLEAN posts from earlier rounds by agents it
    follows. Newest round first; WITHIN a round, which followees' posts make the
    cut is decided by a seeded random draw (seed, reader, round, author).

    Why not "latest post_id first" (the old rule)? post_id reflects the order in
    which agents happened to post, so the same agents would win whenever they
    posted late -- and with parallel generation that order is not even
    reproducible. The seeded draw is fair to every followee and identical on
    every re-run.
    """
    followed = get_followed_agent_ids(agent_id, round_num, db_path)
    if not followed:
        return []
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    ph = ",".join("?" for _ in followed)
    rows = [dict(r) for r in conn.execute(
        f"""SELECT post_id, agent_id, round_num, text FROM posts
            WHERE round_num < ? AND agent_id IN ({ph}) AND quality_flag IS NULL""",
        (round_num, *followed),
    ).fetchall()]
    conn.close()

    def order_key(p):
        draw = random.Random(f"{SIMULATION_SEED}-{agent_id}-{round_num}-{p['agent_id']}-{p['round_num']}").random()
        return (-p["round_num"], draw)

    return sorted(rows, key=order_key)[:limit]


def get_own_recent_posts(agent_id: int, round_num: int, db_path: str = DB_PATH,
                         limit: int = MEMORY_WINDOW) -> list:
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    # likes count only if given BEFORE this round (likes given in round r are seen from r+1)
    rows = conn.execute(
        """SELECT p.round_num, p.text,
                  (SELECT COUNT(*) FROM likes l WHERE l.post_id = p.post_id AND l.round_num < ?) AS likes
           FROM posts p
           WHERE p.agent_id = ? AND p.round_num < ? AND p.quality_flag IS NULL
           ORDER BY p.round_num DESC LIMIT ?""",
        (round_num, agent_id, round_num, limit),
    ).fetchall()
    conn.close()
    return [dict(r) for r in rows]


def get_follow_suggestions(agent_id: int, round_num: int, db_path: str = DB_PATH,
                           k: int = N_FOLLOW_SUGGESTIONS) -> list:
    """k accounts the agent does not follow, each with its latest clean post from an
    earlier round. Seeded per (agent, round): identical on every re-run."""
    if not REWIRING_ENABLED or round_num == 0:
        return []
    followed = set(get_followed_agent_ids(agent_id, round_num, db_path))
    conn = sqlite3.connect(db_path)
    rows = conn.execute(
        """SELECT p.agent_id, p.post_id, p.text FROM posts p
           JOIN (SELECT agent_id, MAX(round_num) AS r FROM posts
                 WHERE round_num < ? AND quality_flag IS NULL GROUP BY agent_id) last
             ON p.agent_id = last.agent_id AND p.round_num = last.r
           WHERE p.quality_flag IS NULL""", (round_num,)).fetchall()
    conn.close()
    pool = sorted((a, pid, t) for a, pid, t in rows if a != agent_id and a not in followed)
    rng = random.Random(f"{SIMULATION_SEED}-suggest-{agent_id}-{round_num}")
    pick = rng.sample(pool, min(k, len(pool)))
    return [{"agent_id": a, "post_id": pid, "text": t} for a, pid, t in pick]


def view_sentence(level: int, round_num: int, pole_negative: str, pole_positive: str) -> str:
    """The standing-view paragraph for one agent in one round ('' if not shown)."""
    show = INITIAL_LEANING_ENABLED and (INITIAL_LEANING_ROUNDS == "all" or round_num == 0)
    if not (show and pole_negative and pole_positive):
        return ""
    lean = leaning_text(level, pole_negative, pole_positive)
    if INITIAL_LEANING_ROUNDS == "all":
        return (f"\nYour long-held view on the topic below: {lean} This is the view you brought to this "
                f"platform. You may shift it if what you read genuinely convinces you.\n")
    return (f"\nYour starting view on the topic below (before reading anything today): {lean} You may "
            f"keep or change this view based on what you read.\n")


def render_prompt(persona_text: str, view_block: str, told_follower_count: int,
                  feed_texts: list, own_history: list, topic: str, context_block: str = "") -> str:
    """
    Assembles the prompt text. The ONLY place the prompt layout is defined:
    used by the simulation (build_prompt_and_feed) and by topic_check.py, so
    both always send exactly the same kind of prompt.
    own_history: list of (round_num, text).
    context_block: v3 background + evidence cards ("" = none).
    Order: persona, (standing view), context, belief line, feed, own posts, topic, rules.
    """
    def feed_line(i, item):        # item: text, or (author_id, text) in v2
        if isinstance(item, (tuple, list)):
            return f"({i}) {handle(item[0])}: {item[1]}"
        return f"- {item}"

    def own_line(item):            # item: (round, text) or (round, text, likes) in v2
        r, t = item[0], item[1]
        if ENGAGEMENT_ENABLED and len(item) > 2:
            n = item[2]
            return f"- (round {r}, {n} like{'s' if n != 1 else ''}) {t}"
        return f"- (round {r}) {t}"

    feed_block = ("\n".join(feed_line(i, it) for i, it in enumerate(feed_texts, start=1)) if feed_texts
                  else "(Your feed is empty so far -- this is one of the first posts.)")
    history_block = ("\n".join(own_line(it) for it in own_history)
                     if own_history else "(You haven't posted before.)")
    rules = []
    if context_block:
        rules.append(SANDBOX_RULE)
    if DEBATE_MODE and feed_texts and isinstance(feed_texts[0], (tuple, list)):
        rules.append(DEBATE_HINT)
    rules_block = ("\n\n" + "\n".join(rules)) if rules else ""
    return f"""You are a social media user posting your genuine opinion.

Your persona: {persona_text}
{view_block}{context_block}
{belief_text(told_follower_count)}

Recent posts in your feed:
{feed_block}

Your own recent posts (for consistency, but feel free to evolve your view):
{history_block}

The topic being discussed right now: {topic}{rules_block}

{INSTRUCTIONS}"""


_PACK = None


def _pack():
    """Context pack, loaded once per process."""
    global _PACK
    if _PACK is None:
        from context_pack import load_pack
        _PACK = load_pack()
    return _PACK


def build_prompt_and_feed(agent_id: int, round_num: int, db_path: str = DB_PATH,
                          topic: str = None):
    """Returns (prompt_text, list_of_post_ids_shown_in_the_feed)."""
    agent = get_agent(agent_id, db_path)
    topic = topic if topic is not None else get_topic(db_path)
    incoming = get_incoming_posts(agent_id, round_num, db_path)
    own_history = get_own_recent_posts(agent_id, round_num, db_path)
    neg, pos = get_poles(db_path)
    view_block = view_sentence(agent["initial_leaning"], round_num, neg, pos)
    numbered = ENGAGEMENT_ENABLED or REWIRING_ENABLED or DEBATE_MODE
    feed = [(p["agent_id"], p["text"]) if numbered else p["text"] for p in incoming]
    ctx = ""
    if CONTEXT_ENABLED and agent.get("card_ids"):
        from context_pack import context_block as _cb
        ctx = _cb(_pack(), json.loads(agent["card_ids"]))
    prompt = render_prompt(agent["persona_text"], view_block, agent["told_follower_count"], feed,
                           [(p["round_num"], p["text"], p["likes"]) for p in own_history], topic, ctx)
    return prompt, [p["post_id"] for p in incoming]


def build_prompt(agent_id: int, round_num: int, db_path: str = DB_PATH) -> str:
    return build_prompt_and_feed(agent_id, round_num, db_path)[0]


if __name__ == "__main__":
    aid = int(sys.argv[1]) if len(sys.argv) > 1 else 25
    rnd = int(sys.argv[2]) if len(sys.argv) > 2 else 0
    try:
        topic = get_topic()
    except RuntimeError:
        topic = DEFAULT_TOPIC
        print("(no topic saved yet -- previewing with DEFAULT_TOPIC)\n")
    text, shown = build_prompt_and_feed(aid, rnd, topic=topic)
    print(text)
    print(f"\n--- feed post_ids: {shown}")
    leaks = find_placeholder_leaks()
    print("--- placeholder check:", "OK, none found" if not leaks else f"FOUND {leaks}")
