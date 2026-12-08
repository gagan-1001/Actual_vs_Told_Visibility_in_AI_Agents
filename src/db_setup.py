"""
db_setup.py  --  creates simulation.db with five tables.

Changes vs. the previous version (all additive):
  * posts.raw_text            -- the model's full, unedited reply (for auditing)
  * posts.quality_flag        -- NULL = clean; otherwise why the post failed a check
                                 (NO_MARKER, EMPTY, COPIED_EXAMPLE, LEFTOVER_REASONING, TOO_LONG)
  * posts.generation_attempts -- how many tries it took
  * posts.score_method        -- 'batch' or 'single' (how the stance score was obtained)
  * agents.initial_leaning    -- starting view, -3..+3, balanced across cells
  * ties has a UNIQUE constraint, so a tie can never be stored twice
  * manipulation_check table  -- the belief manipulation check answers
  * score_validation table    -- batch vs single scoring comparison

If you have an OLD simulation.db, delete it first (CREATE TABLE IF NOT EXISTS
does not add columns to an existing table). This script detects an old
schema and tells you.

Safe to re-run on a current database.
"""

import sqlite3
from config import DB_PATH

SCHEMA = """
CREATE TABLE IF NOT EXISTS agents (
    agent_id                     INTEGER PRIMARY KEY,
    persona_text                 TEXT NOT NULL,
    interest_domain              TEXT NOT NULL,
    posting_style                TEXT NOT NULL,
    nature                       TEXT NOT NULL,
    condition_actual_visibility  TEXT NOT NULL CHECK (condition_actual_visibility IN ('LOW','HIGH')),
    condition_told_visibility    TEXT NOT NULL CHECK (condition_told_visibility IN ('LOW','HIGH')),
    real_follower_count          INTEGER NOT NULL,   -- narrative number, never shown to the agent
    told_follower_count          INTEGER NOT NULL,   -- the number written into the belief line
    attention_indegree_target    INTEGER NOT NULL,   -- internal-graph target, drives real feed routing
    initial_leaning              INTEGER NOT NULL DEFAULT 0, -- starting view, -3..+3 relative to the poles
    llm_model                    TEXT,              -- v3: MODEL_POOL key that writes this agent's posts
    info_diet                    TEXT,              -- v3: information diet (config.INFO_DIETS)
    card_ids                     TEXT               -- v3: JSON list of the evidence cards it reads
);

CREATE TABLE IF NOT EXISTS posts (
    post_id             INTEGER PRIMARY KEY AUTOINCREMENT,
    agent_id            INTEGER NOT NULL REFERENCES agents(agent_id),
    round_num           INTEGER NOT NULL,
    text                TEXT NOT NULL,
    raw_text            TEXT,
    quality_flag        TEXT,
    generation_attempts INTEGER,
    stance_score        REAL,                        -- NULL until scored; -3..+3
    score_method        TEXT,                        -- 'batch' or 'single'
    timestamp           TEXT DEFAULT (datetime('now')),
    UNIQUE(agent_id, round_num)                      -- resume safety
);

-- A tie is active in round r if round_num <= r and (ended_round IS NULL or ended_round > r).
-- round_num = the round it starts (0 = initial random network); ended_round = set on unfollow.
CREATE TABLE IF NOT EXISTS ties (
    from_agent_id INTEGER NOT NULL REFERENCES agents(agent_id),
    to_agent_id   INTEGER NOT NULL REFERENCES agents(agent_id),
    round_num     INTEGER NOT NULL,
    ended_round   INTEGER,
    UNIQUE(from_agent_id, to_agent_id, round_num)
);

-- v2: one row per like. round_num = the round in which the LIKER gave it (seen by the author from round_num + 1)
CREATE TABLE IF NOT EXISTS likes (
    liker_id   INTEGER NOT NULL REFERENCES agents(agent_id),
    post_id    INTEGER NOT NULL REFERENCES posts(post_id),
    round_num  INTEGER NOT NULL,
    UNIQUE(liker_id, post_id)
);

-- v2: everything shown and decided in the follow-up turn (JSON lists)
CREATE TABLE IF NOT EXISTS followup (
    agent_id        INTEGER NOT NULL REFERENCES agents(agent_id),
    round_num       INTEGER NOT NULL,
    feed_post_ids   TEXT,     -- posts in the feed, in the numbered order shown
    suggested       TEXT,     -- [[agent_id, post_id], ...] follow suggestions shown
    liked_post_ids  TEXT,
    unfollowed      TEXT,     -- agent_ids
    followed        TEXT,     -- agent_ids
    applied         INTEGER NOT NULL DEFAULT 0,   -- 1 once the follow changes are written to ties
    UNIQUE(agent_id, round_num)
);

CREATE TABLE IF NOT EXISTS round_context (
    agent_id             INTEGER NOT NULL REFERENCES agents(agent_id),
    round_num            INTEGER NOT NULL,
    incoming_posts_shown TEXT,                       -- JSON list of post_ids ACTUALLY in the prompt
    UNIQUE(agent_id, round_num)
);

-- Belief manipulation check: asked AFTER each post, never fed back into prompts
CREATE TABLE IF NOT EXISTS manipulation_check (
    agent_id              INTEGER NOT NULL REFERENCES agents(agent_id),
    round_num             INTEGER NOT NULL,
    raw_text              TEXT,
    expected_viewers      REAL,                     -- "how many people will see your post?"
    felt_visibility       INTEGER,                  -- 1 (invisible) .. 7 (extremely visible)
    UNIQUE(agent_id, round_num)
);

-- Batch-vs-single scoring comparison (stance_scorer.py --validate N)
CREATE TABLE IF NOT EXISTS score_validation (
    post_id       INTEGER PRIMARY KEY REFERENCES posts(post_id),
    batch_score   REAL,
    single_score  REAL
);

-- Run-level settings fixed once per run: 'topic', 'pole_negative', 'pole_positive'
CREATE TABLE IF NOT EXISTS run_config (
    key   TEXT PRIMARY KEY,
    value TEXT NOT NULL
);
"""

REQUIRED_POST_COLUMNS = {"raw_text", "quality_flag", "generation_attempts", "score_method"}
REQUIRED_TABLES = {"agents", "posts", "ties", "round_context", "run_config",
                   "manipulation_check", "score_validation", "likes", "followup"}


def schema_is_current(path: str = DB_PATH) -> bool:
    conn = sqlite3.connect(path)
    cols = {r[1] for r in conn.execute("PRAGMA table_info(posts)")}
    agent_cols = {r[1] for r in conn.execute("PRAGMA table_info(agents)")}
    tie_cols = {r[1] for r in conn.execute("PRAGMA table_info(ties)")}
    tables = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    conn.close()
    return (REQUIRED_POST_COLUMNS.issubset(cols) and REQUIRED_TABLES.issubset(tables)
            and "initial_leaning" in agent_cols and "ended_round" in tie_cols
            and "llm_model" in agent_cols)


def init_db(path: str = DB_PATH) -> None:
    conn = sqlite3.connect(path)
    conn.execute("PRAGMA journal_mode=WAL")   # lets parallel threads read while one writes
    conn.executescript(SCHEMA)
    conn.commit()
    conn.close()
    if not schema_is_current(path):
        raise SystemExit(
            f"{path} was created by an OLDER version of this project and is missing "
            f"new columns. Delete it and run this script again:\n"
            f"    Windows:  del {path}\n    Mac/Linux: rm {path}"
        )
    print(f"Database ready at {path}")


if __name__ == "__main__":
    init_db()
