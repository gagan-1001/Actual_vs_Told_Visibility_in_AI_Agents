"""
show_posts.py  --  prints posts next to their stance scores so you can judge
whether the scorer is right. No API calls.

Usage:
    python show_posts.py          (25 random clean posts + every post NOT at the most common score)
    python show_posts.py 50       (50 random clean posts + every post NOT at the most common score)
"""

import sqlite3
import sys

from config import DB_PATH

n = int(sys.argv[1]) if len(sys.argv) > 1 else 25
conn = sqlite3.connect(DB_PATH)
q = """SELECT p.stance_score, p.round_num, a.condition_actual_visibility, a.condition_told_visibility,
              a.nature, p.text
       FROM posts p JOIN agents a USING (agent_id)
       WHERE p.quality_flag IS NULL AND p.stance_score IS NOT NULL {where}
       ORDER BY {order}"""
cfg = dict(conn.execute("SELECT key, value FROM run_config").fetchall())
print(f"-3 = {cfg.get('pole_negative')}\n+3 = {cfg.get('pole_positive')}\n")

print(f"=== {n} RANDOM POSTS ===")
for s, r, a, t, nat, text in conn.execute(q.format(where="", order="RANDOM() LIMIT ?"), (n,)):
    print(f"[{s:+.0f}] r{r} A-{a}/T-{t} {nat:<11} {text}\n")

modal = conn.execute("""SELECT stance_score FROM posts WHERE quality_flag IS NULL AND stance_score IS NOT NULL
                        GROUP BY stance_score ORDER BY COUNT(*) DESC LIMIT 1""").fetchone()
modal = modal[0] if modal else 99
print(f"=== EVERY POST NOT SCORED {modal:+.0f} (the most common score) ===")
for s, r, a, t, nat, text in conn.execute(q.format(where=f"AND p.stance_score <> {modal}", order="p.stance_score")):
    print(f"[{s:+.0f}] r{r} A-{a}/T-{t} {nat:<11} {text}\n")
conn.close()
