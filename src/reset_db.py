"""
reset_db.py  --  wipes the RESULTS of a run (posts, ties, round_context and
run_config = topic + poles) but keeps the schema. Run graph_init.py afterwards
to rebuild agents + network (same seed -> identical roster and graph).

Usage:
    python reset_db.py
"""

import sqlite3
from config import DB_PATH

conn = sqlite3.connect(DB_PATH)
existing = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
for table in ("posts", "ties", "round_context", "run_config", "manipulation_check", "score_validation",
              "likes", "followup"):
    if table in existing:
        conn.execute(f"DELETE FROM {table}")
conn.commit()
conn.close()

print(f"Cleared posts, ties, likes, follow decisions, round_context, manipulation_check, score_validation "
      f"and run_config (topic + poles) from {DB_PATH}.")
print("Next: python graph_init.py   then   python simulate.py")
