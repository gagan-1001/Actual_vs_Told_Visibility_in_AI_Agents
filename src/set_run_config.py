"""
set_run_config.py  --  sets the topic and the -3/+3 poles of a run WITHOUT typing,
for batch jobs (HPC) where nobody can answer simulate.py's questions.
Use the exact topic and poles written in PREREGISTRATION_v3.md. Run after
graph_init.py and before simulate.py. Refuses to change them once posts exist.

Usage:
    python set_run_config.py                      (DEFAULT_TOPIC + the BharatCar poles below)
    python set_run_config.py --topic "..." --neg "..." --pos "..."
"""

import argparse
import sqlite3

from config import DB_PATH, DEFAULT_TOPIC

NEG = "the government should lift the ban now and let Uber, InDrive and all ride-hailing apps operate freely"
POS = "the government should keep the ban permanently and make BharatCar the only legal ride-hailing platform"

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--topic", default=DEFAULT_TOPIC)
    ap.add_argument("--neg", default=NEG, help="-3 pole")
    ap.add_argument("--pos", default=POS, help="+3 pole")
    a = ap.parse_args()
    conn = sqlite3.connect(DB_PATH)
    if conn.execute("SELECT COUNT(*) FROM posts").fetchone()[0]:
        conn.close()
        raise SystemExit("Posts already exist: the topic and poles of this run can no longer change.")
    for k, v in (("topic", a.topic), ("pole_negative", a.neg), ("pole_positive", a.pos)):
        conn.execute("INSERT OR REPLACE INTO run_config (key, value) VALUES (?, ?)", (k, v))
    conn.commit()
    conn.close()
    print(f"Set for this run:\n  topic: {a.topic}\n  -3 = {a.neg}\n  +3 = {a.pos}")
