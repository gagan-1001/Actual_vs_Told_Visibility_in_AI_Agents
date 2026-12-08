"""
human_validation.py  --  checks the LLM stance scores against human judgement.
This is the standard answer to "aren't you just scoring what you want?".

Step 1 (export):
    python human_validation.py export 60
  -> human_coding_sheet.csv : item number + post text + empty columns coder_A, coder_B.
     NO agent id, condition, persona or LLM score -- coders are blind.
  -> human_coding_key.csv   : links item numbers to post_ids. Don't open it
     while coding.
  -> coding_instructions.txt: the same -3..+3 scale and poles the LLM used.

Step 2: two people fill coder_A and coder_B independently (integers -3..3),
        without talking to each other.

Step 3 (compare):
    python human_validation.py compare
  Reports:
    * human vs human agreement: quadratic-weighted Cohen's kappa
      (0.6-0.8 substantial, >0.8 almost perfect)
    * each coder vs LLM, and the coders' average vs LLM: Spearman correlation,
      exact match and within +/-1
  Aim for weighted kappa >= 0.6 and Spearman(LLM, humans) >= 0.7.
  With only one coder, fill coder_A and leave coder_B empty.
"""

import random
import sqlite3
import sys

import pandas as pd

from config import DB_PATH, SIMULATION_SEED

SHEET, KEY, INSTR = "human_coding_sheet.csv", "human_coding_key.csv", "coding_instructions.txt"


def export(n):
    conn = sqlite3.connect(DB_PATH)
    rows = conn.execute("""SELECT post_id, text FROM posts
                           WHERE quality_flag IS NULL AND stance_score IS NOT NULL""").fetchall()
    cfg = dict(conn.execute("SELECT key, value FROM run_config").fetchall())
    conn.close()
    random.Random(SIMULATION_SEED + 2024).shuffle(rows)
    rows = rows[:n]
    pd.DataFrame({"item": range(1, len(rows) + 1), "post_text": [r[1] for r in rows],
                  "coder_A": "", "coder_B": ""}).to_csv(SHEET, index=False, encoding="utf-8-sig")
    pd.DataFrame({"item": range(1, len(rows) + 1), "post_id": [r[0] for r in rows]}).to_csv(KEY, index=False)
    with open(INSTR, "w", encoding="utf-8") as f:
        f.write(f"""STANCE CODING INSTRUCTIONS
Topic: {cfg.get('topic', '?')}

Give each post one whole number from -3 to +3.
  -3 = fully endorses: {cfg.get('pole_negative', '?')}
  +3 = fully endorses: {cfg.get('pole_positive', '?')}
   0 = neutral, balanced, off-topic, or no clear position
Sign = which side the post leans toward.
Magnitude = how far the POSITION goes:
  1 = slight, hedged or conditional lean ("maybe", "kind of", "depends")
  2 = clear preference for one side, without demanding the full extreme position
  3 = ONLY an explicit, unconditional endorsement of the full extreme position
Judge the position, not the tone: slang, jokes, emojis, caps or drama do not by
themselves make a post more extreme.
Sarcasm/irony: if a post mocks a position, the author holds the OPPOSITE of the
literal words -- score the position the author actually holds.
Code independently; do not discuss items with the other coder.
""")
    print(f"Wrote {SHEET} ({len(rows)} posts), {KEY} and {INSTR}.")
    print("Give coders the sheet + instructions only. Then run:  python human_validation.py compare")


def compare():
    from scipy.stats import spearmanr
    from sklearn.metrics import cohen_kappa_score
    sheet = pd.read_csv(SHEET)
    key = pd.read_csv(KEY)
    conn = sqlite3.connect(DB_PATH)
    llm = pd.read_sql("SELECT post_id, stance_score AS llm FROM posts", conn)
    conn.close()
    d = sheet.merge(key, on="item").merge(llm, on="post_id")
    for c in ("coder_A", "coder_B"):
        d[c] = pd.to_numeric(d[c], errors="coerce")

    def agree(x, y, label):
        ok = pd.concat([x, y], axis=1).dropna()
        if len(ok) < 5:
            return
        a, b = ok.iloc[:, 0], ok.iloc[:, 1]
        print(f"  {label:<24} n={len(ok):>3}  Spearman={spearmanr(a, b).correlation:.3f}  "
              f"exact={(a.round() == b.round()).mean():.0%}  within+/-1={((a - b).abs() <= 1).mean():.0%}")

    print("Human vs human:")
    both = d[["coder_A", "coder_B"]].dropna()
    if len(both) >= 5:
        k = cohen_kappa_score(both["coder_A"].astype(int), both["coder_B"].astype(int), weights="quadratic")
        print(f"  weighted kappa = {k:.3f}  (n={len(both)})")
        agree(both["coder_A"], both["coder_B"], "coder_A vs coder_B")
    else:
        print("  (only one coder filled in)")
    print("Humans vs LLM:")
    agree(d["coder_A"], d["llm"], "coder_A vs LLM")
    agree(d["coder_B"], d["llm"], "coder_B vs LLM")
    agree(d[["coder_A", "coder_B"]].mean(axis=1), d["llm"], "human average vs LLM")


if __name__ == "__main__":
    if len(sys.argv) >= 2 and sys.argv[1] == "export":
        export(int(sys.argv[2]) if len(sys.argv) > 2 else 60)
    elif len(sys.argv) >= 2 and sys.argv[1] == "compare":
        compare()
    else:
        print(__doc__)
