"""
run_local.py  --  runs a whole experiment on ONE computer with Ollama (MODEL_SET=local),
fully offline. One model at a time fits in the GPU: for each round, each writer model
writes the posts of its own agents (safe: agents only read EARLIER rounds), then the
scorer scores every post and analysis.py writes the report.

Before the first run (see README "Lab desktop"):
    .env contains MODEL_SET=local (and N_AGENTS=48 for a pilot)
    python check_models.py           every model answers one real prompt; scorer self-test
    python db_setup.py
    python graph_init.py
Then:
    python run_local.py
If it stops (power cut, Ctrl-C), run it again: finished steps are skipped.
"""

import json
import os
import sqlite3
import subprocess
import sys
import time
import urllib.request

import config

OLLAMA = "http://localhost:11434"


def ollama(path, payload=None):
    req = urllib.request.Request(OLLAMA + path, data=None if payload is None else json.dumps(payload).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=600) as r:
        return json.loads(r.read() or b"{}")


def unload(model_name):
    """Frees the GPU before the next model loads."""
    try:
        ollama("/api/generate", {"model": model_name, "keep_alive": 0})
    except Exception as error:
        raise RuntimeError(f'Failed to unload {model_name}; stopping before loading another model') from error
    loaded = {m.get('name', m.get('model')) for m in ollama('/api/ps').get('models', [])}
    if model_name in loaded:
        raise RuntimeError(f'{model_name} is still loaded after unload')


def step_done(r, key):
    c = sqlite3.connect(config.DB_PATH)
    n_agents = c.execute("SELECT COUNT(*) FROM agents WHERE llm_model = ?", (key,)).fetchone()[0]
    n_posts = c.execute("SELECT COUNT(*) FROM posts p JOIN agents a ON a.agent_id = p.agent_id "
                        "WHERE p.round_num = ? AND a.llm_model = ?", (r, key)).fetchone()[0]
    c.close()
    return n_agents > 0 and n_posts >= n_agents


def run(*args):
    print(f"\n$ python {' '.join(args)}", flush=True)
    code = subprocess.call([sys.executable, *args])
    if code != 0:
        sys.exit(f"'{' '.join(args)}' stopped with exit code {code}. Fix the message above, then re-run "
                 f"python run_local.py (finished steps are skipped).")


def main():
    sys.exit('Use audited_run.py create/execute/score for prospective runs. This legacy runner is retained for inspection.')
    if config.MODEL_SET != "local":
        sys.exit("Set MODEL_SET=local in .env first.")
    try:
        have = {m["name"] for m in ollama("/api/tags").get("models", [])}
    except Exception as e:  # noqa: BLE001
        sys.exit(f"Ollama is not running on this computer ({e}). Start the Ollama app and try again.")
    need = [m["model"] for m in config.MODEL_POOL.values()] + [config.SCORER_MODEL["model"]]
    missing = [m for m in need if m not in have and m + ":latest" not in have]
    if missing:
        sys.exit("Not downloaded yet:\n" + "\n".join(f"    ollama pull {m}" for m in missing))
    if not os.path.exists(config.DB_PATH):
        sys.exit("No simulation.db: run  python db_setup.py  and  python graph_init.py  first.")

    subprocess.call([sys.executable, "set_run_config.py"])   # refuses harmlessly once posts exist
    t0 = time.time()
    for r in range(config.N_ROUNDS):
        for key, spec in config.MODEL_POOL.items():
            if step_done(r, key):
                print(f"round {r}, {key}: already done")
                continue
            print(f"\n=== {time.strftime('%H:%M')}  round {r}, {key} ({spec['model']})", flush=True)
            run("simulate.py", "--round", str(r), "--model", key)
            unload(spec["model"])
            if not step_done(r, key):
                sys.exit(f"round {r}, {key} is incomplete (see the messages above); re-run python run_local.py")
    print(f"\n=== {time.strftime('%H:%M')}  scoring  ({(time.time() - t0) / 60:.0f} min so far)", flush=True)
    run("stance_scorer.py")
    unload(config.SCORER_MODEL["model"])
    run("analysis.py")
    print(f"\nFinished in {(time.time() - t0) / 60:.0f} min. Report: analysis_outputs/report.md")


if __name__ == "__main__":
    main()
