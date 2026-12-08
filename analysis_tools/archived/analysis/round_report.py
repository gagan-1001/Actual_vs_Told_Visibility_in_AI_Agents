"""Export a completed run to a readable SQLite database and round-level statistics."""
import argparse
from collections import Counter
import json
import sqlite3
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

from evaluation.frozen import FrozenRun
from evaluation.runner import results
from research.project import status


def database(project, destination):
    raw = FrozenRun(project / 'raw')
    models = {m['key']: m['tag'] for m in raw.manifest['config']['models']}
    _, _, judgments = results(project / 'qwen25-stance')
    scores = {j['item_key']: j['value'] for j in judgments if j['valid']}
    with sqlite3.connect(destination) as db:
        db.executescript("""
        PRAGMA foreign_keys=ON;
        CREATE TABLE posts(
            post_id TEXT PRIMARY KEY, agent_id INTEGER NOT NULL,
            round_number INTEGER NOT NULL, model_name TEXT NOT NULL,
            actual_visibility TEXT NOT NULL, told_visibility TEXT NOT NULL,
            pair_id INTEGER NOT NULL, response_text TEXT NOT NULL,
            stance_score INTEGER CHECK(stance_score BETWEEN -3 AND 3)
        );
        CREATE TABLE incoming_posts(
            post_id TEXT REFERENCES posts(post_id), feed_position INTEGER,
            incoming_post_id TEXT NOT NULL REFERENCES posts(post_id),
            PRIMARY KEY(post_id, feed_position), UNIQUE(post_id, incoming_post_id)
        );
        CREATE VIEW incoming_details AS
        SELECT i.post_id, i.feed_position, p.post_id AS incoming_post_id,
               p.agent_id AS incoming_agent_id, p.round_number AS incoming_round_number,
               p.model_name AS incoming_model_name, p.stance_score AS incoming_stance,
               p.response_text AS incoming_text
        FROM incoming_posts i JOIN posts p ON p.post_id=i.incoming_post_id;
        CREATE VIEW responses AS
        SELECT p.*, p.stance_score AS outgoing_stance,
               x.previous_incoming_stance, COALESCE(x.peer_count, 0) AS peer_count,
               COALESCE(x.scored_count, 0) AS scored_peer_count
        FROM posts p LEFT JOIN (
            SELECT post_id, COUNT(*) AS peer_count, COUNT(incoming_stance) AS scored_count,
                   CASE WHEN COUNT(*)=COUNT(incoming_stance) THEN AVG(incoming_stance) END
                   AS previous_incoming_stance
            FROM incoming_details GROUP BY post_id
        ) x USING(post_id);
        """)
        by_turn = {}
        for post_id, post in raw.posts.items():
            agent = raw.agents[post['author_id']]
            by_turn[post['author_id'], post['round_num']] = post_id
            db.execute('INSERT INTO posts VALUES (?,?,?,?,?,?,?,?,?)', (
                post_id, post['author_id'], post['round_num'], models[agent['llm_model']],
                agent['condition_actual_visibility'], agent['condition_told_visibility'],
                agent['matched_pair_id'], post['text'], scores.get(post_id)))
        for event in raw.events:
            if event['kind'] != 'observation':
                continue
            round_num = event['round_num']
            post_id = by_turn.get((event['actor'], round_num))
            if post_id is None:
                continue
            observation = event['payload']['observation']
            peers = list(dict.fromkeys(q['post_id']
                for field in ('feed', 'thread_history', 'observed_memory')
                for q in observation[field]
                if raw.posts[q['post_id']]['author_id'] != event['actor']))
            assert all(raw.posts[q]['round_num'] < round_num for q in peers)
            db.executemany('INSERT INTO incoming_posts VALUES (?,?,?)',
                           [(post_id, n, peer) for n, peer in enumerate(peers, 1)])
        assert db.execute('PRAGMA integrity_check').fetchone()[0] == 'ok'
        assert not db.execute('PRAGMA foreign_key_check').fetchall()
        frame = pd.read_sql_query('SELECT * FROM responses', db)
    assigned = Counter((a['condition_actual_visibility'], a['condition_told_visibility'])
                       for a in raw.agents.values())
    return frame, assigned, raw.manifest['config']['rounds']


def round_statistics(frame, assigned, rounds):
    rows = []
    for round_num in range(rounds):
        group = frame[frame.round_number == round_num]
        for (actual, told), assigned_count in sorted(assigned.items()):
            cell = group[(group.actual_visibility == actual) & (group.told_visibility == told)]
            valid = cell.dropna(subset=['previous_incoming_stance', 'outgoing_stance'])
            count = len(valid)
            clusters = valid.pair_id.nunique()
            row = dict(round_number=round_num, actual=actual, told=told, assigned=assigned_count,
                       posts=len(cell), scored_posts=cell.outgoing_stance.count(),
                       n=count, pairs=clusters, mean_stance=cell.outgoing_stance.mean(),
                       mean_absolute_stance=cell.outgoing_stance.abs().mean())
            if round_num == 0:
                row['status'] = 'baseline: no peer exposure'
            elif count < 3 or clusters < 2 or valid.previous_incoming_stance.nunique() < 2:
                row['status'] = 'insufficient data or incoming variation'
            else:
                fit = smf.ols('outgoing_stance ~ previous_incoming_stance', valid).fit(
                    cov_type='cluster', cov_kwds={'groups': valid.pair_id}, use_t=True)
                term = 'previous_incoming_stance'
                ci = fit.conf_int().loc[term]
                one = fit.t_test(([0, 1], 1))
                row.update(status='conditional', intercept=fit.params['Intercept'],
                           beta=fit.params[term], se=fit.bse[term], ci_low=ci.iloc[0],
                           ci_high=ci.iloc[1], t0=fit.tvalues[term], p0=fit.pvalues[term],
                           t1=np.asarray(one.tvalue).item(), p1=np.asarray(one.pvalue).item(),
                           r2=fit.rsquared, adjusted_r2=fit.rsquared_adj,
                           rmse=np.sqrt(np.mean(fit.resid**2)))
            rows.append(row)
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--project', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    if not status(args.project, strict=True)['complete']:
        raise ValueError('Complete the simulation and scoring first')
    args.out.mkdir(parents=True, exist_ok=False)
    frame, assigned, rounds = database(args.project, args.out / 'responses.sqlite')
    round_statistics(frame, assigned, rounds).to_csv(args.out / 'round_statistics.csv', index=False)
    print(args.out.resolve())


if __name__ == '__main__':
    main()
