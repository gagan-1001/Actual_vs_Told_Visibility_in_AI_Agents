"""Offline checks on recorded observations and independent OLS reproduction."""
from pathlib import Path
from collections import Counter
import csv
import json
import sqlite3
import unittest

ROOT = Path(__file__).resolve().parents[1]


class SavedResults(unittest.TestCase):
    def setUp(self):
        self.db = sqlite3.connect((ROOT / 'results/responses.sqlite').as_uri() + '?mode=ro', uri=True)
        self.addCleanup(self.db.close)

    def test_database_integrity(self):
        self.assertEqual(self.db.execute('PRAGMA integrity_check').fetchall(), [('ok',)])
        self.assertEqual(self.db.execute('PRAGMA foreign_key_check').fetchall(), [])

    def test_counts_and_score_coverage(self):
        self.assertEqual(self.db.execute('SELECT COUNT(*), COUNT(stance_score) FROM posts').fetchone(), (2498, 2498))
        self.assertEqual(self.db.execute('SELECT round_number,COUNT(*) FROM posts GROUP BY round_number').fetchall(), [(0,498),(1,500),(2,500),(3,500),(4,500)])
        self.assertEqual(self.db.execute('SELECT COUNT(*) FROM incoming_posts').fetchone()[0], 9948)
        self.assertEqual(self.db.execute('SELECT COUNT(*) FROM posts WHERE stance_score NOT BETWEEN -3 AND 3').fetchone()[0], 0)

    def test_round_isolation_and_no_self_feed(self):
        invalid = self.db.execute('''SELECT COUNT(*) FROM incoming_posts i
          JOIN posts p ON p.post_id=i.post_id JOIN posts q ON q.post_id=i.incoming_post_id
          WHERE q.round_number != p.round_number-1 OR q.agent_id=p.agent_id''').fetchone()[0]
        self.assertEqual(invalid, 0)

    def test_balanced_interaction_cells(self):
        rows = self.db.execute('''SELECT round_number,actual_visibility,told_visibility,COUNT(*)
          FROM posts WHERE round_number>0 GROUP BY 1,2,3''').fetchall()
        self.assertEqual(len(rows),16)
        self.assertTrue(all(row[-1]==125 for row in rows))

    def test_independent_signed_ols(self):
        with (ROOT / 'results/round_statistics.csv').open(encoding='utf-8') as stream:
            rows = list(csv.DictReader(stream))
        tested=0
        for row in rows:
            if row['round_number']=='0':
                continue
            points=self.db.execute('''SELECT previous_incoming_stance,outgoing_stance FROM responses
              WHERE round_number=? AND actual_visibility=? AND told_visibility=?''',
              (int(row['round_number']),row['actual'],row['told'])).fetchall()
            self.assertEqual(len(points),125)
            self.assertTrue(all(x is not None and y is not None for x,y in points))
            xm=sum(x for x,y in points)/len(points);ym=sum(y for x,y in points)/len(points)
            beta=sum((x-xm)*(y-ym) for x,y in points)/sum((x-xm)**2 for x,y in points)
            self.assertAlmostEqual(beta,float(row['beta']),places=10)
            self.assertAlmostEqual(ym-beta*xm,float(row['intercept']),places=10)
            tested+=1
        self.assertEqual(tested,16)

    def test_locked_graph_and_pairs(self):
        d=json.loads((ROOT/'src/examples/locked_design.json').read_text())
        self.assertEqual(len(d['agents']),500)
        self.assertEqual(len(d['edges']),6244)
        self.assertEqual(len({tuple(e) for e in d['edges']}),6244)
        self.assertTrue(all(a!=b for a,b in d['edges']))
        cells=Counter((a['condition_actual_visibility'],a['condition_told_visibility']) for a in d['agents'])
        self.assertEqual(sorted(cells.values()),[125]*4)
        for left,right in d['pairs']:
            a,b=d['agents'][left],d['agents'][right]
            self.assertEqual(a['planned_feed_authors'],b['planned_feed_authors'])
            self.assertEqual(len(set(a['planned_feed_authors'])),5)
            self.assertNotEqual(a['condition_told_visibility'],b['condition_told_visibility'])


if __name__ == '__main__':
    unittest.main()
