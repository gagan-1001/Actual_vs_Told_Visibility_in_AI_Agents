"""Idempotent descriptive exports, explicitly labeled by data provenance."""
import csv
import json
import sqlite3
from collections import Counter
from pathlib import Path
from research import audit

def analyze(run_dir):
    run_dir=Path(run_dir)
    with sqlite3.connect((run_dir/'simulation.db').resolve().as_uri()+'?mode=ro',uri=True) as c:
        c.row_factory=sqlite3.Row
        posts=[dict(r) for r in c.execute('SELECT * FROM posts ORDER BY post_id')]
        contexts=[dict(r) for r in c.execute('SELECT * FROM round_context ORDER BY agent_id,round_num')]
    manifest=json.loads((run_dir/'manifest.json').read_text(encoding='utf-8'))
    key=audit.sha({'posts':posts,'contexts':contexts,'manifest':manifest,'reporting_version':1})
    out=run_dir/'analysis'/key
    if out.exists():
        expected=json.loads((out/'output_hashes.json').read_text())
        if any(audit.sha((out/name).read_bytes())!=value for name,value in expected.items()):
            raise ValueError('Existing analysis artifacts changed')
        return out
    out.mkdir(parents=True)
    counts=Counter(str(p['stance_score']) for p in posts if p['quality_flag'] is None and p['stance_score'] is not None)
    n=sum(counts.values())
    payload={'data_kind':'SYNTHETIC_ENGINEERING_FIXTURE' if manifest['backend']=='fake' else 'PROSPECTIVE_PILOT',
             'run_id':manifest['run_id'],'posts':len(posts),'scored_clean_posts':n,'missing_scores':sum(p['quality_flag'] is None and p['stance_score'] is None for p in posts),
             'score_counts':dict(counts),'modal_share':max(counts.values())/n if n else None,
             'inference':'Descriptive only. No confirmatory hypothesis tests.'}
    (out/'summary.json').write_text(json.dumps(payload,indent=2),encoding='utf-8')
    with (out/'posts.csv').open('w',newline='',encoding='utf-8') as stream:
        if posts:
            writer=csv.DictWriter(stream,fieldnames=list(posts[0]));writer.writeheader();writer.writerows(posts)
    (out/'output_hashes.json').write_text(json.dumps({p.name:audit.sha(p.read_bytes()) for p in out.iterdir() if p.is_file()},indent=2))
    return out
