"""Separate immutable evaluation datasets. No writable connection to raw storage."""
import contextlib
import json
import sqlite3
from pathlib import Path
from research.audit import canonical,sha

SCHEMA='''
CREATE TABLE evaluation_manifest(id INTEGER PRIMARY KEY CHECK(id=1),payload TEXT NOT NULL,sha256 TEXT NOT NULL);
CREATE TABLE items(item_key TEXT PRIMARY KEY,payload TEXT NOT NULL,orientation TEXT NOT NULL,prompt TEXT NOT NULL,prompt_sha256 TEXT NOT NULL);
CREATE TABLE calls(call_id INTEGER PRIMARY KEY,item_key TEXT NOT NULL REFERENCES items(item_key),attempt INTEGER NOT NULL,request TEXT NOT NULL,started_utc TEXT NOT NULL,raw_response TEXT,error TEXT,finished_utc TEXT,UNIQUE(item_key,attempt));
CREATE TABLE results(item_key TEXT PRIMARY KEY REFERENCES items(item_key),call_id INTEGER NOT NULL REFERENCES calls(call_id),value INTEGER,category TEXT,valid INTEGER NOT NULL,validation_flags TEXT NOT NULL,rationale TEXT,uncertainty_notes TEXT,timestamp_utc TEXT NOT NULL);
'''

@contextlib.contextmanager
def connect(file,readonly=False):
    file=Path(file).resolve()
    if not readonly:
        if file.name!='evaluation.db' or not (file.parent/'evaluation_manifest.json').is_file():raise PermissionError('Evaluation writer accepts evaluation-owned databases only')
        if (file.parent/'evaluation_complete.json').exists():raise PermissionError('Completed evaluation is read-only; create a new version')
    c=sqlite3.connect(file.as_uri()+'?mode=ro',uri=True) if readonly else sqlite3.connect(file,timeout=60)
    c.row_factory=sqlite3.Row;c.execute('PRAGMA foreign_keys=ON')
    try:
        if readonly:c.execute('PRAGMA query_only=ON')
        with c:yield c
    finally:c.close()

def initialize(folder,manifest,items):
    folder=Path(folder)
    with (folder/'evaluation_manifest.json').open('x',encoding='utf-8') as f:f.write(canonical(manifest))
    with connect(folder/'evaluation.db') as c:
        c.executescript(SCHEMA)
        for table in ['evaluation_manifest','items','results']:
            for verb in ['UPDATE','DELETE']:
                c.execute(f"CREATE TRIGGER {table}_no_{verb.lower()} BEFORE {verb} ON {table} BEGIN SELECT RAISE(ABORT,'immutable evaluation record'); END")
        c.execute("CREATE TRIGGER calls_no_delete BEFORE DELETE ON calls BEGIN SELECT RAISE(ABORT,'immutable evaluation call'); END")
        c.execute("CREATE TRIGGER calls_final_no_update BEFORE UPDATE ON calls WHEN OLD.finished_utc IS NOT NULL BEGIN SELECT RAISE(ABORT,'immutable finalized response'); END")
        c.execute('INSERT INTO evaluation_manifest VALUES (1,?,?)',(canonical(manifest),sha(manifest)))
        c.executemany('INSERT INTO items VALUES (?,?,?,?,?)',[(item['post_id'],canonical(item),canonical(o),prompt,sha(prompt.encode())) for item,prompt,o in items])

def read_manifest(folder):
    folder=Path(folder);m=json.loads((folder/'evaluation_manifest.json').read_text(encoding='utf-8'))
    with connect(folder/'evaluation.db',True) as c:row=c.execute('SELECT payload,sha256 FROM evaluation_manifest WHERE id=1').fetchone()
    if not row or row['payload']!=canonical(m) or row['sha256']!=sha(m):raise ValueError('Evaluation manifest mismatch')
    return m
