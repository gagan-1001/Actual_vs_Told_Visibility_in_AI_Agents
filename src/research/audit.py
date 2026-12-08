"""Manifests, append-only inference records, prompt snapshots, and invariant checks.

Hashes detect accidental drift; these are not signatures or a defense against an
administrator rewriting both database and manifest. Archive externally for that.
"""
import contextlib
import contextvars
import hashlib
import json
import sqlite3
import uuid
import os
from datetime import datetime, timezone
from pathlib import Path

ACTOR = contextvars.ContextVar('audit_actor', default=None)
SCHEMA = """
CREATE TABLE IF NOT EXISTS audit_manifest (id INTEGER PRIMARY KEY CHECK(id=1), payload TEXT NOT NULL, sha256 TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS audit_prompts (
 agent_id INTEGER NOT NULL, round_num INTEGER NOT NULL, prompt TEXT NOT NULL,
 prompt_sha256 TEXT NOT NULL, feed TEXT NOT NULL, PRIMARY KEY(agent_id,round_num));
CREATE TABLE IF NOT EXISTS audit_inference (
 call_id TEXT PRIMARY KEY, actor TEXT NOT NULL, request TEXT NOT NULL,
 started_utc TEXT NOT NULL, response TEXT, metadata TEXT, error TEXT, finished_utc TEXT);
CREATE TABLE IF NOT EXISTS audit_events (
 event_id INTEGER PRIMARY KEY, time_utc TEXT NOT NULL, kind TEXT NOT NULL, payload TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS audit_commits (
 kind TEXT NOT NULL, entity TEXT NOT NULL, payload TEXT NOT NULL, sha256 TEXT NOT NULL,
 PRIMARY KEY(kind,entity));
CREATE TRIGGER IF NOT EXISTS commits_no_update BEFORE UPDATE ON audit_commits BEGIN SELECT RAISE(ABORT,'immutable result seal'); END;
CREATE TRIGGER IF NOT EXISTS commits_no_delete BEFORE DELETE ON audit_commits BEGIN SELECT RAISE(ABORT,'immutable result seal'); END;
CREATE TRIGGER IF NOT EXISTS manifest_no_update BEFORE UPDATE ON audit_manifest BEGIN SELECT RAISE(ABORT,'immutable manifest'); END;
CREATE TRIGGER IF NOT EXISTS manifest_no_delete BEFORE DELETE ON audit_manifest BEGIN SELECT RAISE(ABORT,'immutable manifest'); END;
CREATE TRIGGER IF NOT EXISTS prompts_no_update BEFORE UPDATE ON audit_prompts BEGIN SELECT RAISE(ABORT,'immutable prompt'); END;
CREATE TRIGGER IF NOT EXISTS prompts_no_delete BEFORE DELETE ON audit_prompts BEGIN SELECT RAISE(ABORT,'immutable prompt'); END;
"""

def now():
    return datetime.now(timezone.utc).isoformat()

def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), ensure_ascii=False, allow_nan=False)

def sha(value):
    if not isinstance(value, bytes):
        value = canonical(value).encode('utf-8')
    return hashlib.sha256(value).hexdigest()

@contextlib.contextmanager
def connect(database):
    c = sqlite3.connect(database, timeout=60)
    c.execute('PRAGMA foreign_keys=ON')
    try:
        with c:
            yield c
    finally:
        c.close()

def source_files(root):
    root = Path(root)
    found = list(root.glob('*.py')) + list((root/'research').glob('*.py')) + list((root/'context').glob('*.md'))
    for folder,patterns in [('scripts',['*.py','*.ps1']),('analysis',['*.py']),('tests',['*.py']),('hpc',['*.sh','*.slurm','*.py'])]:
        for pattern in patterns:
            found.extend((root/folder).glob(pattern))
    found.extend(p for p in [root/'requirements.txt',root/'requirements-sandbox.txt',root/'provenance/requirements-resolved.txt'] if p.exists())
    for folder in ['sandbox','examples','evaluation']:
        found.extend(p for p in (root/folder).rglob('*') if p.is_file() and p.suffix in {'.py','.sql','.json','.html'})
    return {p.relative_to(root).as_posix(): p for p in sorted(found)}

def source_hashes(root):
    return {name: sha(p.read_bytes()) for name,p in source_files(root).items()}

def config_snapshot(config):
    values = {}
    for k,v in vars(config).items():
        if not k.isupper() or any(s in k for s in ('API_KEY', 'TOKEN', 'SECRET', 'PASSWORD')) and not k.startswith('MAX_OUTPUT_TOKENS'):
            continue
        if isinstance(v, (str, int, float, bool, dict, list, tuple, type(None))):
            values[k] = v
    # JSON-normalize tuples before comparison on resume.
    return json.loads(canonical(values))

def design_snapshot(database):
    with connect(database) as c:
        c.row_factory = sqlite3.Row
        return {t: [dict(r) for r in c.execute(f'SELECT * FROM {t} ORDER BY '+order)]
                for t,order in [('agents','agent_id'),('ties','from_agent_id,to_agent_id,round_num'),('run_config','key')]}

def freeze(run_dir, root, config, identity, backend):
    run_dir = Path(run_dir)
    database = run_dir/'simulation.db'
    with connect(database) as c:
        if c.execute('SELECT COUNT(*) FROM posts').fetchone()[0]:
            raise ValueError('Cannot retrospectively freeze a run with posts')
        c.executescript(SCHEMA)
    payload = {'schema_version':1, 'run_id':run_dir.name, 'created_utc':now(),
               'status':'engineering' if backend=='fake' else 'prospective_pilot_unapproved',
               'backend':backend, 'config':config_snapshot(config), 'sources':source_hashes(root),
               'world_file_sha256':sha(Path(config.CONTEXT_PACK_PATH).read_bytes()),
               'design':design_snapshot(database), 'model_identity':identity,
               'inference_deterministic':backend=='fake',
               'environment':environment_snapshot()}
    data = canonical(payload)
    with (run_dir/'manifest.json').open('x', encoding='utf-8') as stream:
        stream.write(data+'\n')
    with (run_dir/'manifest.sha256').open('x', encoding='ascii') as stream:
        stream.write(sha(payload)+'\n')
    snapshot = run_dir/'source_snapshot'
    for name,p in source_files(root).items():
        dest=snapshot/name
        dest.parent.mkdir(parents=True, exist_ok=True)
        with dest.open('xb') as stream:
            stream.write(p.read_bytes())
    with connect(database) as c:
        c.execute('INSERT INTO audit_manifest VALUES (1,?,?)',(data,sha(payload)))
    return payload

def environment_snapshot():
    import importlib.metadata
    import platform
    import sys
    packages = {d.metadata['Name']: d.version for d in importlib.metadata.distributions() if d.metadata['Name']}
    return {'python':sys.version, 'platform':platform.platform(), 'packages':dict(sorted(packages.items()))}

def verify(run_dir, root, config):
    run_dir=Path(run_dir)
    payload=json.loads((run_dir/'manifest.json').read_text(encoding='utf-8'))
    expected=(run_dir/'manifest.sha256').read_text().strip()
    if sha(payload)!=expected:
        raise ValueError('Manifest hash mismatch')
    with connect(run_dir/'simulation.db') as c:
        row=c.execute('SELECT payload,sha256 FROM audit_manifest WHERE id=1').fetchone()
    if not row or row[1]!=expected or canonical(json.loads(row[0]))!=canonical(payload):
        raise ValueError('Database/file manifest disagreement')
    for name, actual in [('sources',source_hashes(root)), ('config',config_snapshot(config)), ('design',design_snapshot(run_dir/'simulation.db'))]:
        if payload[name]!=actual:
            raise ValueError(f'Resume rejected: {name} changed')
    for name,expected_hash in payload['sources'].items():
        if sha((run_dir/'source_snapshot'/name).read_bytes())!=expected_hash:
            raise ValueError(f'Archived source changed: {name}')
    if payload['environment'] != environment_snapshot():
        raise ValueError('Resume rejected: Python/package environment changed')
    if 'world_file_sha256' in payload and sha(Path(config.CONTEXT_PACK_PATH).read_bytes())!=payload['world_file_sha256']:
        raise ValueError('Resume rejected: world file changed')
    verify_results(run_dir/'simulation.db')
    return payload

@contextlib.contextmanager
def exclusive_run(run_dir):
    lock=Path(run_dir)/'execution.lock'
    with lock.open('x',encoding='utf-8') as stream:
        stream.write(canonical({'pid':os.getpid(),'created_utc':now()}))
    try:
        yield
    finally:
        lock.unlink()

def rowdict(cursor):
    row=cursor.fetchone()
    return dict(zip([d[0] for d in cursor.description],row)) if row is not None else None

def result_payload(c,kind,entity):
    if kind=='score':
        return rowdict(c.execute('SELECT post_id,stance_score,score_method FROM posts WHERE post_id=?',(int(entity),)))
    aid,r=map(int,entity.split(':'))
    if kind=='post':
        post=rowdict(c.execute('SELECT post_id,agent_id,round_num,text,raw_text,quality_flag,generation_attempts,timestamp FROM posts WHERE agent_id=? AND round_num=?',(aid,r)))
        ctx=rowdict(c.execute('SELECT * FROM round_context WHERE agent_id=? AND round_num=?',(aid,r)))
        return {'post':post,'context':ctx}
    if kind=='followup':
        return {table:rowdict(c.execute(f'SELECT * FROM {table} WHERE agent_id=? AND round_num=?',(aid,r))) for table in ['manipulation_check','followup']}
    raise ValueError('Unknown seal kind')

def seal(c,kind,entity):
    payload=result_payload(c,kind,entity)
    c.execute('INSERT INTO audit_commits VALUES (?,?,?,?)',(kind,entity,canonical(payload),sha(payload)))

def verify_results(database):
    with connect(database) as c:
        for kind,entity,data,expected in c.execute('SELECT kind,entity,payload,sha256 FROM audit_commits').fetchall():
            if sha(json.loads(data))!=expected or canonical(result_payload(c,kind,entity))!=data:
                raise ValueError(f'Resume rejected: recorded {kind} result changed ({entity})')
        for aid,r,pid,score in c.execute('SELECT agent_id,round_num,post_id,stance_score FROM posts').fetchall():
            if not c.execute("SELECT 1 FROM audit_commits WHERE kind='post' AND entity=?",(f'{aid}:{r}',)).fetchone():
                raise ValueError('Unsealed post; cannot resume legacy data as a prospective run')
            if not c.execute('SELECT 1 FROM audit_prompts WHERE agent_id=? AND round_num=?',(aid,r)).fetchone():
                raise ValueError('Post without exact prompt record')
            if score is not None and not c.execute("SELECT 1 FROM audit_commits WHERE kind='score' AND entity=?",(str(pid),)).fetchone():
                raise ValueError('Unsealed score')

@contextlib.contextmanager
def actor(database, **fields):
    token=ACTOR.set({'database':str(database), **fields})
    try:
        yield
    finally:
        ACTOR.reset(token)

def begin_call(request):
    who=ACTOR.get()
    if who is None:
        raise RuntimeError('Inference requires an audited actor context')
    call_id=str(uuid.uuid4())
    with connect(who['database']) as c:
        c.execute('INSERT INTO audit_inference(call_id,actor,request,started_utc) VALUES (?,?,?,?)',
                  (call_id,canonical({k:v for k,v in who.items() if k!='database'}),canonical(request),now()))
    return call_id

def end_call(call_id, response=None, metadata=None, error=None):
    who=ACTOR.get()
    with connect(who['database']) as c:
        updated=c.execute('UPDATE audit_inference SET response=?,metadata=?,error=?,finished_utc=? WHERE call_id=? AND finished_utc IS NULL',
                          (response,canonical(metadata or {}),error,now(),call_id)).rowcount
        if updated!=1:
            raise RuntimeError('Inference attempt cannot be overwritten')

def event(database, kind, payload):
    with connect(database) as c:
        c.execute('INSERT INTO audit_events(time_utc,kind,payload) VALUES (?,?,?)',(now(),kind,canonical(payload)))

def store_prompt(database, agent_id, round_num, prompt, shown_ids):
    with connect(database) as c:
        c.row_factory=sqlite3.Row
        feed=[]
        for pid in shown_ids:
            p=c.execute('SELECT post_id,agent_id,round_num,text,quality_flag FROM posts WHERE post_id=?',(pid,)).fetchone()
            if p is None or p['round_num']>=round_num or p['quality_flag'] is not None:
                raise ValueError('Round isolation or clean-feed invariant violated')
            tie=c.execute('SELECT 1 FROM ties WHERE from_agent_id=? AND to_agent_id=? AND round_num<=? AND (ended_round IS NULL OR ended_round>?)',
                          (agent_id,p['agent_id'],round_num,round_num)).fetchone()
            if not tie:
                raise ValueError('Feed post is not from a followed account')
            feed.append(dict(p))
        data=(prompt,sha(prompt.encode()),canonical(feed))
        prior=c.execute('SELECT prompt,prompt_sha256,feed FROM audit_prompts WHERE agent_id=? AND round_num=?',(agent_id,round_num)).fetchone()
        if prior and tuple(prior)!=data:
            raise ValueError('Resume rejected: exact prompt/feed changed')
        if not prior:
            c.execute('INSERT INTO audit_prompts VALUES (?,?,?,?,?)',(agent_id,round_num,*data))

def replay(database, agent_id, round_num):
    with connect(database) as c:
        row=c.execute('SELECT prompt,prompt_sha256,feed FROM audit_prompts WHERE agent_id=? AND round_num=?',(agent_id,round_num)).fetchone()
        if not row:
            raise ValueError('No exact prompt record; legacy reconstruction is not exact replay')
        if sha(row[0].encode())!=row[1]:
            raise ValueError('Prompt hash mismatch')
        calls=[dict(zip(['call_id','actor','request','response','metadata','error'],r)) for r in c.execute(
            'SELECT call_id,actor,request,response,metadata,error FROM audit_inference ORDER BY started_utc,call_id')
            if json.loads(r[1]).get('agent_id')==agent_id and json.loads(r[1]).get('round_num')==round_num]
    return {'agent_id':agent_id,'round_num':round_num,'prompt':row[0],'prompt_sha256':row[1],'feed':json.loads(row[2]),'calls':calls}

def validate_network(database, n_agents, models, diets):
    from collections import Counter
    design=design_snapshot(database)
    agents=design['agents']; ties=design['ties']
    ids={a['agent_id'] for a in agents}
    if len(ids)!=n_agents:
        raise ValueError('Agent count mismatch')
    seen=set(); indegree=Counter(); outdegree=Counter()
    for tie in ties:
        u,v=tie['from_agent_id'],tie['to_agent_id']
        if u not in ids or v not in ids or u==v or (u,v) in seen:
            raise ValueError('Invalid edge, self-loop, or duplicate')
        seen.add((u,v)); indegree[v]+=1; outdegree[u]+=1
    balance=[]
    degrees={}
    for actual in ['LOW','HIGH']:
        for told in ['LOW','HIGH']:
            group=[a for a in agents if a['condition_actual_visibility']==actual and a['condition_told_visibility']==told]
            if len(group)!=n_agents//4:
                raise ValueError('Cell-size imbalance')
            counts=Counter((a['llm_model'],a['info_diet']) for a in group)
            if set(counts)!={(m,d) for m in models for d in diets} or len(set(counts.values()))!=1:
                raise ValueError('Incomplete or unbalanced model x diet blocks')
            balance.append(counts)
            degrees[actual+':'+told]={'in': [indegree[a['agent_id']] for a in group], 'out':[outdegree[a['agent_id']] for a in group]}
    if any(x!=balance[0] for x in balance):
        raise ValueError('Model/diet imbalance across treatment cells')
    for a in agents:
        if indegree[a['agent_id']]<a['attention_indegree_target'] or outdegree[a['agent_id']]<1:
            raise ValueError('Visibility target floor or nonempty feed violated')
    lows=[indegree[a['agent_id']] for a in agents if a['condition_actual_visibility']=='LOW']
    highs=[indegree[a['agent_id']] for a in agents if a['condition_actual_visibility']=='HIGH']
    if max(lows)>=min(highs):
        raise ValueError('Actual visibility groups overlap')
    return {'degrees':degrees,'edges':len(ties),'exact_target_mismatches':sum(indegree[a['agent_id']]!=a['attention_indegree_target'] for a in agents)}
