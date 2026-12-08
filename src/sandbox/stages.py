"""Completion freeze is distinct from initialization. No evaluator implementation."""
import json
import os
import stat
from pathlib import Path
from research.audit import canonical,sha
from sandbox.events import Store,connection

def raw_files(run):
    run=Path(run)
    files=[run/'sandbox.db',run/'initial_manifest.json']
    for folder in ['pack','source_snapshot']:files+=sorted(p for p in (run/folder).rglob('*') if p.is_file())
    if any(p.is_symlink() or not p.resolve().is_relative_to(run.resolve()) for p in files):raise ValueError('Unsafe raw artifact path')
    return {p.relative_to(run).as_posix():sha(p.read_bytes()) for p in files}

def verify_complete(run):
    run=Path(run)
    if not (run/'completion.json').is_file():raise ValueError('Simulation is not frozen complete')
    payload=json.loads((run/'completion.json').read_text(encoding='utf-8'))
    expected=(run/'completion.sha256').read_text(encoding='ascii').strip()
    if sha(payload)!=expected or payload['raw_files']!=raw_files(run) or sha(payload['raw_files'])!=payload['content_hash']:raise ValueError('Frozen raw content hash mismatch')
    Store(run/'sandbox.db').verify()
    with connection(run/'sandbox.db',True) as c:
        if c.execute('PRAGMA integrity_check').fetchone()[0]!='ok':raise ValueError('Frozen database integrity failure')
    return payload

def freeze(run):
    from research.audit import exclusive_run
    with exclusive_run(run):return _freeze(run)

def _freeze(run):
    run=Path(run)
    if (run/'completion.json').exists():
        payload=verify_complete(run)
        for name in [*payload['raw_files'],'completion.json','completion.sha256']:os.chmod(run/name,stat.S_IREAD)
        return payload
    manifest=json.loads((run/'initial_manifest.json').read_text(encoding='utf-8'))
    store=Store(run/'sandbox.db')
    for r in range(manifest['config']['rounds']):
        if not store.get(f'checkpoint:{r}'):raise ValueError('Cannot freeze incomplete simulation')
        for a in manifest['agents']:
            if not store.get(f"turn:{r}:{a['agent_id']}"):raise ValueError('Missing completed opportunity')
    store.append('simulation_complete','simulation_completed',payload={'protocol_id':manifest['protocol_id'],'status':'SIMULATION_COMPLETE'})
    # All connections are closed before hashing; journal sidecars must be absent.
    if any((run/name).exists() for name in ['sandbox.db-wal','sandbox.db-journal']):raise ValueError('Unsettled database journal')
    files=raw_files(run)
    payload={'schema_version':1,'run_id':manifest['run_id'],'protocol_id':manifest['protocol_id'],'status':'SIMULATION_COMPLETE','content_hash':sha(files),'raw_files':files,
             'event_count':len(store.events()),'last_event_hash':store.events()[-1]['event_hash'],'evaluation_started':False}
    hash_file=run/'completion.sha256'
    if hash_file.exists():
        if hash_file.read_text(encoding='ascii').strip()!=sha(payload):raise ValueError('Interrupted completion hash conflict')
    else:
        with hash_file.open('x',encoding='ascii') as f:f.write(sha(payload)+'\n')
    temporary=run/'completion.pending'
    if temporary.exists():
        if temporary.read_text(encoding='utf-8')!=canonical(payload):raise ValueError('Interrupted completion payload conflict')
    else:
        with temporary.open('x',encoding='utf-8') as f:f.write(canonical(payload))
    os.replace(temporary,run/'completion.json')
    for name in [*files,'completion.json','completion.sha256']:os.chmod(run/name,stat.S_IREAD)
    return verify_complete(run)
