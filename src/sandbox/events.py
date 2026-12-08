"""Transactional, append-only event store with deterministic logical ordering."""
import contextlib
import json
import sqlite3
from pathlib import Path
from research.audit import canonical,sha

def protect_destination(path):
    root=Path(__file__).resolve().parents[1]
    protected=[root/'historical',root/'checkpoints']
    inventory=root/'provenance/historical_inventory.json'
    if inventory.exists():protected.append(Path(json.loads(inventory.read_text(encoding='utf-8'))['historical_root']))
    resolved=Path(path).resolve()
    if any(resolved==p.resolve() or resolved.is_relative_to(p.resolve()) for p in protected):
        raise PermissionError('Refusing writes inside historical references or preserved checkpoints')

@contextlib.contextmanager
def connection(path,readonly=False):
    path=Path(path).resolve()
    if not readonly and (path.parent/'completion.json').exists():raise PermissionError('Frozen simulation is read-only; evaluation must use separate storage')
    c=sqlite3.connect(path.as_uri()+'?mode=ro',uri=True) if readonly else sqlite3.connect(path,timeout=60)
    c.row_factory=sqlite3.Row
    try:
        if readonly:c.execute('PRAGMA query_only=ON')
        with c:yield c
    finally:c.close()

class Store:
    def __init__(self,path,create=False):
        self.path=Path(path)
        if create:
            protect_destination(self.path)
            # Additive migrations are allowed only on a sandbox-owned sidecar.
            if self.path.name!='sandbox.db':raise ValueError('Sandbox migrations require a sandbox.db sidecar')
            self.path.parent.mkdir(parents=True,exist_ok=True)
            self.migrate()
        elif not self.path.is_file():raise FileNotFoundError(self.path)
        self.verify()

    def migrate(self):
        with connection(self.path) as c:
            tables={r[0] for r in c.execute("SELECT name FROM sqlite_master WHERE type='table'")}
            if tables-{'sandbox_migrations','sandbox_events'}:raise ValueError('Refusing to migrate a non-sandbox database')
            for p in sorted((Path(__file__).parent/'migrations').glob('*.sql')):
                version=int(p.name.split('_')[0]);checksum=sha(p.read_bytes())
                if 'sandbox_migrations' in tables:
                    prior=c.execute('SELECT checksum FROM sandbox_migrations WHERE version=?',(version,)).fetchone()
                    if prior:
                        if prior[0]!=checksum:raise ValueError('Migration checksum drift')
                        continue
                # executescript handles schema atomically together with migration stamp.
                script='BEGIN IMMEDIATE;\n'+p.read_text(encoding='utf-8')+f"\nINSERT INTO sandbox_migrations VALUES ({version},'{checksum}');\nCOMMIT;"
                c.executescript(script);tables.add('sandbox_migrations')

    def events(self):
        with connection(self.path,True) as c:
            return [{**dict(r),'payload':json.loads(r['payload'])} for r in c.execute('SELECT * FROM sandbox_events ORDER BY seq')]

    def verify(self):
        with connection(self.path,True) as c:
            applied={r[0]:r[1] for r in c.execute('SELECT version,checksum FROM sandbox_migrations')}
        available={int(p.name.split('_')[0]):sha(p.read_bytes()) for p in (Path(__file__).parent/'migrations').glob('*.sql')}
        if applied!=available:raise ValueError('Migration version/checksum mismatch')
        previous='0'*64
        for i,e in enumerate(self.events(),1):
            body={k:e[k] for k in ['seq','event_key','kind','round_num','actor','origin','payload','prev_hash']}
            if e['seq']!=i or e['prev_hash']!=previous or sha(body)!=e['event_hash']:raise ValueError('Event log hash/order mismatch')
            previous=e['event_hash']

    def append(self,key,kind,round_num=-1,actor=None,payload=None,origin='engine'):
        self.append_many([(key,kind,round_num,actor,payload or {},origin)])

    def append_many(self,events):
        with connection(self.path) as c:
            c.execute('BEGIN IMMEDIATE')
            for key,kind,r,actor,payload,origin in events:
                previous=c.execute('SELECT seq,event_hash FROM sandbox_events ORDER BY seq DESC LIMIT 1').fetchone()
                existing=c.execute('SELECT kind,round_num,actor,payload,origin FROM sandbox_events WHERE event_key=?',(key,)).fetchone()
                if existing:
                    if tuple(existing)!=(kind,r,actor,canonical(payload),origin):raise ValueError(f'Idempotency conflict: {key}')
                    continue
                body={'seq':previous[0]+1 if previous else 1,'event_key':key,'kind':kind,'round_num':r,'actor':actor,'origin':origin,'payload':payload,'prev_hash':previous[1] if previous else '0'*64}
                c.execute('INSERT INTO sandbox_events VALUES (?,?,?,?,?,?,?,?,?)',(body['seq'],key,kind,r,actor,origin,canonical(payload),body['prev_hash'],sha(body)))

    def get(self,key):
        with connection(self.path,True) as c:
            row=c.execute('SELECT * FROM sandbox_events WHERE event_key=?',(key,)).fetchone()
            return {**dict(row),'payload':json.loads(row['payload'])} if row else None

    def observation(self,agent,round_num):
        event=self.get(f'observation:{round_num}:{agent}')
        if not event or event['actor']!=agent:raise PermissionError('No observation delivered to this agent/round')
        return event['payload']
