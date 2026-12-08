"""Controlled legacy executor + event-sidecar bridge. No scientific prompt edits."""
import json
from pathlib import Path
from dataclasses import asdict
from research import audit
from sandbox.events import Store,connection
from sandbox.types import Observation,VisiblePost,Profile,Agent,Action
from sandbox.policies import ControlledPolicy
from sandbox.world import World

class ControlledAdapter:
    def __init__(self,run_dir):
        self.directory=Path(run_dir).resolve()
        import audited_run
        self.config,self.manifest=audited_run.load(self.directory)
        self.world=World.load(self.config.CONTEXT_PACK_PATH)
        if (self.directory/'world.md').exists() and audit.sha((self.directory/'world.md').read_bytes())!=self.world.sha256:raise ValueError('World hash mismatch')
        self.store=Store(self.directory/'sandbox.db',create=True)
        self.store.append('manifest','manifest',payload={'mode':'controlled','classification':'SYNTHETIC_ENGINEERING' if self.manifest['backend']=='fake' else 'PROSPECTIVE_PILOT',
                          'backend':self.manifest['backend'],'legacy_manifest_sha256':audit.sha(self.manifest),'world_sha256':self.world.sha256})
        self.store.append('world','world_spec',payload=self.world.record())
        for row in self.manifest['design']['agents']:
            self.store.append(f"agent:{row['agent_id']}",'agent_profile',actor=row['agent_id'],payload=row)
        edges=sorted([e['from_agent_id'],e['to_agent_id']] for e in self.manifest['design']['ties'])
        self.store.append('graph:0','graph_version',payload={'version':0,'edges':edges})
        self.policy=ControlledPolicy()

    @classmethod
    def create(cls,agents=48,rounds=3,backend='fake',destination=None,world_path=None,models=None,scorer=None):
        import audited_run
        root=Path(__file__).resolve().parents[1]
        if destination is not None:
            from sandbox.events import protect_destination
            protect_destination(destination)
        run=audited_run.create(agents,rounds,backend,destination,world_path or root/'context/bharatcar_brief.md',models,scorer)
        return cls(run)

    def execute(self,allow_inference=False,max_turns=None):
        import audited_run
        try:audited_run.execute(self.directory,allow_inference,max_turns)
        finally:self.sync()

    def score(self,allow_inference=False):
        import audited_run
        try:audited_run.score(self.directory,allow_inference)
        finally:self.sync()

    def sync(self):
        with audit.exclusive_run(self.directory):
            return self._sync()

    def _sync(self):
        import audited_run
        audited_run.load(self.directory) # Never project unverifiable/tampered results.
        self.store.verify()
        with connection(self.directory/'simulation.db',True) as c:
            agents={r['agent_id']:dict(r) for r in c.execute('SELECT * FROM agents')}
            posts=[dict(r) for r in c.execute('SELECT * FROM posts ORDER BY round_num,agent_id')]
            prompts={(r['agent_id'],r['round_num']):dict(r) for r in c.execute('SELECT * FROM audit_prompts')}
            checks={(r['agent_id'],r['round_num']):dict(r) for r in c.execute('SELECT * FROM manipulation_check')}
            calls=[dict(r) for r in c.execute('SELECT * FROM audit_inference ORDER BY started_utc,call_id')]
        order={key:i for i,key in enumerate(self.config.MODEL_POOL)}
        posts_by_pair={(p['agent_id'],p['round_num']):p for p in posts}
        for (aid,r),snap in sorted(prompts.items(),key=lambda item:(item[0][1],order[agents[item[0][0]]['llm_model']],item[0][0])):
            p=posts_by_pair.get((aid,r));row=agents[aid]
            feed=tuple(VisiblePost(str(x['post_id']),x['agent_id'],f"@u{x['agent_id']}",x['round_num'],x['text']) for x in json.loads(snap['feed']))
            own=tuple(VisiblePost(str(x['post_id']),aid,f'@u{aid}',x['round_num'],x['text']) for x in sorted(posts,key=lambda x:-x['round_num']) if x['agent_id']==aid and x['round_num']<r and x['quality_flag'] is None)[:self.config.MEMORY_WINDOW]
            obs=Observation(aid,r,row['persona_text'],self.world.context(json.loads(row['card_ids'])),row['told_follower_count'],feed,own,tuple(sorted({x.author for x in feed})),(),('post',),snap['prompt'])
            profile=Profile(aid,f'@u{aid}',row['persona_text'],self.config.MODEL_POOL[row['llm_model']]['model'],tuple(json.loads(row['card_ids'])),row['told_follower_count'])
            if Agent(profile,self.policy).request(obs)!=snap['prompt']:raise ValueError('Controlled prompt changed in adapter')
            self.store.append(f'observation:{r}:{aid}','observation',r,aid,obs.public())
            self.store.append(f'feed:{r}:{aid}','feed_delivery',r,aid,{'post_ids':[x.post_id for x in feed]})
            for call in calls:
                actor=json.loads(call['actor'])
                if actor.get('agent_id')==aid and actor.get('round_num')==r:
                    self.store.append('legacy-call:'+call['call_id'],'inference',r,aid,{'request':json.loads(call['request']),'response':call['response'],'metadata':json.loads(call['metadata'] or '{}'),'error':call['error'],'phase':actor.get('phase')},origin='fake_model' if self.manifest['backend']=='fake' else 'model')
            if p is None:continue
            clean=p['quality_flag'] is None
            action={'kind':'post','text':p['text']}
            self.store.append(f'action:{r}:{aid}','action_accepted' if clean else 'action_rejected',r,aid,
                              {'action':action,'quality_flag':p['quality_flag'],'generation_attempts':p['generation_attempts'],
                               'opportunity':'fixed_controlled_post','content_origin':'fake_model' if self.manifest['backend']=='fake' else 'model'},origin='engine')
            if clean:self.store.append('post:'+str(p['post_id']),'post_created',r,aid,asdict(VisiblePost(str(p['post_id']),aid,f'@u{aid}',r,p['text'])))
            if (aid,r) in checks:self.store.append(f'measurement:{r}:{aid}','measurement',r,aid,checks[(aid,r)],origin='fake_model' if self.manifest['backend']=='fake' else 'model')
            if p['stance_score'] is not None:
                self.store.append('score:'+str(p['post_id']),'score',r,aid,{'post_id':str(p['post_id']),'stance':p['stance_score'],'method':p['score_method'],'evaluator':self.config.SCORER_MODEL,'legacy_pole_orientation_key':p['post_id']},origin='fake_model' if self.manifest['backend']=='fake' else 'model')
        for call in calls:
            actor=json.loads(call['actor'])
            if actor.get('phase')=='scorer':self.store.append('legacy-call:'+call['call_id'],'inference',actor=actor.get('agent_id'),payload={'request':json.loads(call['request']),'response':call['response'],'metadata':json.loads(call['metadata'] or '{}'),'error':call['error'],'post_id':actor.get('post_id'),'phase':'scorer'},origin='fake_model' if self.manifest['backend']=='fake' else 'model')
        for r in range(self.config.N_ROUNDS):
            if audited_run.round_done(self.config,r):self.store.append(f'checkpoint:{r}','round_checkpoint',r,payload={'graph_version':0,'agents':sorted(agents)})

def import_history(database,output):
    """Read-only import for researcher inspection; not exact historical prompt replay."""
    database=Path(database).resolve();before=audit.sha(database.read_bytes())
    store=Store(Path(output)/'sandbox.db',create=True)
    store.append('manifest','manifest',payload={'mode':'historical_reference','classification':'HISTORICAL_PILOT_NOT_CONFIRMATORY','database_sha256':before,'exact_prompt_replay':False})
    with connection(database,True) as c:
        agents=[dict(r) for r in c.execute('SELECT * FROM agents ORDER BY agent_id')]
        posts={r['post_id']:dict(r) for r in c.execute('SELECT * FROM posts')}
        contexts=[dict(r) for r in c.execute('SELECT * FROM round_context ORDER BY round_num,agent_id')]
        edges=[list(r) for r in c.execute('SELECT from_agent_id,to_agent_id FROM ties WHERE round_num=0 ORDER BY 1,2')]
    for a in agents:store.append(f"agent:{a['agent_id']}",'agent_profile',actor=a['agent_id'],payload=a)
    store.append('graph:0','graph_version',payload={'version':0,'edges':edges})
    for p in sorted(posts.values(),key=lambda p:(p['round_num'],p['agent_id'])):
        store.append('legacy-post:'+str(p['post_id']),'historical_post',p['round_num'],p['agent_id'],p,origin='historical_record')
    for ctx in contexts:
        feed=[posts[pid] for pid in json.loads(ctx['incoming_posts_shown'])]
        if any(p['round_num']>=ctx['round_num'] for p in feed):raise ValueError('Historical same-round feed reference')
        store.append(f"feed:{ctx['round_num']}:{ctx['agent_id']}",'feed_delivery',ctx['round_num'],ctx['agent_id'],{'post_ids':[str(p['post_id']) for p in feed]},origin='historical_record')
    if audit.sha(database.read_bytes())!=before:raise ValueError('Historical database changed during import')
    return store
