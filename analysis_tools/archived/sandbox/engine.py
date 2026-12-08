"""Exploratory event-sourced engine; controlled mode uses compatibility.py.

The round's graph/feed snapshot is fixed before the first decision. Decisions
commit sequentially in immutable agent-ID order. Graph mutations are staged and
take effect only at the next round. Resuming reuses committed observations and
inference responses instead of calling a model again for completed turns.
"""
import json
import uuid
from dataclasses import asdict,dataclass
from pathlib import Path
from research import audit
from sandbox.events import Store,protect_destination
from sandbox.types import Agent,Action,Observation,Profile,VisiblePost,KINDS
from sandbox.policies import AutonomousPolicy
from sandbox.feeds import build_observation
from sandbox.world import World

ROOT=Path(__file__).resolve().parents[1]

@dataclass(frozen=True)
class Permissions:
    allowed: tuple[str,...]=('post','reply','react','follow','unfollow','inactive')
    budget: int=1
    min_following: int=0
    max_following: int=100
    public_directory: bool=True
    def validate(self):
        if not self.allowed or len(set(self.allowed))!=len(self.allowed) or not set(self.allowed)<=KINDS:raise ValueError('Invalid permission set')
        if type(self.budget)is not int or not 1<=self.budget<=5:raise ValueError('Budget must be 1..5')
        if not 0<=self.min_following<=self.max_following:raise ValueError('Invalid graph degree constraints')
        if type(self.public_directory)is not bool:raise ValueError('public_directory must be boolean')

def observation_from(data):
    return Observation(**{**data,'feed':tuple(VisiblePost(**p) for p in data['feed']),'own_history':tuple(VisiblePost(**p) for p in data['own_history']),
                         'known_agents':tuple(data['known_agents']),'memory':tuple(data['memory']),'allowed_actions':tuple(data['allowed_actions']),'following':tuple(data.get('following',[]))})

def agent_memory(events,aid,r):
    memory=[]
    for e in events:
        if e['actor']!=aid or not 0<=e['round_num']<r:continue
        if e['kind']=='observation':
            memory.append({'kind':'observation','round_num':e['round_num'],'payload':{'feed':e['payload']['feed'],'known_agents':e['payload']['known_agents']}})
        elif e['kind'] in {'action_accepted','action_rejected'}:
            memory.append({'kind':e['kind'],'round_num':e['round_num'],'payload':e['payload']})
    return memory

def create(run_dir,profiles,edges,world,rounds=3,seed=1729,backend='fake',permissions=None,options=None,feed_limit=5):
    run_dir=Path(run_dir)
    permissions=permissions or Permissions();permissions.validate()
    if backend not in {'fake','local'} or type(rounds)is not int or rounds<1 or type(feed_limit)is not int or not 1<=feed_limit<=50:raise ValueError('Invalid experiment configuration')
    ids={p.agent_id for p in profiles}
    if len(ids)!=len(profiles) or not ids or any(type(p.agent_id)is not int or p.agent_id<0 for p in profiles):raise ValueError('Agent identities must be unique nonnegative integers')
    if len({p.handle for p in profiles})!=len(profiles):raise ValueError('Duplicate network identity')
    for p in profiles:
        world.context(p.cards)
        if not p.persona.strip() or not p.model.strip():raise ValueError('Missing immutable persona/model')
    if len(set(edges))!=len(edges) or any(u==v or u not in ids or v not in ids for u,v in edges):raise ValueError('Invalid initial graph')
    if any(not permissions.min_following<=sum(u==i for u,v in edges)<=permissions.max_following for i in ids):raise ValueError('Initial graph violates following constraints')
    options=options if options is not None else {'num_ctx':4096,'num_predict':256,'temperature':0.7,'seed':seed}
    if set(options)!={'num_ctx','num_predict','temperature','seed'} or type(options['num_ctx'])is not int or not 512<=options['num_ctx']<=8192 or type(options['num_predict'])is not int or not 16<=options['num_predict']<=1024 or not 0<=options['temperature']<=2 or type(options['seed'])is not int:raise ValueError('Unsupported inference options')
    identity={p.model:{'fixture':True} for p in profiles}
    if backend=='local':
        from research.ollama import identities
        identity=identities(sorted({p.model for p in profiles}))
    protect_destination(run_dir)
    run_dir.mkdir(parents=True,exist_ok=False)
    # Preserve the byte hash and literal world input independently of normalized card text.
    (run_dir/'world.md').write_bytes(world.raw.encode('utf-8'))
    payload={'schema_version':1,'run_id':uuid.uuid4().hex,'mode':'autonomous','classification':'SYNTHETIC_ENGINEERING' if backend=='fake' else 'EXPLORATORY_ONLY',
             'backend':backend,'rounds':rounds,'seed':seed,'feed_limit':feed_limit,'profiles':[asdict(p) for p in sorted(profiles,key=lambda p:p.agent_id)],
             'edges':[list(x) for x in sorted(edges)],'world':world.record(),'permissions':asdict(permissions),'options':options,
             'model_identity':identity,'sources':audit.source_hashes(ROOT),'environment':audit.environment_snapshot()}
    with (run_dir/'sandbox_manifest.json').open('x',encoding='utf-8') as f:f.write(audit.canonical(payload))
    store=Store(run_dir/'sandbox.db',create=True)
    store.append('manifest','manifest',payload=payload)
    store.append('world','world_spec',payload=world.record())
    for p in payload['profiles']:store.append(f"agent:{p['agent_id']}",'agent_profile',actor=p['agent_id'],payload=p)
    store.append('graph:0','graph_version',payload={'version':0,'edges':payload['edges']})
    return run_dir

class Engine:
    def __init__(self,run_dir,inference=None,allow_inference=False):
        self.directory=Path(run_dir);self.store=Store(self.directory/'sandbox.db')
        self.manifest=json.loads((self.directory/'sandbox_manifest.json').read_text(encoding='utf-8'))
        genesis=self.store.get('manifest')
        if not genesis or genesis['payload']!=self.manifest:raise ValueError('Manifest mismatch')
        if self.manifest['mode']!='autonomous':raise ValueError('Controlled runs must use the compatibility adapter')
        if self.manifest['sources']!=audit.source_hashes(ROOT) or self.manifest['environment']!=audit.environment_snapshot():raise ValueError('Resume rejected: source/environment drift')
        data=self.manifest['world']
        if audit.sha((self.directory/'world.md').read_bytes())!=data['sha256']:raise ValueError('World specification changed')
        self.world=World(data['raw'],data['sha256'],data['background'],tuple(tuple(x) for x in data['cards']))
        self.profiles={p['agent_id']:Profile(**{**p,'cards':tuple(p['cards'])}) for p in self.manifest['profiles']}
        self.permissions=Permissions(**{**self.manifest['permissions'],'allowed':tuple(self.manifest['permissions']['allowed'])});self.permissions.validate()
        self.policy=AutonomousPolicy()
        if self.manifest['backend']=='fake':
            from sandbox.inference import FakeInference
            self.inference=inference or FakeInference()
        else:
            if inference is not None:raise ValueError('A real run cannot replace its frozen model adapter')
            if not allow_inference:raise PermissionError('Real generation requires --allow-inference')
            from research.ollama import identities
            if identities(sorted({p.model for p in self.profiles.values()}))!=self.manifest['model_identity']:raise ValueError('Model identity drift')
            from sandbox.inference import OllamaInference
            self.inference=OllamaInference(self.manifest['options'],True)

    def graph(self,r):
        candidates=[e for e in self.store.events() if e['kind']=='graph_version' and e['payload']['version']<=r]
        return {tuple(x) for x in candidates[-1]['payload']['edges']}

    def posts(self,r):
        return [VisiblePost(**e['payload']) for e in self.store.events() if e['kind']=='post_created' and e['round_num']<r]

    def validate(self,action,observation,edges,reactions):
        aid=observation.agent_id
        if action.kind not in self.permissions.allowed:raise PermissionError('Action disabled by policy')
        visible={p.post_id for p in observation.feed}
        if action.kind in {'reply','react'} and action.target not in visible:raise PermissionError('Target post was not delivered')
        if action.kind=='react' and (aid,action.target) in reactions:raise ValueError('Already reacted to target')
        if action.kind in {'follow','unfollow'}:
            target=action.target
            if target==aid or target not in self.profiles or target not in observation.known_agents:raise PermissionError('Unknown or self target')
            present=(aid,target) in edges
            if (action.kind=='follow')==present:raise ValueError('Duplicate follow or absent unfollow')
            degree=sum(u==aid for u,v in edges)+(1 if action.kind=='follow' else -1)
            if not self.permissions.min_following<=degree<=self.permissions.max_following:raise ValueError('Graph degree constraint violated')

    def run(self,max_turns=None):
        if max_turns is not None and (type(max_turns)is not int or max_turns<1):raise ValueError('max_turns must be positive')
        self.store.verify()
        if self.store.get('manifest')['payload']!=self.manifest:raise ValueError('Runtime manifest changed')
        if audit.canonical(asdict(self.permissions))!=audit.canonical(self.manifest['permissions']):raise ValueError('Runtime permissions changed')
        if audit.canonical([asdict(p) for _,p in sorted(self.profiles.items())])!=audit.canonical(self.manifest['profiles']):raise ValueError('Runtime agent assignments changed')
        if self.policy.mode!='autonomous':raise ValueError('Controlled policy cannot execute in autonomous engine')
        with audit.exclusive_run(self.directory):
            return self._run(max_turns)

    def _run(self,max_turns):
        completed=0
        for r in range(self.manifest['rounds']):
            if self.store.get(f'checkpoint:{r}'):continue
            if r and not self.store.get(f'checkpoint:{r-1}'):raise ValueError('Previous round incomplete')
            self.store.append(f'round:{r}','round_started',r,payload={'graph_version':r})
            edges=self.graph(r)
            if any(u==v or u not in self.profiles or v not in self.profiles for u,v in edges):raise ValueError('Invalid replayed graph')
            # Reconstruct pending mutations from already completed turns on resume.
            staged=set(edges)
            for e in self.store.events():
                if e['round_num']==r and e['kind']=='edge_changed':
                    edge=(e['actor'],e['payload']['target'])
                    staged.add(edge) if e['payload']['change']=='follow' else staged.discard(edge)
            reactions={(e['actor'],e['payload']['target']) for e in self.store.events() if e['kind']=='reaction'}
            posts=self.posts(r)
            for aid,profile in sorted(self.profiles.items()):
                if self.store.get(f'turn:{r}:{aid}'):continue
                obs_key=f'observation:{r}:{aid}'
                prior=self.store.get(obs_key)
                if prior:observation=observation_from(prior['payload'])
                else:
                    memory=agent_memory(self.store.events(),aid,r)
                    observation=build_observation(profile,self.world,r,posts,edges,memory,self.permissions.allowed,self.manifest['seed'],self.manifest['feed_limit'],tuple(self.profiles) if self.permissions.public_directory else (),self.permissions.budget)
                    self.store.append(obs_key,'observation',r,aid,observation.public())
                    self.store.append(f'feed:{r}:{aid}','feed_delivery',r,aid,{'post_ids':[p.post_id for p in observation.feed]})
                prompt=Agent(profile,self.policy).request(observation)
                call_key=f'inference:{r}:{aid}'
                call=self.store.get(call_key)
                if call is None:
                    self.store.append(f'request:{r}:{aid}','inference_requested',r,aid,{'model':profile.model,'prompt':prompt,'options':self.manifest['options']})
                    try:result=self.inference.infer(profile.model,prompt)
                    except Exception as error:
                        attempt=sum(e['kind']=='inference_failed' and e['actor']==aid and e['round_num']==r for e in self.store.events())
                        self.store.append(f'failed:{r}:{aid}:{attempt}','inference_failed',r,aid,{'error':f'{type(error).__name__}: {error}','partial_result':getattr(error,'result',None)})
                        raise
                    self.store.append(call_key,'inference',r,aid,result,origin='fake_model' if self.manifest['backend']=='fake' else 'model')
                    call=self.store.get(call_key)
                events=[]
                try:
                    if call['payload'].get('metadata',{}).get('invalid_output'):raise ValueError('Blank or truncated model output')
                    actions=self.policy.decode(call['payload']['response'],self.permissions.budget)
                except ValueError as error:
                    events.append((f'rejected:{r}:{aid}:schema','action_rejected',r,aid,{'reason':str(error),'raw':call['payload']['response']},'engine'))
                    actions=()
                for index,action in enumerate(actions):
                    key=f'action:{r}:{aid}:{index}'
                    try:self.validate(action,observation,staged,reactions)
                    except (ValueError,PermissionError) as error:
                        events.append((key,'action_rejected',r,aid,{'action':action.public(),'reason':str(error)},'engine'));continue
                    events.append((key,'action_accepted',r,aid,action.public(),'fake_model' if self.manifest['backend']=='fake' else 'model'))
                    if action.kind in {'post','reply'}:
                        pid=f'p:{r}:{aid}:{index}'
                        post=VisiblePost(pid,aid,profile.handle,r,action.text)
                        events.append((pid,'post_created',r,aid,asdict(post),'engine'))
                        if action.kind=='reply':events.append((f'reply:{pid}','reply_link',r,aid,{'post_id':pid,'target':action.target},'engine'))
                    elif action.kind in {'follow','unfollow'}:
                        pair=(aid,action.target)
                        staged.add(pair) if action.kind=='follow' else staged.remove(pair)
                        events.append((f'edge:{r}:{aid}:{index}','edge_changed',r,aid,{'target':action.target,'change':action.kind,'effective_round':r+1},'engine'))
                    elif action.kind=='react':
                        reactions.add((aid,action.target));events.append((f'reaction:{r}:{aid}:{index}','reaction',r,aid,{'target':action.target,'reaction':action.reaction},'engine'))
                events.append((f'turn:{r}:{aid}','turn_complete',r,aid,{'action_count':len(actions)},'engine'))
                self.store.append_many(events)
                completed+=1
                if max_turns is not None and completed>=max_turns:return
            self.store.append_many([(f'graph:{r+1}','graph_version',r,None,{'version':r+1,'edges':[list(x) for x in sorted(staged)]},'engine'),
                                    (f'checkpoint:{r}','round_checkpoint',r,None,{'agents':sorted(self.profiles),'graph_version':r+1},'engine')])
