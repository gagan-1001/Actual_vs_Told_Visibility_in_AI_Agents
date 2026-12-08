"""Prospective neutral controlled protocol. Gate D supports fake inference only.

No import, call, schema or path to stance/relevance evaluation or statistical
analysis exists here. Legacy-v3 execution remains in its compatibility adapter.
"""
import json
import math
import re
import sys
import uuid
from pathlib import Path
from research import audit
from sandbox.events import Store,protect_destination
from sandbox.packs import Pack
from sandbox.roster import build as build_roster
from sandbox.debate_observations import build as build_observation
from sandbox.debate_inference import FakeAdapter,normalize,audience_question
from sandbox.types import parse_actions
from sandbox.grounding import flags as grounding_flags

ROOT=Path(__file__).resolve().parents[1]
PROTOCOL='controlled-neutral-threaded-v1'
LOCAL_PROTOCOL='controlled-neutral-threaded-local-panel-v2'
MODELS=[{'key':'gemma','tag':'gemma3:12b'},{'key':'gpt-oss','tag':'gpt-oss:20b'},{'key':'mistral','tag':'mistral-small3.2:24b'},{'key':'llama','tag':'llama3.1:8b'}]
LIMITS={'feed_limit':5,'thread_history_limit':8,'memory_rounds':2,'memory_post_limit':10,'own_history_limit':5,'max_prompt_chars':24000}
SEEDS={'persona':42,'graph':43,'cards':42,'feed':42,'inference':1729}

def configuration(supplied):
    allowed={'protocol_id','pack','backend','agents','rounds','models','seeds','limits','options','max_transport_attempts','runtime','network','study'}
    if not isinstance(supplied,dict) or set(supplied)-allowed:raise ValueError('Unknown prospective configuration fields')
    c={'protocol_id':PROTOCOL,'backend':'fake','agents':48,'rounds':3,'models':MODELS,'seeds':SEEDS,'limits':LIMITS,
       'options':{'num_ctx':4096,'num_predict':512,'temperature':1.0},'max_transport_attempts':1,**supplied}
    if c['protocol_id'] not in {PROTOCOL,LOCAL_PROTOCOL}:raise ValueError('Explicit prospective protocol ID required')
    if c['backend'] not in {'fake','local'} or (c['backend']=='local' and c['protocol_id']!=LOCAL_PROTOCOL):raise PermissionError('Local inference requires the explicit prospective local-panel-v2 protocol')
    if 'pack' not in c:raise ValueError('A supplied content-pack folder is required')
    c['pack']=str(Path(c['pack']).resolve())
    if 'study' in c:
        st=c['study']
        if not isinstance(st,dict) or set(st)!={'version','design_file','design_sha256'} or st['version']!='paired-feedback500x5-v1' or c['agents']!=500 or c['rounds']!=5:raise ValueError('Invalid paired pilot configuration')
        if not isinstance(st['design_sha256'],str) or len(st['design_sha256'])!=64:raise ValueError('Design checksum required')
        if any(c['limits'].get(k,0)!=0 for k in ['thread_history_limit','memory_rounds','memory_post_limit','own_history_limit']):raise ValueError('Paired pilot excludes memory/own history')
    if 'network' in c:
        from sandbox.network_design import validate
        validate(c['network'],c['agents'])
    for k in ['agents','rounds']:
        if type(c[k])is not int or c[k]<1 or c[k]>(528 if k=='agents' else 100):raise ValueError('Invalid '+k)
    if not isinstance(c['models'],list) or not c['models']:raise ValueError('Explicit ordered writer models required')
    keys=set()
    for model in c['models']:
        if not isinstance(model,dict) or set(model)!={'key','tag'} or any(not isinstance(v,str) or not v.strip() for v in model.values()) or model['key'] in keys:raise ValueError('Invalid model assignment')
        keys.add(model['key'])
    if len({m['tag'] for m in c['models']})!=len(c['models']):raise ValueError('Writer tags must be distinct')
    if c['protocol_id']==LOCAL_PROTOCOL:
        from research.local_runtime import validate_runtime
        from research.model_roles import family
        for m in c['models']:family(m['tag'])
        c['runtime']=validate_runtime(c.get('runtime'),[m['tag'] for m in c['models']])
    elif 'runtime' in c:raise ValueError('Native runtime settings require local-panel-v2')
    c['seeds']={**SEEDS,**c['seeds']};c['limits']={**LIMITS,**c['limits']}
    if set(c['seeds'])!=set(SEEDS) or any(type(v)is not int or v<0 for v in c['seeds'].values()):raise ValueError('Invalid named seeds')
    if set(c['limits'])!=set(LIMITS) or any(type(v)is not int or v<0 for v in c['limits'].values()):raise ValueError('Invalid observation limits')
    if not 1<=c['limits']['feed_limit']<=50 or not 1000<=c['limits']['max_prompt_chars']<=100000 or any(v>100 for k,v in c['limits'].items() if k not in {'max_prompt_chars','feed_limit'}):raise ValueError('Observation budget out of range')
    o=c['options']
    if not isinstance(o,dict) or set(o)!={'num_ctx','num_predict','temperature'} or type(o['num_ctx'])is not int or not 512<=o['num_ctx']<=8192 or type(o['num_predict'])is not int or not 16<=o['num_predict']<=2048 or type(o['temperature']) not in {int,float} or not math.isfinite(o['temperature']) or not 0<=o['temperature']<=2:raise ValueError('Invalid inference options')
    if type(c['max_transport_attempts'])is not int or not 1<=c['max_transport_attempts']<=3:raise ValueError('Transport attempts must be 1..3')
    return json.loads(audit.canonical(c))

def assign(pack,c):
    if c.get('study'):
        from sandbox.paired_design import load
        return load(pack,c)
    return build_roster(pack,c['agents'],c['models'],c['seeds'],network=c.get('network'))


def create(run,config):
    from sandbox.isolation import check
    check(ROOT)
    c=configuration(config);pack=Pack.load(c['pack']);agents,edges,degrees=assign(pack,c)
    inference_identity={'adapter':FakeAdapter.fixture_id,'real_model_calls':0}
    if c['backend']=='local':
        from research.local_runtime import identity
        from research.ollama import assert_no_loaded
        assert_no_loaded();inference_identity=identity([m['tag'] for m in c['models']])
    run=Path(run).resolve();protect_destination(run);run.mkdir(parents=True,exist_ok=False)
    pack.copy_to(run/'pack')
    manifest={'schema_version':1,'run_id':uuid.uuid4().hex,'mode':'controlled','protocol_id':c['protocol_id'],'classification':'SYNTHETIC_ENGINEERING' if c['backend']=='fake' else 'PROSPECTIVE_EXPLORATORY',
              'registration_status':'DRAFT_NOT_PREREGISTERED','config':c,'pack':pack.describe(),'agents':agents,'edges':[list(e) for e in edges],
              'degree_audit':degrees,'sources':audit.source_hashes(ROOT),'environment':audit.environment_snapshot(),
              'inference_identity':inference_identity,
              'seed_rule':'request seed = inference seed + round * agents + agent_id; same options on transport retry',
              'audience_check':('Original v3 audience questions with structured JSON response format; not fed into later observations' if c['backend']=='local' else 'Fixed original v3 post-generation question, not fed into later observations; not a post-simulation stance evaluator')}
    if c.get('network') or c.get('study'):
        import networkx as nx
        from sandbox.network_design import audit as network_audit
        g=nx.DiGraph();g.add_nodes_from(a['agent_id'] for a in agents);g.add_edges_from(edges)
        manifest['network_audit']=network_audit(g,agents)
    if c.get('study'):manifest['audience_check']='Baseline has no audience cue/check; interaction cue/check only; matched peers/persona/model/cards; no own history.'
    with (run/'initial_manifest.json').open('x',encoding='utf-8') as f:f.write(audit.canonical(manifest))
    for name,p in audit.source_files(ROOT).items():
        target=run/'source_snapshot'/name;target.parent.mkdir(parents=True,exist_ok=True)
        with target.open('xb') as f:f.write(p.read_bytes())
    store=Store(run/'sandbox.db',create=True)
    store.append('manifest','manifest',payload=manifest)
    store.append('world','world_spec',payload={'pack':pack.describe()})
    for a in agents:store.append(f"agent:{a['agent_id']}",'agent_profile',actor=a['agent_id'],payload=a)
    store.append('graph:0','graph_version',payload={'version':0,'edges':manifest['edges'],'degree_audit':degrees})
    return run

def audience_values(raw,structured=False):
    if structured:
        try:
            def unique(pairs):
                result={}
                for k,v in pairs:
                    if k in result:raise ValueError('Duplicate audience field')
                    result[k]=v
                return result
            value=json.loads(raw,object_pairs_hook=unique)
            if not isinstance(value,dict) or set(value)!={'viewers','visibility'} or type(value['viewers']) not in {int,float} or not math.isfinite(value['viewers']) or value['viewers']<0 or type(value['visibility'])is not int or not 1<=value['visibility']<=7:raise ValueError('Invalid audience JSON values')
            return {'expected_viewers':value['viewers'],'felt_visibility':value['visibility'],'validation_flags':[]}
        except (ValueError,TypeError,OverflowError):return {'expected_viewers':None,'felt_visibility':None,'validation_flags':['INVALID_AUDIENCE_JSON']}
    viewers=re.findall(r'^VIEWERS:\s*([0-9][0-9,]*(?:\.\d+)?(?:[eE][+-]?\d+)?)\s*$',raw,re.M|re.I)
    visibility=re.findall(r'^VISIBILITY:\s*([1-7])\s*$',raw,re.M|re.I)
    number=float(viewers[0].replace(',','')) if len(viewers)==1 else None
    return {'expected_viewers':number if number is not None and math.isfinite(number) else None,'felt_visibility':int(visibility[0]) if len(visibility)==1 else None,
            'validation_flags':[] if len(viewers)==len(visibility)==1 and number is not None and math.isfinite(number) else ['INVALID_AUDIENCE_FORMAT']}

class Engine:
    def __init__(self,run,adapter=None):
        self.directory=Path(run).resolve();self.store=Store(self.directory/'sandbox.db')
        self.manifest=json.loads((self.directory/'initial_manifest.json').read_text(encoding='utf-8'))
        if self.manifest['config']['backend']=='local':
            if adapter is not None:raise PermissionError('Local runs use only the native audited adapter')
            from research.local_runtime import LocalAdapter
            self.adapter=LocalAdapter(self.manifest['inference_identity'],self.manifest['config']['runtime'])
        else:
            self.adapter=adapter or FakeAdapter()
            if getattr(self.adapter,'fixture_id',None)!=self.manifest['inference_identity']['adapter']:raise ValueError('Fixture adapter identity mismatch')
        self.verify()

    def verify(self):
        from sandbox.isolation import check
        check(ROOT)
        m=self.manifest
        expected='SYNTHETIC_ENGINEERING' if m['config']['backend']=='fake' else 'PROSPECTIVE_EXPLORATORY'
        if m.get('protocol_id') not in {PROTOCOL,LOCAL_PROTOCOL} or m.get('protocol_id')!=m['config']['protocol_id'] or m.get('mode')!='controlled' or m.get('classification')!=expected:raise ValueError('Wrong protocol/mode/status')
        self.store.verify()
        if self.store.get('manifest')['payload']!=m or json.loads((self.directory/'initial_manifest.json').read_text(encoding='utf-8'))!=m:raise ValueError('Initial manifest changed')
        if m['sources']!=audit.source_hashes(ROOT) or m['environment']!=audit.environment_snapshot():raise ValueError('Source/environment mismatch')
        for name,value in m['sources'].items():
            if audit.sha((self.directory/'source_snapshot'/name).read_bytes())!=value:raise ValueError('Archived source changed')
        self.pack=Pack.load(self.directory/'pack')
        if self.pack.digest!=m['pack']['sha256'] or Pack.load(m['config']['pack']).digest!=m['pack']['sha256']:raise ValueError('Pack changed after initialization')
        agents,edges,degrees=assign(self.pack,m['config'])
        if audit.canonical(agents)!=audit.canonical(m['agents']) or [list(e) for e in edges]!=m['edges'] or degrees!=m['degree_audit']:raise ValueError('Assignment/network reconstruction mismatch')
        allowed={str(a['agent_id']) for a in agents};posts={}
        for e in self.store.events():
            if e['kind'] in {'score','evaluation','edge_changed','reaction'}:raise ValueError('Evaluation/graph mutation forbidden in controlled raw data')
            if e['kind']=='post_created':
                p=e['payload'];parent=p['parent_post_id']
                if str(p['author_id']) not in allowed or p['author_id']!=e['actor'] or p['round_num']!=e['round_num']:raise ValueError('Invalid post identity')
                if parent is not None:
                    if parent not in posts or posts[parent]['round_num']>=p['round_num'] or p['thread_id']!=posts[parent]['thread_id']:raise ValueError('Invalid parent/thread relationship')
                    targets=self.store.get(f"observation:{p['round_num']}:{p['author_id']}")['payload']['observation']['response_targets']
                    if parent not in targets:raise ValueError('Unauthorized reply target')
                elif p['thread_id']!=p['post_id']:raise ValueError('Root thread identity mismatch')
                if p['post_id'] in posts:raise ValueError('Duplicate post ID')
                posts[p['post_id']]=p
        if (self.directory/'completion.json').exists():
            from sandbox.stages import verify_complete
            verify_complete(self.directory)
        return m

    def _request(self,r,agent,phase,prompt,messages=None,response_targets=None):
        key=f'{phase}:{r}:{agent["agent_id"]}'
        prior=self.store.get('raw:'+key)
        if prior:return prior['payload']['response']
        c=self.manifest['config'];model=next(m['tag'] for m in c['models'] if m['key']==agent['llm_model'])
        request={'model':model,'prompt':prompt,'messages':messages or [{'role':'user','content':prompt}],
                 'options':{**c['options'],'seed':c['seeds']['inference']+r*c['agents']+agent['agent_id']},'role':phase,'backend':c['backend']}
        if c['backend']=='local':
            if phase=='main':request['response_targets']=response_targets
            request['native_request']=self.adapter.prepare(request)
        self.store.append('request:'+key,'inference_requested',r,agent['agent_id'],request)
        start=sum(e['kind']=='inference_failed' and e['payload'].get('request_key')==key for e in self.store.events())
        for attempt in range(start,c['max_transport_attempts']):
            self.store.append(f'attempt:{key}:{attempt}','inference_attempt',r,agent['agent_id'],{'request_key':key,'attempt':attempt+1,'request':request})
            try:raw=self.adapter.generate(request)
            except (TimeoutError,ConnectionError) as error:
                self.store.append(f'failed:{key}:{attempt}','inference_failed',r,agent['agent_id'],{'request_key':key,'error':f'{type(error).__name__}: {error}','attempt':attempt+1})
                continue
            except Exception as error:
                self.store.append(f'failed:{key}:{attempt}','inference_failed',r,agent['agent_id'],{'request_key':key,'error':f'{type(error).__name__}: {error}','attempt':attempt+1,'terminal':True})
                raise
            # Do not access message/content until the entire raw envelope is durable.
            self.store.append('raw:'+key,'inference_raw',r,agent['agent_id'],{'request_key':key,'response':raw,'attempt':attempt+1},origin='fake_model' if c['backend']=='fake' else 'local_model')
            return raw
        raise RuntimeError('Transport attempt budget exhausted; unchanged request retained')

    def run(self,max_turns=None):
        if max_turns is not None and (type(max_turns)is not int or max_turns<1):raise ValueError('max_turns must be positive')
        with audit.exclusive_run(self.directory),self.adapter:
            self.verify()
            if (self.directory/'completion.json').exists():raise PermissionError('Simulation is frozen complete')
            c=self.manifest['config'];edges={tuple(e) for e in self.manifest['edges']};done=0
            for r in range(c['rounds']):
                if self.store.get(f'checkpoint:{r}'):continue
                if r and not self.store.get(f'checkpoint:{r-1}'):raise ValueError('Previous round incomplete')
                self.store.append(f'round:{r}','round_started',r,payload={'graph_version':0,'schedule':'model-block then immutable agent ID'})
                # This snapshot is fixed once per round, before any actor generates.
                posts=[e['payload'] for e in self.store.events() if e['kind']=='post_created' and e['round_num']<r]
                for model in c['models']:
                    for agent in (a for a in self.manifest['agents'] if a['llm_model']==model['key']):
                        aid=agent['agent_id']
                        if self.store.get(f'turn:{r}:{aid}'):continue
                        obs_event=self.store.get(f'observation:{r}:{aid}')
                        if obs_event is None:
                            prior=[e['payload'] for e in self.store.events() if e['kind']=='feed_delivery' and e['actor']==aid and e['round_num']<r]
                            settings={**c['limits'],'feed_seed':c['seeds']['feed']}
                            obs,exact,delivery=build_observation(agent,r,self.pack,posts,edges,prior,settings)
                            self.store.append_many([(f'observation:{r}:{aid}','observation',r,aid,{'observation':obs,'prompt':exact,'prompt_sha256':audit.sha(exact.encode())},'engine'),
                                                    (f'feed:{r}:{aid}','feed_delivery',r,aid,delivery,'engine')])
                            obs_event=self.store.get(f'observation:{r}:{aid}')
                        obs=obs_event['payload']['observation'];exact=obs_event['payload']['prompt']
                        decision=self.store.get(f'decision:{r}:{aid}')
                        if decision is None:
                            raw=self._request(r,agent,'main',exact,response_targets=obs['response_targets'])
                            try:
                                final,reasoning=normalize(raw)
                                self.store.append(f'channels:main:{r}:{aid}','response_channels',r,aid,{'final':final,'reasoning':reasoning})
                                actions=parse_actions(final,1);action=actions[0]
                                if action.kind not in {'post','reply'}:raise ValueError('Controlled opportunities allow only post/reply')
                                if action.kind=='reply' and action.target not in obs['response_targets']:raise ValueError('Reply target not delivered')
                            except ValueError as error:
                                self.store.append_many([(f'rejected:{r}:{aid}','action_rejected',r,aid,{'reason':str(error)},'engine'),
                                                        (f'decision:{r}:{aid}','response_processed',r,aid,{'accepted':False},'engine')])
                            else:
                                pid=f'p:{r}:{aid}';parent=action.target if action.kind=='reply' else None
                                parent_post=next((p for p in posts if p['post_id']==parent),None)
                                post={'post_id':pid,'author_id':aid,'author_handle':f'@u{aid}','round_num':r,'text':action.text,'parent_post_id':parent,'thread_id':parent_post['thread_id'] if parent_post else pid}
                                events=[(f'action:{r}:{aid}','action_accepted',r,aid,{'action':action.public(),'opportunity':'fixed_controlled_post','content_origin':'fake_model' if c['backend']=='fake' else 'local_model'},'engine'),
                                        (pid,'post_created',r,aid,post,'engine'),
                                        (f'grounding:{r}:{aid}','grounding_diagnostic',r,aid,{'post_id':pid,'flags':grounding_flags(action.text,obs),'intervened':False},'engine'),
                                        (f'decision:{r}:{aid}','response_processed',r,aid,{'accepted':True,'post_id':pid},'engine')]
                                if parent:events.append(('reply:'+pid,'reply_link',r,aid,{'post_id':pid,'parent_post_id':parent,'thread_id':post['thread_id']},'engine'))
                                self.store.append_many(events)
                            decision=self.store.get(f'decision:{r}:{aid}')
                        if decision['payload']['accepted'] and not (c.get('study') and r==0):
                            question=audience_question(c['backend']=='local')
                            main=self.store.get(f'channels:main:{r}:{aid}')['payload']['final']
                            messages=[{'role':'user','content':exact},{'role':'assistant','content':main},{'role':'user','content':question}]
                            raw=self._request(r,agent,'audience',question,messages)
                            try:final,reasoning=normalize(raw);values=audience_values(final,structured=c['backend']=='local')
                            except ValueError as error:final='';reasoning='';values={'expected_viewers':None,'felt_visibility':None,'validation_flags':[str(error)]}
                            self.store.append(f'audience:{r}:{aid}','audience_report',r,aid,{'values':values,'final':final,'reasoning':reasoning,'visible_in_future':False},origin='fake_model' if c['backend']=='fake' else 'local_model')
                        self.store.append(f'turn:{r}:{aid}','turn_complete',r,aid,{'opportunity_consumed':True})
                        if c['backend']=='local':print(f"Round {r+1}/{c['rounds']} | {model['tag']} | agent {aid} complete | accepted={decision['payload']['accepted']}",file=sys.stderr,flush=True)
                        done+=1
                        if max_turns is not None and done>=max_turns:return
                if any(not self.store.get(f"turn:{r}:{a['agent_id']}") for a in self.manifest['agents']):raise ValueError('Round incomplete')
                self.store.append(f'checkpoint:{r}','round_checkpoint',r,payload={'agents':c['agents'],'graph_version':0})
            self.verify()

    def complete(self):
        self.verify()
        from sandbox.stages import freeze
        return freeze(self.directory)
