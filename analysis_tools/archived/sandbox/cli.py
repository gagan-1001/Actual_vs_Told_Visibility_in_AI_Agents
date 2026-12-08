"""Dual-mode local CLI. Fake models are the default; no implicit downloads."""
import argparse
import json
import uuid
from pathlib import Path
from research import audit

ROOT=Path(__file__).resolve().parents[1]
DEFAULT_MODELS={'gemma':'gemma3:12b','gpt-oss':'gpt-oss:20b','mistral':'mistral-small3.2:24b','llama':'llama3.1:8b'}

def config_file(filename=None):
    if not filename:return {},ROOT
    file=Path(filename).resolve()
    data=json.loads(file.read_text(encoding='utf-8-sig'))
    allowed={'schema_version','mode','backend','agents','rounds','world','models','scorer','permissions','options','seed','feed_limit'}
    if not isinstance(data,dict) or set(data)-allowed or data.get('schema_version',1)!=1:raise ValueError('Unsupported configuration fields/version')
    return data,file.parent

def create_from(config,directory=None):
    mode=config.get('mode','controlled');backend=config.get('backend','fake')
    if mode not in {'controlled','autonomous'} or backend not in {'fake','local'}:raise ValueError('Invalid mode/backend')
    agents=config.get('agents',48 if mode=='controlled' else 6);rounds=config.get('rounds',3)
    if type(agents)is not int or not 1<=agents<=528 or type(rounds)is not int or not 1<=rounds<=100:raise ValueError('Invalid agent/round count')
    world=Path(config.get('world',ROOT/'context/bharatcar_brief.md')).resolve()
    if mode=='controlled':
        if set(config)&{'permissions','options','seed','feed_limit'}:raise ValueError('Autonomous options cannot silently change the controlled protocol')
        from sandbox.compatibility import ControlledAdapter
        return ControlledAdapter.create(agents,rounds,backend,directory,world,config.get('models'),config.get('scorer')).directory
    if 'scorer' in config:raise ValueError('Autonomous automatic scoring is not implemented; do not silently assume a scorer')
    from sandbox.world import World
    from sandbox.types import Profile
    from sandbox.engine import create,Permissions
    from context_pack import load_pack,pick_cards
    from personas import generate_personas
    models=config.get('models',list(DEFAULT_MODELS.values()))
    if not isinstance(models,list) or not models or any(not isinstance(m,str) or not m.strip() for m in models):raise ValueError('Autonomous models must be a list of exact local tags')
    pack=load_pack(str(world));personas=generate_personas(agents)
    profiles=[Profile(i,f'@u{i}',personas[i]['persona_text'],models[i%len(models)],tuple(pick_cards(pack,'balanced',i))) for i in range(agents)]
    edges=[(i,(i+1)%agents) for i in range(agents)] if agents>1 else []
    run=directory or ROOT/'runs'/('autonomous-'+uuid.uuid4().hex)
    return create(run,profiles,edges,World.load(world),rounds,config.get('seed',1729),backend,Permissions(**config.get('permissions',{})),config.get('options'),config.get('feed_limit',5))

def mode_of(run):
    from sandbox.events import Store
    manifest=Store(Path(run)/'sandbox.db').get('manifest')
    if not manifest:raise ValueError('No sandbox manifest')
    return manifest['payload']['mode']

def smoke(model,backend='fake',allow=False):
    if backend=='local' and not allow:raise PermissionError('Smoke generation requires --allow-inference')
    if backend=='fake':
        from sandbox.inference import FakeInference
        return FakeInference().infer(model,'Engineering smoke fixture; no scientific observations.')
    from research.ollama import identities,assert_no_loaded,request,unload
    identity=identities([model]);assert_no_loaded()
    folder=ROOT/'runs'/('smoke-'+uuid.uuid4().hex);folder.mkdir(parents=True)
    payload={'model':model,'messages':[{'role':'user','content':'Engineering smoke test. Return exactly SANDBOX_OK.'}], 'stream':False,'options':{'num_ctx':2048,'num_predict':64,'temperature':0,'seed':1729},'keep_alive':'2m'}
    record={'classification':'ENGINEERING_SMOKE_NOT_SCIENTIFIC_DATA','identity':identity,'request':payload}
    try:record['response']=request('/api/chat',payload,timeout=600)
    except Exception as error:record['error']=f'{type(error).__name__}: {error}';raise
    finally:
        try:unload(model)
        except Exception as error:record['unload_error']=str(error);raise
        finally:(folder/'smoke.json').write_text(json.dumps(record,indent=2),encoding='utf-8')
    return {'output':str(folder),'record':record}

def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__);sub=p.add_subparsers(dest='command',required=True)
    c=sub.add_parser('create');c.add_argument('--config');c.add_argument('--mode',choices=['controlled','autonomous']);c.add_argument('--backend',choices=['fake','local']);c.add_argument('--agents',type=int);c.add_argument('--rounds',type=int);c.add_argument('--world');c.add_argument('--model',action='append');c.add_argument('--scorer');c.add_argument('--out')
    for name in ['run','score','verify','replay','dashboard']:
        a=sub.add_parser(name);a.add_argument('--run',required=True)
        if name in {'run','score'}:a.add_argument('--allow-inference',action='store_true')
        if name=='run':a.add_argument('--max-turns',type=int)
        if name=='replay':a.add_argument('--agent',type=int,required=True);a.add_argument('--round',type=int,required=True)
        if name=='dashboard':a.add_argument('--port',type=int,default=8765)
    h=sub.add_parser('import-history');h.add_argument('--database',default=str(ROOT/'historical/simulation.db'));h.add_argument('--out',required=True)
    s=sub.add_parser('smoke');s.add_argument('--model',default='llama3.2:latest');s.add_argument('--backend',choices=['fake','local'],default='fake');s.add_argument('--allow-inference',action='store_true')
    args=p.parse_args(argv)
    if args.command=='create':
        data,base=config_file(args.config)
        if 'world' in data:data['world']=str((base/data['world']).resolve())
        for key in ['mode','backend','agents','rounds','world','scorer']:
            if getattr(args,key) is not None:data[key]=getattr(args,key)
        if args.model:
            if data.get('mode','controlled')=='controlled':
                mapping=dict(DEFAULT_MODELS)
                for value in args.model:
                    if '=' not in value:raise ValueError('Controlled --model requires key=exact-tag')
                    key,tag=value.split('=',1);mapping[key]=tag
                data['models']=mapping
            else:data['models']=args.model
        print(create_from(data,args.out));return
    if args.command=='smoke':print(json.dumps(smoke(args.model,args.backend,args.allow_inference),indent=2));return
    if args.command=='import-history':
        from sandbox.compatibility import import_history
        print(import_history(args.database,args.out).path);return
    if args.command=='dashboard':
        from sandbox.dashboard import serve
        serve(args.run,args.port);return
    if args.command=='replay':
        from sandbox.replay import replay
        print(json.dumps(replay(args.run,args.agent,args.round),indent=2));return
    mode=mode_of(args.run)
    if mode=='controlled':
        from sandbox.compatibility import ControlledAdapter
        adapter=ControlledAdapter(args.run)
        if args.command=='run':adapter.execute(args.allow_inference,args.max_turns)
        elif args.command=='score':adapter.score(args.allow_inference)
        elif args.command=='verify':adapter.sync();print('Controlled manifest, legacy seals and event chain verified')
    elif mode=='autonomous':
        if args.command=='score':raise ValueError('Autonomous scoring requires a separately specified evaluator protocol')
        if args.command=='verify':
            # Verification must not require permission to generate or contact Ollama.
            from sandbox.events import Store
            store=Store(Path(args.run)/'sandbox.db');saved=json.loads((Path(args.run)/'sandbox_manifest.json').read_text(encoding='utf-8'))
            if store.get('manifest')['payload']!=saved:raise ValueError('Autonomous manifest mismatch')
            if saved['sources']!=audit.source_hashes(ROOT):raise ValueError('Autonomous source mismatch')
            if saved['environment']!=audit.environment_snapshot():raise ValueError('Autonomous environment mismatch')
            if audit.sha((Path(args.run)/'world.md').read_bytes())!=saved['world']['sha256']:raise ValueError('World mismatch')
            print('Autonomous source, manifest, world and event chain verified')
        else:
            from sandbox.engine import Engine
            Engine(args.run,allow_inference=args.allow_inference).run(args.max_turns)
    else:raise ValueError('Historical references are read-only; they cannot be executed or scored')

if __name__=='__main__':main()
