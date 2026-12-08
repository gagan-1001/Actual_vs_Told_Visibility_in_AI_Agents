"""Prospective runner. Default backend is deterministic fake; no cloud fallback.

Examples (from the development root):
  python audited_run.py create --backend fake --agents 48 --rounds 2
  python audited_run.py execute --run runs/<id>
  python audited_run.py replay --run runs/<id> --agent 0 --round 1
Real generation additionally requires --allow-inference. Never runs analysis or
the confirmatory experiment automatically. Legacy scientific prompts are reused.
"""
import argparse
import json
import os
import sqlite3
import sys
import uuid
from pathlib import Path
from research import audit

ROOT=Path(__file__).resolve().parent

def configure(run_dir, agents, rounds, world_path=None, models=None, scorer=None):
    # Explicit env overrides prevent .env auto-discovery from selecting remote APIs.
    os.environ.update(MODEL_SET='local', N_AGENTS=str(agents), N_ROUNDS=str(rounds))
    import config
    if config.N_AGENTS!=agents or config.N_ROUNDS!=rounds:
        raise ValueError('Use a new Python process when switching experiment scales')
    config.DB_PATH=str(Path(run_dir).resolve()/'simulation.db')
    config.CONTEXT_PACK_PATH=str(Path(world_path).resolve() if world_path else ROOT/'context/bharatcar_brief.md')
    if models is not None:
        if set(models)!=set(config.MODEL_POOL_LOCAL) or any(not isinstance(v,str) or not v.strip() for v in models.values()):
            raise ValueError('Controlled mode requires explicit tags for gemma/gpt-oss/mistral/llama')
        config.MODEL_POOL={k:{'provider':'ollama','model':models[k]} for k in config.MODEL_POOL_LOCAL}
    if scorer is not None:
        if not isinstance(scorer,str) or not scorer.strip():raise ValueError('Invalid scorer tag')
        config.SCORER_MODEL={'provider':'ollama','model':scorer}
        config.MODEL_NAME=scorer
    if config.SCORER_MODEL['model'] in {m['model'] for m in config.MODEL_POOL.values()}:
        raise ValueError('Scorer and writer model tags must be separate')
    config.MAX_CONCURRENT_REQUESTS=1
    config.PROVIDERS['ollama']['concurrency']=1
    config.PACING_SECONDS_BETWEEN_CALLS=0
    config.validate_config()
    from urllib.parse import urlparse
    if any(spec['provider']!='ollama' for spec in [*config.MODEL_POOL.values(),config.SCORER_MODEL]):
        raise ValueError('Audited local runner refuses remote provider routing')
    endpoint=urlparse(config.PROVIDERS['ollama']['base_url'])
    if endpoint.scheme!='http' or endpoint.hostname not in {'localhost','127.0.0.1','::1'}:
        raise ValueError('Ollama endpoint must be loopback; remote/API fallback is disabled')
    if config.ENGAGEMENT_ENABLED or config.REWIRING_ENABLED:
        raise ValueError('Audit runner currently supports fixed-network v3 only')
    return config

def create(agents=48, rounds=3, backend='fake', destination=None, world_path=None, models=None, scorer=None):
    if agents % 48 or agents<48 or rounds<1:
        raise ValueError('Require complete four-cell x four-model x three-diet blocks and positive rounds')
    run_id='engineering-'+uuid.uuid4().hex if backend=='fake' else 'pilot-'+uuid.uuid4().hex
    run_dir=Path(destination) if destination else ROOT/'runs'/run_id
    run_dir.mkdir(parents=True, exist_ok=False)
    frozen_world=None
    if world_path is not None:
        frozen_world=run_dir/'world.md'
        with frozen_world.open('xb') as stream:stream.write(Path(world_path).read_bytes())
    config=configure(run_dir,agents,rounds,frozen_world,models,scorer)
    import db_setup, graph_init, set_run_config
    db_setup.init_db(config.DB_PATH)
    roster,_=graph_init.build_agent_roster()
    _,ties=graph_init.build_graph(roster)
    graph_init.write_to_db(roster,ties)
    with audit.connect(config.DB_PATH) as c:
        c.executemany('INSERT INTO run_config VALUES (?,?)', [('topic',config.DEFAULT_TOPIC),('pole_negative',set_run_config.NEG),('pole_positive',set_run_config.POS)])
    network=audit.validate_network(config.DB_PATH,agents,config.MODEL_POOL,config.INFO_DIETS)
    names=[m['model'] for m in config.MODEL_POOL.values()]+[config.SCORER_MODEL['model']]
    if backend=='fake':
        identity={name:{'fixture':True,'digest':'fake-v1'} for name in names}
    else:
        from research.ollama import identities
        identity=identities(names)
    audit.freeze(run_dir,ROOT,config,identity,backend)
    audit.event(config.DB_PATH,'created',network)
    return run_dir

def load(run_dir):
    run_dir=Path(run_dir).resolve()
    saved=json.loads((run_dir/'manifest.json').read_text(encoding='utf-8'))
    config=configure(run_dir,saved['config']['N_AGENTS'],saved['config']['N_ROUNDS'],saved['config']['CONTEXT_PACK_PATH'],
                     {k:v['model'] for k,v in saved['config']['MODEL_POOL'].items()},saved['config']['SCORER_MODEL']['model'])
    manifest=audit.verify(run_dir,ROOT,config)
    audit.validate_network(config.DB_PATH,config.N_AGENTS,config.MODEL_POOL,config.INFO_DIETS)
    return config,manifest

def install_prompt_logging(config):
    import simulate
    original=simulate.build_prompt_and_feed
    def logged(agent_id,round_num,*args,**kwargs):
        prompt,ids=original(agent_id,round_num,*args,**kwargs)
        audit.store_prompt(config.DB_PATH,agent_id,round_num,prompt,ids)
        return prompt,ids
    simulate.build_prompt_and_feed=logged

def round_done(config, r):
    import simulate
    with audit.connect(config.DB_PATH) as c:
        ids=[x[0] for x in c.execute('SELECT agent_id FROM agents')]
        present={x[0] for x in c.execute('SELECT agent_id FROM posts WHERE round_num=?',(r,))}
        if present!=set(ids):
            return False
        if simulate.check_needed(r):
            missing=c.execute('SELECT COUNT(*) FROM posts p LEFT JOIN manipulation_check m ON p.agent_id=m.agent_id AND p.round_num=m.round_num WHERE p.round_num=? AND p.quality_flag IS NULL AND m.agent_id IS NULL',(r,)).fetchone()[0]
            return missing==0
    return True

def execute(run_dir, allow_inference=False, max_agents=None):
    with audit.exclusive_run(run_dir):
        return _execute(run_dir,allow_inference,max_agents)

def _execute(run_dir, allow_inference=False, max_agents=None):
    config,manifest=load(run_dir)
    if manifest['backend']!='fake':
        if not allow_inference:
            raise RuntimeError('Real generation requires explicit --allow-inference; no calls made')
        from research.ollama import identities, assert_no_loaded, unload
        names=[m['model'] for m in config.MODEL_POOL.values()]+[config.SCORER_MODEL['model']]
        if identities(names)!=manifest['model_identity']:
            raise ValueError('Installed model identity/template differs from frozen manifest')
        assert_no_loaded()
    else:
        from research.fake import FakeClient
        import gemini_client
        gemini_client._clients['ollama']=FakeClient()
    import simulate
    install_prompt_logging(config)
    done=0
    for r in range(config.N_ROUNDS):
        if r and not round_done(config,r-1):
            raise ValueError('Previous round or follow-up incomplete')
        for key,spec in config.MODEL_POOL.items():
            with audit.connect(config.DB_PATH) as c:
                ids=[x[0] for x in c.execute('SELECT agent_id FROM agents WHERE llm_model=? ORDER BY agent_id',(key,))]
            try:
                for aid in ids:
                    with audit.actor(config.DB_PATH,agent_id=aid,round_num=r,phase='writer_and_followup',model_key=key):
                        simulate.process_agent(aid,r,config.DEFAULT_TOPIC)
                    done+=1
                    if max_agents is not None and done>=max_agents:
                        audit.event(config.DB_PATH,'intentional_checkpoint',{'processed':done})
                        return
            except BaseException as error:
                audit.event(config.DB_PATH,'stopped',{'type':type(error).__name__,'message':str(error),'round':r,'model':key})
                raise
            finally:
                if manifest['backend']!='fake':
                    unload(spec['model'])
        if not round_done(config,r):
            raise RuntimeError(f'Round {r} incomplete')
        audit.event(config.DB_PATH,'round_complete',{'round':r})

def score(run_dir,allow_inference=False):
    with audit.exclusive_run(run_dir):
        return _score(run_dir,allow_inference)

def _score(run_dir,allow_inference=False):
    config,manifest=load(run_dir)
    if manifest['backend']!='fake' and not allow_inference:
        raise RuntimeError('Scoring requires explicit --allow-inference')
    if manifest['backend']=='fake':
        import gemini_client
        from research.fake import FakeClient
        gemini_client._clients['ollama']=FakeClient()
    else:
        from research.ollama import identities, assert_no_loaded, unload
        names=[m['model'] for m in config.MODEL_POOL.values()]+[config.SCORER_MODEL['model']]
        if identities(names)!=manifest['model_identity']:
            raise ValueError('Model identity drift')
        assert_no_loaded()
    import stance_scorer
    with audit.connect(config.DB_PATH) as c:
        cfg=dict(c.execute('SELECT key,value FROM run_config'))
        posts=c.execute('SELECT post_id,text FROM posts WHERE quality_flag IS NULL AND stance_score IS NULL ORDER BY post_id').fetchall()
    try:
        for pid,text in posts:
            with audit.actor(config.DB_PATH,phase='scorer',post_id=pid):
                value=stance_scorer.score_single(text,cfg['topic'],cfg['pole_negative'],cfg['pole_positive'],key=pid)
            if value is not None:
                with audit.connect(config.DB_PATH) as c:
                    c.execute("UPDATE posts SET stance_score=?,score_method='single' WHERE post_id=? AND stance_score IS NULL",(value,pid))
                    audit.seal(c,'score',str(pid))
            else:
                audit.event(config.DB_PATH,'invalid_score',{'post_id':pid})
    finally:
        if manifest['backend']!='fake':
            unload(config.SCORER_MODEL['model'])

def main():
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest='command',required=True)
    create_p=sub.add_parser('create'); create_p.add_argument('--backend',choices=['fake','local'],default='fake'); create_p.add_argument('--agents',type=int,default=48); create_p.add_argument('--rounds',type=int,default=3)
    for cmd in ['execute','score','replay','verify','analyze']:
        ap=sub.add_parser(cmd); ap.add_argument('--run',required=True)
        if cmd in ['execute','score']: ap.add_argument('--allow-inference',action='store_true')
        if cmd=='execute': ap.add_argument('--max-agents',type=int)
        if cmd=='replay': ap.add_argument('--agent',type=int,required=True); ap.add_argument('--round',type=int,required=True)
    a=p.parse_args()
    if a.command=='create': print(create(a.agents,a.rounds,a.backend))
    elif a.command=='execute': execute(a.run,a.allow_inference,a.max_agents)
    elif a.command=='score': score(a.run,a.allow_inference)
    elif a.command=='replay': print(json.dumps(audit.replay(Path(a.run)/'simulation.db',a.agent,a.round),indent=2))
    elif a.command=='verify': load(a.run); print('Manifest, configuration, source, environment and design verified')
    elif a.command=='analyze':
        load(a.run)
        from research.reporting import analyze
        print(analyze(a.run))

if __name__=='__main__':
    main()
