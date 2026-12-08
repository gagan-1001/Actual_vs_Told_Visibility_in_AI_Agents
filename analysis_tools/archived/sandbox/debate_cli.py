"""Gate D CLI: fake simulation, raw completion, replay and transcripts only."""
import argparse
import json
import uuid
from pathlib import Path
from sandbox.packs import Pack,load_yaml
from sandbox.debate import create,Engine,PROTOCOL
from sandbox.events import Store
from research.audit import sha

ROOT=Path(__file__).resolve().parents[1]

def load_config(path):
    path=Path(path).resolve();c=load_yaml(path)
    if not isinstance(c,dict):raise ValueError('Run config must be a mapping')
    if 'pack' in c:c['pack']=str((path.parent/c['pack']).resolve())
    return c

def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__);sub=p.add_subparsers(dest='command',required=True)
    v=sub.add_parser('validate-pack');v.add_argument('pack')
    i=sub.add_parser('init');i.add_argument('--config',required=True);i.add_argument('--out')
    for name in ['run','resume','inspect','verify','complete','replay','transcript']:
        a=sub.add_parser(name);a.add_argument('--run',required=True)
        if name in {'run','resume'}:a.add_argument('--max-turns',type=int)
        if name=='replay':a.add_argument('--agent',type=int,required=True);a.add_argument('--round',type=int,required=True)
        if name=='transcript':a.add_argument('--out',required=True)
    args=p.parse_args(argv)
    if args.command=='validate-pack':print(json.dumps(Pack.load(args.pack).describe(),indent=2,ensure_ascii=True));return
    if args.command=='init':
        run=args.out or ROOT/'runs'/('neutral-fake-'+uuid.uuid4().hex)
        print(create(run,load_config(args.config)));return
    run=Path(args.run).resolve()
    if args.command=='transcript':
        from sandbox.transcripts import export
        print(export(run,args.out));return
    if args.command=='replay':
        store=Store(run/'sandbox.db');obs=store.get(f'observation:{args.round}:{args.agent}')
        if obs is None:raise ValueError('Observation was not delivered')
        if sha(obs['payload']['prompt'].encode())!=obs['payload']['prompt_sha256']:raise ValueError('Prompt changed')
        events=[e for e in store.events() if e['actor']==args.agent and e['round_num']==args.round]
        print(json.dumps({'observation':obs['payload'],'events':events},indent=2));return
    engine=Engine(run)
    if args.command in {'run','resume'}:engine.run(args.max_turns)
    elif args.command=='verify':engine.verify();print('Pack, source, assignments, graph, thread scope and recorded raw integrity verified')
    elif args.command=='complete':print(json.dumps(engine.complete(),indent=2))
    elif args.command=='inspect':
        events=engine.store.events()
        print(json.dumps({'run_id':engine.manifest['run_id'],'protocol_id':PROTOCOL,'classification':engine.manifest['classification'],
                          'stage':'SIMULATION_COMPLETE' if (run/'completion.json').exists() else 'SIMULATING',
                          'completed_rounds':sum(e['kind']=='round_checkpoint' for e in events),'posts':sum(e['kind']=='post_created' for e in events),
                          'rejected_opportunities':sum(e['kind']=='action_rejected' for e in events),'evaluation':'Separate post-simulation research_cli.py stage'},indent=2))

if __name__=='__main__':main()
