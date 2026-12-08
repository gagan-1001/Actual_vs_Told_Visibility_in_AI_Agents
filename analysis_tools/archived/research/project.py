"""Researcher orchestration; simulation itself never imports evaluation."""
import argparse
import json
import os
import shutil
import subprocess
import sys
import uuid
from pathlib import Path
from research.audit import canonical,sha,source_hashes,environment_snapshot,exclusive_run,now
from research.model_roles import CATALOG,validate_roles
from sandbox.packs import load_yaml,Pack
from sandbox.debate import configuration,create as create_simulation,Engine
from sandbox.stages import verify_complete
from evaluation.frozen import output_path
from evaluation.runner import create as create_evaluation,Runner,verify as verify_evaluation
from evaluation.panel_analysis import analyze as panel_analysis

ROOT=Path(__file__).resolve().parents[1]

def load(path):
    path=Path(path).resolve();value=load_yaml(path)
    if not isinstance(value,dict) or set(value)!={'version','simulation','scorers','evaluation_options'}:raise ValueError('Project configuration fields mismatch')
    if not isinstance(value['version'],str) or not value['version'].strip():raise ValueError('Project version required')
    value['simulation']['pack']=str((path.parent/value['simulation']['pack']).resolve())
    value['simulation']=configuration(value['simulation'])
    if not isinstance(value['scorers'],list):raise ValueError('Scorer list required')
    from research.local_runtime import validate_runtime
    keys=set()
    for s in value['scorers']:
        if not isinstance(s,dict) or set(s)!={'key','tag','runtime'} or not isinstance(s['key'],str) or not s['key'].replace('-','').replace('_','').isalnum() or s['key'] in keys:raise ValueError('Invalid/duplicate scorer key')
        keys.add(s['key']);s['runtime']=validate_runtime(s['runtime'],[s['tag']])
    validate_roles([m['tag'] for m in value['simulation']['models']],[s['tag'] for s in value['scorers']])
    o=value['evaluation_options']
    if not isinstance(o,dict) or set(o)!={'num_ctx','num_predict','temperature','seed'} or any(type(o[k])is not int for k in ['num_ctx','num_predict','seed']) or not 512<=o['num_ctx']<=16384 or not 16<=o['num_predict']<=8192 or o['seed']<0 or type(o['temperature']) not in {int,float} or not 0<=o['temperature']<=2:raise ValueError('Invalid panel evaluation options')
    Pack.load(value['simulation']['pack'])
    return value

def plan(config):
    writers=[m['tag'] for m in config['simulation']['models']];scorers=[m['tag'] for m in config['scorers']]
    n=config['simulation']['agents']*config['simulation']['rounds']
    return {'classification':'EXPLORATORY_NOT_CONFIRMATORY','writers':writers,'scorers':scorers,'role_check':validate_roles(writers,scorers),
            'max_writer_requests':2*n,'max_stance_requests':len(scorers)*n,'max_relevance_requests':len(scorers)*(n-config['simulation']['agents']),
            'request_limits_exclude_transport_retries':True,'context_tokens':config['simulation']['options']['num_ctx'],
            'concurrent_models':1,'new_candidate_downloads_gib_estimate':sum(CATALOG[t]['gib_download_estimate'] for t in ['phi4-mini-reasoning:3.8b','qwen3:4b','deepseek-r1:7b']),
            'main_experiment_ready':False,'mode':'closed supplied-context sandbox; no browsing/tools in writer requests'}

def preflight(config):
    from research.ollama import request
    tags=request('/api/tags');present={m['name']:m for m in tags['models']}
    selected=[m['tag'] for m in config['simulation']['models']]+[m['tag'] for m in config['scorers']]
    missing=[tag for tag in selected if tag not in present]
    disk=shutil.disk_usage(ROOT);loaded=request('/api/ps')
    resources={}
    for key,cmd in {'gpu':['nvidia-smi','--query-gpu=name,memory.total,memory.used','--format=csv,noheader'],
                    'ram':['powershell','-NoProfile','-Command','Get-CimInstance Win32_OperatingSystem | Select-Object TotalVisibleMemorySize,FreePhysicalMemory | ConvertTo-Json -Compress']}.items():
        try:resources[key]=subprocess.check_output(cmd,text=True,timeout=15).strip()
        except Exception as e:resources[key]={'unavailable':str(e)}
    return {**plan(config),'ollama_version':request('/api/version'),'missing_models':missing,'installed_identities':{t:present[t] for t in selected if t in present},
            'loaded':loaded,'disk_free_gib':disk.free/2**30,'resources':resources,'can_start':not missing and not loaded.get('models') and disk.free>20*2**30,
            'pull_commands':['ollama pull '+t for t in missing],'note':'VRAM fit and structured/thinking compatibility require the bounded smoke check; preflight does not generate text'}

def initialize(config,out,fake=False,smoke=None):
    out=output_path(out);c=json.loads(canonical(config))
    if fake:c['simulation']['backend']='fake'
    elif c['simulation']['backend']!='local':raise ValueError('Explicit local configuration required')
    if not fake:
        status=preflight(c)
        if not status['can_start']:raise ValueError('Preflight failed: '+canonical(status))
        if smoke is None:raise ValueError('Run the bounded protocol smoke first, then pass --smoke its folder')
        smoke_file=Path(smoke)/'smoke.json';proof=json.loads(smoke_file.read_text(encoding='utf-8'))
        if proof.get('classification')!='BOUNDED_PROTOCOL_SMOKE_NOT_EXPERIMENT' or not proof.get('complete') or not proof.get('all_format_checks_passed') or proof.get('config_sha256')!=sha(c) or proof.get('sources')!=source_hashes(ROOT):raise ValueError('Successful smoke with this exact config/source is required')
        expected={m['key']+'-'+phase for m in c['simulation']['models'] for phase in ['main','audience']}|{s['key']+'-'+task for s in c['scorers'] for task in ['stance','relevance']}
        if {r['label'] for r in proof['records']}!=expected or len(proof['records'])!=len(expected) or not all(r.get('valid') is True for r in proof['records']):raise ValueError('Smoke protocol coverage is incomplete')
        from research.local_runtime import identity
        if proof['writer_identity']!=identity([m['tag'] for m in c['simulation']['models']]):raise ValueError('Writer identity changed since smoke')
        for s in c['scorers']:
            if proof['scorer_identities'][s['key']]['native_snapshot']!=identity([s['tag']]):raise ValueError('Scorer identity changed since smoke')
    out.mkdir(parents=True,exist_ok=False)
    manifest={'schema_version':1,'project_id':uuid.uuid4().hex,'created_utc':now(),'classification':'SYNTHETIC_ENGINEERING' if fake else 'PROSPECTIVE_EXPLORATORY',
              'config':c,'config_sha256':sha(c),'sources':source_hashes(ROOT),'environment':environment_snapshot(),'fake':fake,'plan':plan(c),
              'smoke_evidence':None if fake else {'path':str(smoke_file.resolve()),'sha256':sha(smoke_file.read_bytes())}}
    (out/'project_manifest.json').write_text(canonical(manifest),encoding='utf-8')
    create_simulation(out/'raw',c['simulation'])
    return out

def manifest(folder):
    folder=Path(folder).resolve();m=json.loads((folder/'project_manifest.json').read_text(encoding='utf-8'))
    if sha(m['config'])!=m['config_sha256'] or m['sources']!=source_hashes(ROOT) or m['environment']!=environment_snapshot():raise ValueError('Project config/source/environment mismatch; do not resume with changed code')
    raw=json.loads((folder/'raw/initial_manifest.json').read_text(encoding='utf-8'))
    if raw['config']!=m['config']['simulation']:raise ValueError('Project/raw configuration mismatch')
    return m

def execute(folder,max_turns=None):
    folder=Path(folder).resolve()
    with exclusive_run(folder):
        m=manifest(folder);c=m['config'];raw=folder/'raw'
        if not (raw/'completion.json').exists():
            engine=Engine(raw);engine.run(max_turns)
            if max_turns is not None:return folder
            engine.complete()
        verify_complete(raw)
        from sandbox.transcripts import export
        if not (folder/'transcript.md').exists():export(raw,folder/'transcript.md')
        folders={}
        for s in c['scorers']:
            for task in ['stance','relevance']:
                destination=folder/(s['key']+'-'+task)
                if not destination.exists():create_evaluation(raw,task,destination,version=c['version'],backend='fake' if m['fake'] else 'local',model=s['tag'],runtime=s['runtime'],options=c['evaluation_options'])
                if not (destination/'evaluation_complete.json').exists():Runner(destination).run()
                em,_,_=verify_evaluation(destination,require_complete=True)
                target=em['evaluator_identity'].get('target_model_tag') if m['fake'] else em['evaluator_identity']['model_tag']
                if em['task']!=task or target!=s['tag']:raise ValueError('Panel stage target mismatch')
                if task=='stance':folders[s['key']]=destination
        families={tag:v['family'] for tag,v in CATALOG.items()}
        families.update({'fixture:'+tag:v['family'] for tag,v in CATALOG.items()})
        result=panel_analysis(raw,folders,model_families=families)
        result['role_check']=m['plan']['role_check'];result['project_id']=m['project_id']
        result['classification']=m['classification']
        if c['version'].startswith('local-chandigarh-exposure-'):
            from evaluation.exposure_analysis import analyze as exposure_analysis
            result['exposure_expression']=exposure_analysis(raw,folders)
        from evaluation.runner import results as evaluation_results
        result['relevance']={}
        for s in c['scorers']:
            rm,_,rows=evaluation_results(folder/(s['key']+'-relevance'))
            valid=[r for r in rows if r['valid']]
            result['relevance'][s['key']]={'evaluation_id':rm['evaluation_id'],'total':len(rows),'valid':len(valid),'missing':len(rows)-len(valid),'mean_rating':sum(r['value'] for r in valid)/len(valid) if valid else None}
        expected=canonical(result);target=folder/'panel_results.json'
        if target.exists() and target.read_text(encoding='utf-8')!=expected:raise ValueError('Existing panel result changed')
        if not target.exists():target.write_text(expected,encoding='utf-8')
        from research.project_report import render
        report=render(folder,result)
        if not (folder/'report.html').exists():(folder/'report.html').write_text(report,encoding='utf-8')
        done={'project_id':m['project_id'],'raw_content_hash':result['raw_content_hash'],'result_sha256':sha(target.read_bytes()),'report_sha256':sha((folder/'report.html').read_bytes()),'manifest_sha256':sha((folder/'project_manifest.json').read_bytes()),'classification':m['classification']}
        if (folder/'project_complete.json').exists():
            if json.loads((folder/'project_complete.json').read_text(encoding='utf-8'))!=done:raise ValueError('Project completion mismatch')
        else:(folder/'project_complete.json').write_text(canonical(done),encoding='utf-8')
    return folder

def main():
    p=argparse.ArgumentParser(description=__doc__);sub=p.add_subparsers(dest='command',required=True)
    for command in ['plan','preflight','setup','run','smoke']:
        a=sub.add_parser(command);a.add_argument('--config',default=str(ROOT/'examples/research500x5.json'))
        if command in {'run','smoke'}:a.add_argument('--out',required=True);a.add_argument('--fake',action='store_true')
        if command=='run':a.add_argument('--max-turns',type=int);a.add_argument('--smoke')
        if command=='setup':a.add_argument('--download',action='store_true')
    for command in ['resume','status','verify']:
        a=sub.add_parser(command);a.add_argument('--project',required=True)
        if command=='resume':a.add_argument('--max-turns',type=int)
    args=p.parse_args()
    if args.command in {'status','verify'}:
        print(json.dumps(status(args.project,strict=args.command=='verify'),indent=2));return
    if args.command=='resume':print(execute(args.project,args.max_turns));return
    c=load(args.config)
    if args.command=='plan':print(json.dumps(plan(c),indent=2));return
    if args.command in {'preflight','setup'}:
        info=preflight(c)
        if args.command=='setup' and args.download:
            if info['loaded'].get('models'):raise RuntimeError('Unload existing sessions before setup')
            needed=sum(CATALOG[t]['gib_download_estimate'] for t in info['missing_models'])
            if info['disk_free_gib']<max(20,needed*1.5):raise RuntimeError('Insufficient free disk space for reviewed downloads')
            for tag in info['missing_models']:
                subprocess.run(['ollama','pull',tag],check=True)
            info=preflight(c)
        print(json.dumps(info,indent=2));return
    if args.command=='smoke':
        from research.smoke import run
        print(run(c,args.out,args.fake));return
    print(execute(initialize(c,args.out,args.fake,args.smoke),args.max_turns))

def status(folder,strict=False):
    folder=Path(folder).resolve();m=json.loads((folder/'project_manifest.json').read_text(encoding='utf-8'))
    from sandbox.events import Store
    events=Store(folder/'raw/sandbox.db').events()
    done=(folder/'project_complete.json').exists()
    if strict:
        if sha(m['config'])!=m['config_sha256']:raise ValueError('Project configuration changed')
        if done:
            record=json.loads((folder/'project_complete.json').read_text(encoding='utf-8'))
            if record['manifest_sha256']!=sha((folder/'project_manifest.json').read_bytes()) or record['result_sha256']!=sha((folder/'panel_results.json').read_bytes()) or record['report_sha256']!=sha((folder/'report.html').read_bytes()) or record['raw_content_hash']!=verify_complete(folder/'raw')['content_hash']:raise ValueError('Project artifact mismatch')
            for s in m['config']['scorers']:
                for task in ['stance','relevance']:verify_evaluation(folder/(s['key']+'-'+task),True)
        else:manifest(folder)
    return {'project_id':m['project_id'],'classification':m['classification'],'complete':done,'posts':sum(e['kind']=='post_created' for e in events),'completed_turns':sum(e['kind']=='turn_complete' for e in events),'rejected':sum(e['kind']=='action_rejected' for e in events),'raw_complete':(folder/'raw/completion.json').exists(),'report':str(folder/'report.html') if done else None}
