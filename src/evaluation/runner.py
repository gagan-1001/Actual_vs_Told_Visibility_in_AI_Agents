"""Versioned post-simulation evaluations. Gate E permits fake judges only."""
import json
import os
import random
import stat
import sys
import uuid
from pathlib import Path
from research.audit import canonical,sha,now,exclusive_run,environment_snapshot
from evaluation.frozen import FrozenRun,output_path
from evaluation.rubrics import rubric_for,make_prompt,parse_stance,parse_relevance,parse_stance_json,STANCE_SCHEMA,RELEVANCE_SCHEMA
from evaluation.fake import FakeJudge,PanelFakeJudge
from evaluation.storage import connect,initialize,read_manifest

ROOT=Path(__file__).resolve().parents[1]

def sources():
    files=list((ROOT/'evaluation').rglob('*.py'))+list((ROOT/'research').glob('*.py'))+[ROOT/'research_cli.py']
    return {p.relative_to(ROOT).as_posix():sha(p.read_bytes()) for p in sorted(files) if p.is_file()}

def create(run,task,out,version='engineering-v1',backend='fake',adapter=None,model=None,runtime=None,options=None):
    if backend not in {'fake','local'}:raise PermissionError('Unsupported evaluator backend')
    if backend=='local' and not model:raise PermissionError('Local evaluator requires an explicit model and separate roles')
    if task not in {'stance','relevance'}:raise ValueError('Unknown evaluation task')
    if not isinstance(version,str) or not version.strip():raise ValueError('Evaluation version is required')
    raw=FrozenRun(run);rubric=rubric_for(raw,task,structured=backend=='local')
    if backend=='local':
        if adapter is not None:raise PermissionError('Local scorer must use native adapter')
        from evaluation.native import NativeJudge
        judge=NativeJudge(model,[m['tag'] for m in raw.manifest['config']['models']],runtime)
    else:
        judge=adapter or (PanelFakeJudge(model) if model else FakeJudge())
        if judge.identity.get('backend')!='fake':raise PermissionError('Fake stage requires an explicitly fake judge')
    settings=options or {'num_ctx':4096,'num_predict':512,'temperature':0,'seed':1729}
    if set(settings)!={'num_ctx','num_predict','temperature','seed'} or any(type(settings[k])is not int for k in ['num_ctx','num_predict','seed']) or not 512<=settings['num_ctx']<=16384 or not 16<=settings['num_predict']<=8192 or settings['seed']<0 or type(settings['temperature']) not in {int,float} or not 0<=settings['temperature']<=2:raise ValueError('Invalid evaluator inference options')
    items=raw.text_items(task);random.Random(1729).shuffle(items)
    inputs=[]
    for item in items:
        prompt,orientation=make_prompt(task,item,rubric,raw.manifest['config']['seeds']['feed'])
        inputs.append((item,prompt,orientation))
    out=output_path(out);out.mkdir(parents=True,exist_ok=False)
    m={'schema_version':1,'evaluation_id':uuid.uuid4().hex,'created_utc':now(),'task':task,'version':version,
       'classification':'SYNTHETIC_ENGINEERING_EVALUATION' if backend=='fake' else 'PROSPECTIVE_EXPLORATORY_EVALUATION','source_classification':raw.manifest['classification'],
       'source_run':str(raw.path),'source_run_id':raw.manifest['run_id'],'raw_content_hash':raw.content_hash,
       'rubric':rubric,'rubric_sha256':sha(rubric),'evaluator_identity':judge.identity,
       'options':settings,'max_transport_attempts':2,
       'item_order':[i['post_id'] for i in items],'inputs_sha256':sha(inputs),'sources':sources(),'environment':environment_snapshot(),
       'missing_policy':'Invalid output is a retained missing judgment; no semantic retry, neutral imputation or score rebalancing',
       'seed_rule':'base seed + first 7 hexadecimal SHA256 digits of post ID; orientation uses frozen feed seed and post ID',
       'validation_status':'ENGINEERING_ONLY; no real model or human validation' if backend=='fake' else 'UNVALIDATED_MEASUREMENT; real local scorer, no human validation'}
    initialize(out,m,inputs)
    with (out/'rubric.json').open('x',encoding='utf-8') as f:f.write(canonical(rubric))
    snapshot=out/'source_snapshot'
    for name,value in m['sources'].items():
        target=snapshot/name;target.parent.mkdir(parents=True,exist_ok=True);data=(ROOT/name).read_bytes()
        if sha(data)!=value:raise ValueError('Evaluator source changed during initialization')
        with target.open('xb') as f:f.write(data)
    raw.reverify();return out

def artifacts(folder):
    folder=Path(folder);files=[folder/'evaluation.db',folder/'evaluation_manifest.json',folder/'rubric.json']
    files+=sorted(p for p in (folder/'source_snapshot').rglob('*') if p.is_file())
    if any(p.is_symlink() or not p.resolve().is_relative_to(folder.resolve()) for p in files):raise ValueError('Unsafe evaluation artifact path')
    return {p.relative_to(folder).as_posix():sha(p.read_bytes()) for p in files}

def verify(folder,require_complete=False,current_sources=False):
    folder=Path(folder).resolve();m=read_manifest(folder);raw=FrozenRun(m['source_run'])
    if raw.content_hash!=m['raw_content_hash'] or raw.manifest['run_id']!=m['source_run_id']:raise ValueError('Evaluation belongs to a different frozen raw dataset')
    if m['rubric_sha256']!=sha(m['rubric']) or json.loads((folder/'rubric.json').read_text(encoding='utf-8'))!=m['rubric']:raise ValueError('Evaluation rubric changed')
    if current_sources and (m['sources']!=sources() or m['environment']!=environment_snapshot()):raise ValueError('Evaluation resume source/environment mismatch')
    for name,value in m['sources'].items():
        if sha((folder/'source_snapshot'/name).read_bytes())!=value:raise ValueError('Archived evaluator source changed')
    with connect(folder/'evaluation.db',True) as c:
        if c.execute('PRAGMA integrity_check').fetchone()[0]!='ok':raise ValueError('Evaluation DB integrity failure')
        items=c.execute('SELECT * FROM items ORDER BY rowid').fetchall()
        frozen_inputs=[]
        for row in items:
            if sha(row['prompt'].encode())!=row['prompt_sha256']:raise ValueError('Stored judge prompt changed')
            frozen_inputs.append((json.loads(row['payload']),row['prompt'],json.loads(row['orientation'])))
        if sha(frozen_inputs)!=m['inputs_sha256'] or [r['item_key'] for r in items]!=m['item_order']:raise ValueError('Evaluation inputs/order changed')
        n=c.execute('SELECT COUNT(*) FROM results').fetchone()[0]
    completed=(folder/'evaluation_complete.json').exists()
    if completed:
        done=json.loads((folder/'evaluation_complete.json').read_text(encoding='utf-8'))
        if sha(done)!=(folder/'evaluation_complete.sha256').read_text(encoding='ascii').strip() or done['artifacts']!=artifacts(folder):raise ValueError('Completed evaluation content changed')
        if n!=len(items) or done['result_count']!=n or done['evaluation_id']!=m['evaluation_id']:raise ValueError('Evaluation completion/count mismatch')
    elif require_complete:raise ValueError('Evaluation is incomplete')
    return m,raw,completed

class Runner:
    def __init__(self,folder,adapter=None):
        self.folder=Path(folder).resolve();self.manifest,self.raw,_=verify(self.folder,current_sources=True)
        if self.manifest['evaluator_identity']['backend']=='local':
            if adapter is not None:raise PermissionError('Native evaluator cannot be replaced at resume')
            from evaluation.native import NativeJudge
            saved=self.manifest['evaluator_identity']
            self.judge=NativeJudge(saved['model_tag'],[m['tag'] for m in self.raw.manifest['config']['models']],saved['runtime'],saved['native_snapshot'])
        else:
            saved=self.manifest['evaluator_identity']
            self.judge=adapter or (PanelFakeJudge(saved['target_model_tag']) if saved['model_tag'].startswith('fixture:') else FakeJudge())
        if self.judge.identity!=self.manifest['evaluator_identity']:raise ValueError('Evaluator identity changed; create another version')

    def run(self,max_items=None):
        if max_items is not None and (type(max_items)is not int or max_items<1):raise ValueError('max_items must be positive')
        with exclusive_run(self.folder),self.judge:
            m,raw,completed=verify(self.folder,current_sources=True)
            if completed:
                for name in [*artifacts(self.folder),'evaluation_complete.json','evaluation_complete.sha256']:(self.folder/name).chmod(stat.S_IREAD)
                return self.folder
            processed=0
            for key in m['item_order']:
                with connect(self.folder/'evaluation.db',True) as c:
                    if c.execute('SELECT 1 FROM results WHERE item_key=?',(key,)).fetchone():continue
                    item=dict(c.execute('SELECT * FROM items WHERE item_key=?',(key,)).fetchone())
                    calls=[dict(r) for r in c.execute('SELECT * FROM calls WHERE item_key=? ORDER BY attempt',(key,))]
                success=next((r for r in reversed(calls) if r['finished_utc'] and r['error'] is None and r['raw_response'] is not None),None)
                if success is None:
                    options={**m['options'],'seed':m['options']['seed']+int(sha(key.encode())[:7],16)}
                    request={'model':m['evaluator_identity']['model_tag'],'messages':[{'role':'user','content':item['prompt']}],'task':m['task'],'options':options}
                    if m['rubric'].get('response_format')=='structured-json-v2':request['format']=STANCE_SCHEMA if m['task']=='stance' else RELEVANCE_SCHEMA
                    if m['evaluator_identity']['backend']=='local':request['native_request']=self.judge.prepare(request)
                    for attempt in range(len(calls),m['max_transport_attempts']):
                        with connect(self.folder/'evaluation.db') as c:
                            call_id=c.execute('INSERT INTO calls(item_key,attempt,request,started_utc) VALUES (?,?,?,?)',(key,attempt+1,canonical(request),now())).lastrowid
                        try:response=self.judge.generate(request)
                        except (TimeoutError,ConnectionError) as error:
                            with connect(self.folder/'evaluation.db') as c:c.execute('UPDATE calls SET error=?,finished_utc=? WHERE call_id=? AND finished_utc IS NULL',(f'{type(error).__name__}: {error}',now(),call_id))
                            continue
                        except Exception as error:
                            with connect(self.folder/'evaluation.db') as c:c.execute('UPDATE calls SET error=?,finished_utc=? WHERE call_id=? AND finished_utc IS NULL',(f'{type(error).__name__}: {error}',now(),call_id))
                            raise
                        # Persist the whole response BEFORE parsing any fields.
                        with connect(self.folder/'evaluation.db') as c:
                            c.execute('UPDATE calls SET raw_response=?,finished_utc=? WHERE call_id=? AND finished_utc IS NULL',(canonical(response),now(),call_id))
                            success=dict(c.execute('SELECT * FROM calls WHERE call_id=?',(call_id,)).fetchone())
                        break
                if success is None:raise RuntimeError('Evaluation transport budget exhausted; attempts retained')
                flags=[];parsed={'value':None,'category':None,'rationale':'','uncertainty_notes':''}
                try:
                    response=json.loads(success['raw_response'])
                    if not isinstance(response,dict) or not isinstance(response.get('message'),dict):raise ValueError('Malformed evaluator envelope')
                    if response.get('done_reason')=='length':raise ValueError('Truncated evaluator output')
                    final=response['message'].get('content')
                    if not isinstance(final,str) or not final.strip():raise ValueError('Blank final evaluator content')
                    if m['task']=='stance':
                        parser=parse_stance_json if m['rubric'].get('response_format')=='structured-json-v2' else parse_stance
                        parsed=parser(final,json.loads(item['orientation']))
                    else:parsed=parse_relevance(final)
                    if m['rubric'].get('response_format')=='structured-json-v2' and m['task']=='relevance' and (len(parsed['rationale'])>600 or len(parsed['uncertainty_notes'])>400):raise ValueError('Relevance explanation length limit exceeded')
                except ValueError as error:flags=[str(error)]
                with connect(self.folder/'evaluation.db') as c:
                    c.execute('INSERT INTO results VALUES (?,?,?,?,?,?,?,?,?)',(key,success['call_id'],parsed['value'],parsed['category'],int(not flags),canonical(flags),parsed['rationale'],parsed['uncertainty_notes'],now()))
                processed+=1
                if m['evaluator_identity']['backend']=='local' and (processed==1 or processed%16==0):print(f"{m['evaluator_identity']['model_tag']} | {m['task']} | {processed} new judgments saved",file=sys.stderr,flush=True)
                if max_items is not None and processed>=max_items:return self.folder
            if m['evaluator_identity']['backend']=='local':self.judge.adapter.close()
            raw.reverify()
            with connect(self.folder/'evaluation.db',True) as c:
                n=c.execute('SELECT COUNT(*) FROM results').fetchone()[0]
                if n!=len(m['item_order']):raise ValueError('Evaluation has missing work')
                finished=c.execute('SELECT MAX(timestamp_utc) FROM results').fetchone()[0] or m['created_utc']
            files=artifacts(self.folder)
            done={'evaluation_id':m['evaluation_id'],'source_run_id':m['source_run_id'],'raw_content_hash':m['raw_content_hash'],
                  'classification':m['classification'],'task':m['task'],'result_count':n,'completed_utc':finished,'artifacts':files}
            digest_file=self.folder/'evaluation_complete.sha256';pending=self.folder/'evaluation_complete.pending'
            if digest_file.exists():
                if digest_file.read_text(encoding='ascii').strip()!=sha(done):raise ValueError('Interrupted completion hash conflict')
            else:
                with digest_file.open('x',encoding='ascii') as f:f.write(sha(done)+'\n')
            if pending.exists():
                if pending.read_text(encoding='utf-8')!=canonical(done):raise ValueError('Interrupted completion record conflict')
            else:
                with pending.open('x',encoding='utf-8') as f:f.write(canonical(done))
            os.replace(pending,self.folder/'evaluation_complete.json')
            for name in [*files,'evaluation_complete.json','evaluation_complete.sha256']:(self.folder/name).chmod(stat.S_IREAD)
            verify(self.folder,require_complete=True)
            return self.folder

def results(folder):
    m,raw,_=verify(folder,require_complete=True)
    with connect(Path(folder)/'evaluation.db',True) as c:rows=[dict(r) for r in c.execute('SELECT * FROM results ORDER BY item_key')]
    return m,raw,rows
