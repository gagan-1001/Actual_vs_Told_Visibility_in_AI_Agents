"""Bounded protocol check, separate from any scientific dataset."""
import json
from pathlib import Path
from research.audit import canonical,sha,now,source_hashes
from research.local_runtime import LocalAdapter,identity
from sandbox.packs import Pack
from sandbox.roster import build
from sandbox.debate_observations import build as observe
from sandbox.debate_inference import FakeAdapter,normalize,audience_question
from sandbox.debate import audience_values
from sandbox.types import parse_actions
from evaluation.frozen import output_path
from evaluation.native import NativeJudge
from evaluation.fake import FakeJudge
from evaluation.rubrics import rubric_for,make_prompt,parse_stance,parse_stance_json,parse_relevance,STANCE_SCHEMA,RELEVANCE_SCHEMA

def run(config,out,fake=False):
    c=config['simulation'];pack=Pack.load(c['pack']);agents,edges,_=__import__('sandbox.debate',fromlist=['assign']).assign(pack,c)
    out=output_path(out);out.mkdir(parents=True,exist_ok=False)
    records=[]
    meta={'classification':'SYNTHETIC_ENGINEERING' if fake else 'BOUNDED_PROTOCOL_SMOKE_NOT_EXPERIMENT','created_utc':now(),'config':config,'config_sha256':sha(config),'sources':source_hashes(Path(__file__).resolve().parents[1]),'records':records,'human_validation':False,'scorer_identities':{}}
    def save():(out/'smoke.json').write_text(json.dumps(meta,indent=2),encoding='utf-8')
    def call(adapter,request,parser,label):
        if not fake:request['native_request']=adapter.prepare(request)
        rec={'label':label,'request':request};records.append(rec);save()
        try:
            rec['response']=adapter.generate(request);save() # raw before parsing
            final,_=normalize(rec['response']);rec['parsed']=parser(final);rec['valid']=True
        except Exception as e:rec['valid']=False;rec['error']=f'{type(e).__name__}: {e}';save();raise
        finally:save()
        return final
    tags=[m['tag'] for m in c['models']]
    try:
        snapshot=None if fake else identity(tags)
        meta['writer_identity']=snapshot;save()
        with (FakeAdapter() if fake else LocalAdapter(snapshot,c['runtime'])) as adapter:
            for model in c['models']:
                a=next(a for a in agents if a['llm_model']==model['key']);settings={**c['limits'],'feed_seed':c['seeds']['feed']}
                fixtures=[]
                if c.get('study'):
                    fixtures=[{'post_id':f'p:0:{u}','author_id':u,'author_handle':f'@u{u}','round_num':0,'text':'Smoke fixture: verified insurance and fare compliance should inform reinstatement.','parent_post_id':None,'thread_id':f'p:0:{u}'} for u in a['planned_feed_authors']]
                obs,prompt,_=observe(a,1 if fixtures else 0,pack,fixtures,set(map(tuple,edges)),[],settings)
                request={'model':model['tag'],'prompt':prompt,'messages':[{'role':'user','content':prompt}],'options':{**c['options'],'seed':c['seeds']['inference']},'role':'main','response_targets':obs['response_targets']}
                def action(text):
                    actions=parse_actions(text,1)
                    if actions[0].kind not in {'post','reply'} or (actions[0].kind=='reply' and actions[0].target not in obs['response_targets']):raise ValueError('Invalid controlled action or unauthorized reply')
                    return [x.public() for x in actions]
                final=call(adapter,request,action,model['key']+'-main')
                question=audience_question(not fake)
                request={**request,'role':'audience','prompt':question,'messages':[{'role':'user','content':prompt},{'role':'assistant','content':final},{'role':'user','content':question}]}
                def audience(text):
                    value=audience_values(text,structured=not fake)
                    if value['validation_flags']:raise ValueError('Invalid audience response')
                    return value
                call(adapter,request,audience,model['key']+'-audience')
        from evaluation.rubrics import reference_strings
        for scorer in config['scorers']:
            judge=FakeJudge() if fake else NativeJudge(scorer['tag'],tags,scorer['runtime'])
            meta['scorer_identities'][scorer['key']]=judge.identity;save()
            with judge:
                for task in ['stance','relevance']:
                    if task=='stance':
                        ref=reference_strings(Path(__file__).resolve().parents[1]/'stance_scorer.py')
                        rubric={**ref,'topic':pack.describe()['topic'],'poles':pack.describe()['poles']}
                        if not fake:rubric.update(response_format='structured-json-v2',version='reference-direction-strength-json-v2')
                        item={'post_id':'smoke-only','text':'I support restoring private apps with enforceable insurance requirements.'}
                    else:
                        from evaluation.rubrics import RELEVANCE_VERSION,RELEVANCE_RUBRIC
                        rubric={'version':RELEVANCE_VERSION,'instructions':RELEVANCE_RUBRIC}
                        item={'post_id':'smoke-only','parent_text':'Insurance is needed to protect passengers.','reply_text':'Would verified passenger insurance address that concern?'}
                    prompt,orientation=make_prompt(task,item,rubric,c['seeds']['feed'])
                    request={'model':scorer['tag'],'messages':[{'role':'user','content':prompt}],'task':task,'options':config['evaluation_options']}
                    if not fake:request['format']=STANCE_SCHEMA if task=='stance' else RELEVANCE_SCHEMA
                    parser=(lambda text:parse_stance(text,orientation) if fake else parse_stance_json(text,orientation)) if task=='stance' else parse_relevance
                    call(judge,request,parser,scorer['key']+'-'+task)
        meta['complete']=True;meta['all_format_checks_passed']=all(r.get('valid') for r in records);save()
    except Exception:
        meta['complete']=False;save();raise
    return out
