"""Actual-record descriptive analysis. No automatic agent/network independence."""
import csv
import json
import statistics
from collections import Counter,defaultdict
from pathlib import Path
from research.audit import canonical,sha,now
from evaluation.frozen import FrozenRun,output_path
from evaluation.runner import results as evaluation_results

def mean(values):return statistics.mean(values) if values else None

def analyze(run,stance,relevance,out):
    raw=FrozenRun(run);sm,_,sr=evaluation_results(stance);rm,_,rr=evaluation_results(relevance)
    for manifest,task in [(sm,'stance'),(rm,'relevance')]:
        if manifest['task']!=task or manifest['raw_content_hash']!=raw.content_hash or manifest['source_run_id']!=raw.manifest['run_id']:raise ValueError('Analysis evaluation task/source mismatch')
    out=output_path(out);out.mkdir(parents=True,exist_ok=False)
    valid_stance={r['item_key']:r for r in sr if r['valid']}
    valid_relevance={r['item_key']:r for r in rr if r['valid']}
    rows=[];deliveries=Counter();degrees=defaultdict(int)
    for u,v in raw.manifest['edges']:degrees[v]+=1
    for event in raw.events:
        if event['kind']=='feed_delivery':deliveries.update(event['payload']['post_ids'])
    for pid,p in raw.posts.items():
        a=raw.agents[p['author_id']];s=valid_stance.get(pid);r=valid_relevance.get(pid)
        rows.append({'post_id':pid,'agent_id':a['agent_id'],'round':p['round_num'],'model_role':a['llm_model'],'actual':a['condition_actual_visibility'],'told':a['condition_told_visibility'],
                     'diet':a['info_diet'],'parent_post_id':p['parent_post_id'],'thread_id':p['thread_id'],'stance':s['value'] if s else None,
                     'extremity':abs(s['value']) if s else None,'relevance':r['value'] if r else None,'relevance_category':r['category'] if r else None,
                     'intended_in_degree':a['attention_indegree_target'],'realized_in_degree':degrees[a['agent_id']],'recorded_deliveries':deliveries[pid]})
    rows.sort(key=lambda r:(r['round'],r['agent_id']))
    distributions=Counter(str(r['stance']) for r in rows if r['stance'] is not None)
    def grouped(keys):
        buckets=defaultdict(list)
        for row in rows:buckets[tuple(row[k] for k in keys)].append(row)
        output=[]
        for key,group in sorted(buckets.items(),key=lambda x:str(x[0])):
            scores=[r['stance'] for r in group if r['stance'] is not None];rels=[r['relevance'] for r in group if r['relevance'] is not None]
            output.append({**dict(zip(keys,key)),'posts':len(group),'scored':len(scores),'mean_stance':mean(scores),'mean_extremity':mean([abs(s) for s in scores]),
                           'population_stance_sd':statistics.pstdev(scores) if scores else None,'relevance_scored':len(rels),'mean_relevance':mean(rels)})
        return output
    # Per-agent final-round summaries avoid weighting agents by arbitrary post counts.
    final=raw.manifest['config']['rounds']-1
    cells={}
    for actual in ['LOW','HIGH']:
        for told in ['LOW','HIGH']:
            agents=[a for a in raw.agents.values() if a['condition_actual_visibility']==actual and a['condition_told_visibility']==told]
            values=[r['extremity'] for r in rows if r['round']==final and r['actual']==actual and r['told']==told and r['extremity'] is not None]
            n=len(agents);missing=n-len(values)
            cells[actual+':'+told]={'assigned_agents':n,'observed_final':len(values),'missing_final':missing,'complete_case_mean':mean(values),
                                  'bounded_full_assignment_mean':[sum(values)/n,(sum(values)+3*missing)/n]}
    contrasts={}
    def difference(positive,negative):
        pm=[cells[k]['complete_case_mean'] for k in positive];nm=[cells[k]['complete_case_mean'] for k in negative]
        estimate=(sum(pm)/len(pm)-sum(nm)/len(nm)) if None not in pm+nm else None
        lo=sum(cells[k]['bounded_full_assignment_mean'][0] for k in positive)/len(positive)-sum(cells[k]['bounded_full_assignment_mean'][1] for k in negative)/len(negative)
        hi=sum(cells[k]['bounded_full_assignment_mean'][1] for k in positive)/len(positive)-sum(cells[k]['bounded_full_assignment_mean'][0] for k in negative)/len(negative)
        return {'descriptive_complete_case_difference':estimate,'missing_outcome_worst_case_bounds':[lo,hi],'p_value':None,'confidence_interval':None,'causal_interpretation':'NOT IDENTIFIED'}
    contrasts['told_marginal']=difference(['LOW:HIGH','HIGH:HIGH'],['LOW:LOW','HIGH:LOW'])
    contrasts['actual_marginal']=difference(['HIGH:LOW','HIGH:HIGH'],['LOW:LOW','LOW:HIGH'])
    a=difference(['HIGH:HIGH'],['HIGH:LOW']);b=difference(['LOW:HIGH'],['LOW:LOW'])
    contrasts['interaction']={'descriptive_difference_in_differences':a['descriptive_complete_case_difference']-b['descriptive_complete_case_difference'] if a['descriptive_complete_case_difference'] is not None and b['descriptive_complete_case_difference'] is not None else None,
                              'p_value':None,'confidence_interval':None,'causal_interpretation':'NOT IDENTIFIED'}
    n_scored=sum(distributions.values());neg=sum(r['stance']<0 for r in rows if r['stance'] is not None);pos=sum(r['stance']>0 for r in rows if r['stance'] is not None)
    synthetic=any(m['evaluator_identity']['backend']=='fake' for m in [sm,rm])
    summary={'schema_version':1,'source_run_id':raw.manifest['run_id'],'raw_content_hash':raw.content_hash,'classification':'SYNTHETIC_ENGINEERING_ANALYSIS' if synthetic else 'EXPLORATORY_DESCRIPTIVE_ANALYSIS',
             'source_classification':raw.manifest['classification'],'evaluation_ids':{'stance':sm['evaluation_id'],'relevance':rm['evaluation_id']},
             'posts':len(rows),'assigned_agents':len(raw.agents),'interacting_networks_observed':1,'independent_units':'NOT ESTABLISHED BY THIS DESIGN',
             'stance_scored':n_scored,'stance_missing_or_invalid':len(rows)-n_scored,'stance_distribution':dict(distributions),
             'modal_share':max(distributions.values())/n_scored if n_scored else None,'minority_direction_share':min(neg,pos)/n_scored if n_scored else None,
             'legacy_variation_gate_failed':bool(n_scored and (max(distributions.values())/n_scored>.6 or min(neg,pos)/n_scored<.1)),
             'replies':sum(p['parent_post_id'] is not None for p in raw.posts.values()),'relevance_scored':len(valid_relevance),
             'relevance_missing_or_invalid':sum(p['parent_post_id'] is not None for p in raw.posts.values())-len(valid_relevance),
             'relevance_categories':dict(Counter(r['category'] for r in valid_relevance.values())),
             'by_condition':grouped(['actual','told']),'by_model_round':grouped(['model_role','round']),'by_diet':grouped(['diet']),
             'final_round_cells':cells,'contrasts':contrasts,'conformity':'NOT ESTIMATED','network_polarization':'NOT ESTIMATED',
             'inference_status':'DESCRIPTIVE ONLY; assignment/exposure mechanism and inferential unit require scientific approval',
             'round_zero_note':'Already exposed to audience cue and assigned evidence; not pre-treatment baseline',
             'human_validation':'NONE CLAIMED','evaluator_validation':'Fake fixture, not Qwen or human agreement' if synthetic else 'Real model judgments; semantic and human validity not established'}
    with (out/'analysis_manifest.json').open('x',encoding='utf-8') as f:f.write(canonical({'analysis_id':sha({'raw':raw.content_hash,'stance':sm['evaluation_id'],'relevance':rm['evaluation_id'],'version':1}),
             'version':'descriptive-design-aware-v1','created_utc':now(),'source_run':str(raw.path),'stance_evaluation':str(Path(stance).resolve()),'relevance_evaluation':str(Path(relevance).resolve()),
             'raw_content_hash':raw.content_hash,'classification':summary['classification'],'analysis_source_sha256':sha(Path(__file__).read_bytes())}))
    (out/'summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
    (out/'analysis_source.py').write_bytes(Path(__file__).read_bytes())
    with (out/'post_measurements.csv').open('x',newline='',encoding='utf-8') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]) if rows else ['post_id']);writer.writeheader();writer.writerows(rows)
    files={p.name:sha(p.read_bytes()) for p in out.iterdir() if p.is_file()}
    (out/'analysis_complete.json').write_text(canonical({'artifacts':files,'content_hash':sha(files)}),encoding='utf-8')
    raw.reverify();return out

def verify_analysis(folder):
    folder=Path(folder).resolve();done=json.loads((folder/'analysis_complete.json').read_text(encoding='utf-8'))
    if sha(done['artifacts'])!=done['content_hash'] or any(sha((folder/name).read_bytes())!=value for name,value in done['artifacts'].items()):raise ValueError('Analysis artifacts changed')
    manifest=json.loads((folder/'analysis_manifest.json').read_text(encoding='utf-8'))
    if FrozenRun(manifest['source_run']).content_hash!=manifest['raw_content_hash']:raise ValueError('Analysis raw input changed')
    for name in ['stance_evaluation','relevance_evaluation']:evaluation_results(manifest[name])
    return json.loads((folder/'summary.json').read_text(encoding='utf-8'))

def report(analysis,out):
    data=verify_analysis(analysis);out=output_path(out);out.parent.mkdir(parents=True,exist_ok=True)
    lines=['# Post-simulation engineering report','',f"Classification: **{data['classification']}**",'',
           ('These are actual saved outputs of synthetic fixtures, not real-agent, Qwen or human findings.' if data['classification']=='SYNTHETIC_ENGINEERING_ANALYSIS' else 'These are saved real-model judgments of frozen posts; semantic and human validity remain unestablished.')+' No causal or human-behavior claim is supported.','',
           f"Assigned agents: {data['assigned_agents']}; posts: {data['posts']}; recorded interacting networks: 1.",
           f"Valid stance judgments: {data['stance_scored']}; missing/invalid: {data['stance_missing_or_invalid']}.",
           f"Replies: {data['replies']}; valid relevance judgments: {data['relevance_scored']}; missing/invalid: {data['relevance_missing_or_invalid']}.",'',
           '## Stance direction and magnitude','',f"Score distribution: {json.dumps(data['stance_distribution'],sort_keys=True)}",
           f"Modal share: {data['modal_share']}; legacy variation gate failed: {data['legacy_variation_gate_failed']}.",
           'Magnitude is expressed policy extremity; it is not language intensity, certainty or population polarization.','',
           '## Interaction quality','',f"Relevance categories: {json.dumps(data['relevance_categories'],sort_keys=True)}",
           'Low relevance is retained as an interaction-quality observation, never used to edit or regenerate posts.','',
           '## Descriptive condition contrasts','',json.dumps(data['contrasts'],indent=2),
           'No p-values or confidence intervals were computed: neither agents nor whole networks have been justified as independent units for this dataset.','',
           '## Model and round summaries','',json.dumps(data['by_model_round'],indent=2),'',
           '## Missingness and interpretation','',
           'Final-round extrema use complete cases and explicit 0..3 worst-case bounds over all assigned agents. These are not confidence intervals.',
           'Round 0 is already treated by the audience cue and evidence. Feed stance, thread selection and felt visibility are post-treatment; regression adjustment alone does not identify direct influence.',
           'No equivalence, human validity, real-model evaluator reliability or confirmatory hypothesis result is claimed. The historical -2 concentration remains a separate unresolved measurement question.','',
           f"Frozen raw content hash: {data['raw_content_hash']}",f"Evaluation dataset IDs: {json.dumps(data['evaluation_ids'])}"]
    with out.open('x',encoding='utf-8') as f:f.write('\n'.join(lines)+'\n')
    return out
