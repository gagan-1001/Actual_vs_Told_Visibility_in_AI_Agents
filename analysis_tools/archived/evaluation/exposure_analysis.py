"""Descriptive exposure-to-expression slopes; never imports an inference backend."""
import math
from collections import Counter
from evaluation.frozen import FrozenRun
from evaluation.runner import results
from evaluation.panel_analysis import analyze as validate_panel


def fit(rows):
    """Agent-turn OLS with intercept. Repeated turns are NOT independent samples."""
    n=len(rows)
    if n<2:return {'n_turns':n,'status':'insufficient_data','slope':None,'intercept':None}
    x=sum(r['incoming'] for r in rows)/n;y=sum(r['outgoing'] for r in rows)/n
    ss=sum((r['incoming']-x)**2 for r in rows)
    if ss<1e-12:return {'n_turns':n,'status':'no_incoming_variation','slope':None,'intercept':None}
    b=sum((r['incoming']-x)*(r['outgoing']-y) for r in rows)/ss
    return {'n_turns':n,'n_agents':len({r['agent_id'] for r in rows}), 'status':'descriptive_only',
            'slope':b,'intercept':y-b*x,'incoming_range':[min(r['incoming'] for r in rows),max(r['incoming'] for r in rows)],
            'p_value':None,'confidence_interval':None}


def reconstruct(raw, scores):
    observations={}
    for e in raw.events:
        if e['kind']=='observation':
            key=(e['actor'],e['round_num'])
            if key in observations:raise ValueError('Duplicate observation')
            observations[key]=e['payload']['observation']
    rows=[];excluded=Counter()
    for pid,p in raw.posts.items():
        aid=p['author_id'];r=p['round_num'];obs=observations.get((aid,r))
        if obs is None:raise ValueError('Missing exact observation')
        ids=[]
        # Primary estimand: all unique peer posts physically in the prompt.
        # Own history and evidence cards are NOT peer exposure.
        for field in ('feed','thread_history','observed_memory'):
            for item in obs[field]:
                qid=item['post_id']
                if qid not in raw.posts:raise ValueError('Unknown exposure post')
                q=raw.posts[qid]
                if q['round_num']>=r:raise ValueError('Same/future-round exposure')
                if q['author_id']!=aid and qid not in ids:ids.append(qid)
        if not ids:excluded['no_peer_exposure']+=1;continue
        if pid not in scores:excluded['missing_outgoing_score']+=1;continue
        if any(i not in scores for i in ids):excluded['incomplete_exposure_scores']+=1;continue
        values=[scores[i] for i in ids];x=sum(values)/len(values);y=scores[pid]
        agent=raw.agents[aid]
        rows.append({'post_id':pid,'agent_id':aid,'round':r,'actual':agent['condition_actual_visibility'],
                     'told':agent['condition_told_visibility'],'incoming':x,'outgoing':y,'exposure_ids':ids,
                     'peer_count':len(ids),'incoming_sd':math.sqrt(sum((v-x)**2 for v in values)/len(values)),
                     'same_sign_exposure_fraction':sum((v>0)-(v<0)==(y>0)-(y<0) for v in values)/len(values)})
    return rows,dict(excluded)



def aggregate_agents(rows, rounds):
    """Complete eligible round histories only; one unweighted regression row per agent."""
    groups={}
    for row in rows:groups.setdefault(row['agent_id'],[]).append(row)
    expected=set(range(1,rounds));output=[]
    for aid,history in groups.items():
        if {r['round'] for r in history}!=expected or len(history)!=len(expected):continue
        first=history[0]
        output.append({**first,'incoming':sum(r['incoming'] for r in history)/len(history),
                       'outgoing':sum(r['outgoing'] for r in history)/len(history),
                       'eligible_rounds':sorted(expected),'agent_id':aid})
    return output


def agent_fits(rows):
    return {a+':'+t:fit([r for r in rows if r['actual']==a and r['told']==t])
            for a,t in [('LOW','LOW'),('LOW','HIGH'),('HIGH','LOW'),('HIGH','HIGH')]}


def slope_contrasts(cells):
    v={k:f['slope'] for k,f in cells.items()}
    if not all(x is not None for x in v.values()):return None
    l,h,al,ah=(v[k] for k in ['LOW:LOW','LOW:HIGH','HIGH:LOW','HIGH:HIGH'])
    return {'told_at_actual_low':h-l,'told_at_actual_high':ah-al,'actual_at_told_low':al-l,
            'actual_at_told_high':ah-h,'interaction':ah-al-h+l}


def analyze(run, scorers):
    validate_panel(run,scorers)  # Frozen source, rubric, task and writer/scorer checks.
    raw=FrozenRun(run);measurements={};missing={}
    for label,folder in scorers.items():
        _,_,items=results(folder)
        scores={i['item_key']:i['value'] for i in items if i['valid']==1 and type(i['value']) is int and -3<=i['value']<=3}
        measurements[label],missing[label]=reconstruct(raw,scores)
    common=set.intersection(*(set(r['post_id'] for r in rows) for rows in measurements.values()))
    output={}
    for label,rows in measurements.items():
        samples={}
        for name,selected in [('available_case',rows),('common_valid',[r for r in rows if r['post_id'] in common])]:
            cells={}
            for a,t in [('LOW','LOW'),('LOW','HIGH'),('HIGH','LOW'),('HIGH','HIGH')]:
                cell=[r for r in selected if r['actual']==a and r['told']==t]
                cells[a+':'+t]={'pooled':fit(cell),'by_round':{str(r):fit([v for v in cell if v['round']==r]) for r in range(raw.manifest['config']['rounds'])}}
            slopes={k:v['pooled']['slope'] for k,v in cells.items()}
            contrasts=None
            if all(v is not None for v in slopes.values()):
                l,h,al,ah=(slopes[k] for k in ['LOW:LOW','LOW:HIGH','HIGH:LOW','HIGH:HIGH'])
                contrasts={'told_at_actual_low':h-l,'told_at_actual_high':ah-al,'actual_at_told_low':al-l,'actual_at_told_high':ah-h,'interaction':ah-al-h+l}
            samples[name]={'cells':cells,'slope_contrasts':contrasts}
        output[label]={'samples':samples,'excluded':missing[label],'rows':rows}
    complete={label:aggregate_agents(rows,raw.manifest['config']['rounds']) for label,rows in measurements.items()}
    common_agents=set.intersection(*(set(r['agent_id'] for r in rows) for rows in complete.values()))
    for label,rows in complete.items():
        output[label]['agent_level']={'exposure_weighting':'mean of within-turn exposure means; mean response over the same complete eligible rounds',
          'available_case':agent_fits(rows),'common_valid':agent_fits([r for r in rows if r['agent_id'] in common_agents]),
          'available_agents':len(rows),'common_agents':len(common_agents),'assigned_agents':len(raw.agents),
          'complete_rows':rows,'status':'PRIMARY_DESCRIPTIVE; n_turns field in each fit counts agent aggregates here'}
    for data in output.values():
        primary=data['agent_level']
        primary['slope_contrasts']={sample:slope_contrasts(primary[sample]) for sample in ['common_valid','available_case']}
    checks=[];reach=Counter()
    for e in raw.events:
        if e['kind']=='audience_report':checks.append({'agent_id':e['actor'],'round':e['round_num'], 'told':raw.agents[e['actor']]['condition_told_visibility'],**e['payload']['values']})
        if e['kind']=='observation':
            obs=e['payload']['observation'];seen=set()
            for field in ('feed','thread_history','observed_memory'):
                for p in obs[field]:
                    if p['post_id'] not in seen and raw.posts[p['post_id']]['author_id']!=e['actor']:
                        reach[raw.posts[p['post_id']]['author_id']]+=1;seen.add(p['post_id'])
    raw.reverify()
    return {'analysis_version':'exposure-expression-v2-agent-aggregate','raw_content_hash':raw.content_hash,
            'status':'EXPLORATORY_DESCRIPTIVE_ONE_INTERACTING_NETWORK','exposure_rule':'unique delivered peer posts across feed, thread_history, observed_memory; complete scores only',
            'limitations':['Incoming stance is post-treatment/endogenous; slopes are not causal exposure effects.', 'No automatic polarization or echo-chamber verdict; no p-values or confidence intervals.', 'Zero includes neither-pole expression; human validation required.', 'Within-cell slope pooling is unadjusted; round-specific slopes also reported.'],
            'scorers':output,'audience_checks':checks,'realized_peer_prompt_deliveries':{str(a):reach[a] for a in raw.agents}}
