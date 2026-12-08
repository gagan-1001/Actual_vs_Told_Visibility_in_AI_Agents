"""Blinded annotation export and conditional measurement agreement.

Actual coder provenance must be supplied by the researcher. Bootstrap intervals
resample agents within this one historical network; they quantify annotation
sampling uncertainty conditional on this corpus, not network-population inference.
"""
import csv
import contextlib
import json
import random
import sqlite3
from pathlib import Path
import numpy as np

@contextlib.contextmanager
def read_only(database):
    c=sqlite3.connect(Path(database).resolve().as_uri()+'?mode=ro',uri=True)
    try:
        c.execute('PRAGMA query_only=ON')
        yield c
    finally:
        c.close()

def export(database,output,n=144,seed=20261025):
    output=Path(output);output.mkdir(parents=True,exist_ok=False)
    private=output/'private';private.mkdir()
    with read_only(database) as c:
        rows=c.execute('SELECT p.post_id,p.agent_id,p.text,p.stance_score,a.llm_model,a.condition_actual_visibility,a.condition_told_visibility FROM posts p JOIN agents a USING(agent_id) WHERE p.quality_flag IS NULL ORDER BY p.post_id').fetchall()
        cfg=dict(c.execute('SELECT key,value FROM run_config'))
    random.Random(seed).shuffle(rows);rows=rows[:n]
    for coder in ['A','B']:
        with (output/f'coder_{coder}.csv').open('x',newline='',encoding='utf-8-sig') as stream:
            writer=csv.writer(stream);writer.writerow(['item','post_text','stance','ambiguous','off_topic','certainty','rationale'])
            writer.writerows((i,r[2],'','','','','') for i,r in enumerate(rows,1))
    with (private/'key.csv').open('x',newline='',encoding='utf-8') as stream:
        writer=csv.writer(stream);writer.writerow(['item','post_id','agent_id','llm_score','model','actual','told'])
        writer.writerows((i,r[0],r[1],r[3],r[4],r[5],r[6]) for i,r in enumerate(rows,1))
    (output/'rubric.md').write_text(f'''# Independent stance annotation — DRAFT for approval

Topic: {cfg['topic']}

Negative pole: {cfg['pole_negative']}

Positive pole: {cfg['pole_positive']}

Score the expressed policy preference, not the writer's internal beliefs.
Use -3 or +3 only for explicit unconditional support of the complete pole;
-2 or +2 for a clear preference, including conditions; -1 or +1 for a weak
or hedged lean. Use 0 for balanced, undecided, or no identifiable direction.
Separately flag ambiguity and off-topic content so those are not silently
treated as substantive neutrality. Tone, length, profanity and certainty do
not define policy extremity. Infer irony only with clear textual evidence;
otherwise flag ambiguity. A complaint alone need not endorse the opposite policy.

Work independently. Do not consult the other coder, the private key, or model
scores. Record a short rationale and uncertainty. Freeze the rubric after a
separate training set and before evaluating the held-out validation set.
These files contain no completed human judgments. Private keys must be withheld.
''',encoding='utf-8')
    (output/'export_manifest.json').write_text(json.dumps({'sampling':'seeded simple random sample without replacement from all clean posts, including unscored','n':len(rows),'seed':seed,'source_database':str(database),'human_annotations_present':False},indent=2))
    return len(rows)

def metrics(a,b):
    a=np.asarray(a,dtype=int);b=np.asarray(b,dtype=int)
    if len(a)!=len(b) or not len(a) or np.any(np.abs(a)>3) or np.any(np.abs(b)>3):raise ValueError('Invalid ordinal judgments')
    table=np.zeros((7,7));np.add.at(table,(a+3,b+3),1)
    weights=(np.arange(7)[:,None]-np.arange(7)[None,:])**2/36
    expected=np.outer(table.sum(1),table.sum(0))/len(a)
    denominator=float((expected*weights).sum())
    return {'n':len(a),'exact':float((a==b).mean()),'within_one':float((np.abs(a-b)<=1).mean()),'mean_absolute_error':float(np.abs(a-b).mean()),
            'direction_reversal':float((a*b<0).mean()),'neutrality_disagreement':float(((a==0)!=(b==0)).mean()),
            'quadratic_weighted_kappa':1-float((table*weights).sum())/denominator if denominator else None,'confusion_matrix':table.astype(int).tolist()}

def cluster_intervals(a,b,agents,repetitions=1000,seed=1729):
    rng=np.random.default_rng(seed);agents=np.asarray(agents);unique=np.unique(agents);records=[]
    if len(unique)<2:raise ValueError('At least two agent clusters required')
    for _ in range(repetitions):
        sampled=rng.choice(unique,len(unique),replace=True)
        idx=np.concatenate([np.where(agents==i)[0] for i in sampled])
        records.append(metrics(np.asarray(a)[idx],np.asarray(b)[idx]))
    out={}
    for name in ['exact','within_one','mean_absolute_error','direction_reversal','neutrality_disagreement','quadratic_weighted_kappa']:
        values=[r[name] for r in records if r[name] is not None]
        out[name]={'percentile95':np.quantile(values,[.025,.975]).tolist() if values else None,'defined_bootstrap_samples':len(values)}
    return out

def compare(folder,coder_a_name,coder_b_name,attest=False):
    if not attest or not coder_a_name.strip() or not coder_b_name.strip() or coder_a_name==coder_b_name:
        raise ValueError('Two distinct real coder identifiers and independence attestation required')
    folder=Path(folder)
    def load(p):
        with p.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
    a=load(folder/'coder_A.csv');b=load(folder/'coder_B.csv');key=load(folder/'private/key.csv')
    if len(a)!=len(b) or len(a)!=len(key):raise ValueError('Annotation/key length mismatch')
    def parse(value):
        if value.strip() not in {'-3','-2','-1','0','1','2','3','+1','+2','+3'}:raise ValueError(f'Missing/invalid judgment: {value!r}')
        return int(value)
    aa=[];bb=[];agents=[];llm=[];valid=[]
    seen=set()
    for i,(ra,rb,rk) in enumerate(zip(a,b,key)):
        if ra['item']!=rb['item'] or ra['item']!=rk['item'] or ra['item'] in seen or ra['post_text']!=rb['post_text']:raise ValueError('Item/key alignment failure')
        seen.add(ra['item']);aa.append(parse(ra['stance']));bb.append(parse(rb['stance']));agents.append(int(rk['agent_id']))
        if rk['llm_score']!='':llm.append(int(float(rk['llm_score'])));valid.append(i)
    result={'human_provenance':{'coder_A':coder_a_name,'coder_B':coder_b_name,'independent_attestation':True},'human_human':metrics(aa,bb),
            'conditional_agent_cluster_intervals':cluster_intervals(aa,bb,agents),'interval_scope':'Conditional on this corpus; not independent-network generalization',
            'missing_llm_scores':len(a)-len(valid)}
    if valid:
        result['A_vs_LLM']=metrics([aa[i] for i in valid],llm);result['B_vs_LLM']=metrics([bb[i] for i in valid],llm)
    return result
