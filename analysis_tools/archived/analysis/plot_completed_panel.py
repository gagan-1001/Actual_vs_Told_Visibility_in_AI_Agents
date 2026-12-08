"""Read-only completed-run analysis; separate scorer beta and exportable figures."""
import argparse
import csv
import json
import math
import sys
from collections import Counter
from datetime import datetime,timezone
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from research.audit import canonical,sha
from research.project import status
from evaluation.frozen import FrozenRun,output_path
from evaluation.runner import results
from evaluation.storage import connect
from evaluation.panel_analysis import analyze
from evaluation.panel_validation import agreement

COLORS={'qwen3':'#2166ac','deepseek':'#d6604d'}
LABELS={'qwen3':'Qwen3','deepseek':'DeepSeek'}
TERMS=['intercept','actual_high','told_high','interaction']
CELLS=[('LOW','LOW'),('HIGH','LOW'),('LOW','HIGH'),('HIGH','HIGH')]

def fit_beta(rows):
    if not rows:return None
    x=np.array([[1,int(r['actual']=='HIGH'),int(r['told']=='HIGH'),int(r['actual']=='HIGH')*int(r['told']=='HIGH')] for r in rows],dtype=float)
    if np.linalg.matrix_rank(x)<4:return None
    y=np.array([r['extremity'] for r in rows],dtype=float)
    if not np.isfinite(y).all() or np.any(y<0) or np.any(y>3):raise ValueError('Invalid extremity')
    return dict(zip(TERMS,map(float,np.linalg.lstsq(x,y,rcond=None)[0])))

def bounded_beta(rows,agents):
    """Outcome bounds over all assigned agents; not inferential intervals."""
    bounds=[]
    for actual,told in CELLS:
        n=sum(a['condition_actual_visibility']==actual and a['condition_told_visibility']==told for a in agents.values())
        observed=[r['extremity'] for r in rows if r['actual']==actual and r['told']==told]
        if n==0 or len(observed)>n:raise ValueError('Invalid assignment/cell count')
        bounds.append((sum(observed)/n,(sum(observed)+3*(n-len(observed)))/n))
    weights=[[1,0,0,0],[-1,1,0,0],[-1,0,1,0],[1,-1,-1,1]]
    return {term:[sum(w*(lo if w>=0 else hi) for w,(lo,hi) in zip(ws,bounds)),sum(w*(hi if w>=0 else lo) for w,(lo,hi) in zip(ws,bounds))] for term,ws in zip(TERMS,weights)}

def write_csv(file,rows):
    if not rows:raise ValueError('No rows to export')
    with file.open('x',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

def source_hashes(project):
    files=[project/'project_manifest.json',project/'project_complete.json',project/'panel_results.json',project/'report.html',project/'raw/sandbox.db',project/'raw/completion.json']
    for s in ['qwen3','deepseek']:
        for task in ['stance','relevance']:
            files.extend(project/(s+'-'+task)/name for name in ['evaluation.db','evaluation_complete.json','evaluation_manifest.json'])
    return {str(p):sha(p.read_bytes()) for p in files}

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--project',default=str(ROOT/'runs/chandigarh-panel-01'))
    parser.add_argument('--out',required=True)
    args=parser.parse_args();project=Path(args.project).resolve()
    if not status(project,strict=True)['complete']:raise ValueError('Completed verified project required')
    before=source_hashes(project);raw=FrozenRun(project/'raw');scorers=['qwen3','deepseek']
    panel=analyze(project/'raw',{s:project/(s+'-stance') for s in scorers})
    stored=json.loads((project/'panel_results.json').read_text(encoding='utf-8'))
    allrows=[];judgments={};relevance={};invalid=[];models={m['key']:m['tag'] for m in raw.manifest['config']['models']}
    for s in scorers:
        _,_,data=results(project/(s+'-stance'));judgments[s]={r['item_key']:r for r in data}
        _,_,rr=results(project/(s+'-relevance'));relevance[s]={r['item_key']:r for r in rr}
        for pid,p in sorted(raw.posts.items()):
            a=raw.agents[p['author_id']];j=judgments[s][pid]
            row={'scorer':s,'post_id':pid,'agent_id':p['author_id'],'round':p['round_num']+1,'writer':models[a['llm_model']],
                 'actual':a['condition_actual_visibility'],'told':a['condition_told_visibility'],'diet':a['info_diet'],
                 'valid':j['valid'],'stance':j['value'] if j['valid'] else None,'extremity':abs(j['value']) if j['valid'] else None,
                 'parent_post_id':p['parent_post_id'],'validation_flags':j['validation_flags']}
            allrows.append(row)
            if not j['valid']:
                with connect(project/(s+'-stance')/'evaluation.db',True) as c:
                    response=json.loads(c.execute('SELECT raw_response FROM calls WHERE call_id=?',(j['call_id'],)).fetchone()[0])
                invalid.append({**row,'post_text':p['text'],'scorer_final_response':response.get('message',{}).get('content','')})
    final_round=raw.manifest['config']['rounds'];coefficients=[];bounds={};cells=[]
    for s in scorers:
        available=[r for r in allrows if r['scorer']==s and r['round']==final_round and r['valid']]
        bounds[s]=bounded_beta(available,raw.agents)
        for sample in ['common_valid','available_case']:
            expected=panel['scorers'][s][sample];ids=set(expected['agent_ids']);selected=[r for r in available if r['agent_id'] in ids]
            actual=fit_beta(selected)
            if actual is None or any(not math.isclose(actual[t],expected['beta'][t],abs_tol=1e-12) for t in TERMS):raise ValueError('Independent OLS check failed')
            if expected!=stored['scorers'][s][sample]:raise ValueError('Recomputed beta differs from saved project')
            for term in TERMS:coefficients.append({'scorer':s,'sample':sample,'outcome':'final expressed extremity |stance|','term':term,'beta':actual[term],'n':len(selected),'standard_error':None,'p_value':None,'ci95':None})
            for a,t in CELLS:
                group=[r['extremity'] for r in selected if r['actual']==a and r['told']==t]
                cells.append({'scorer':s,'sample':sample,'actual':a,'told':t,'n':len(group),'mean_extremity':sum(group)/len(group) if group else None})
    ids=sorted(raw.posts);left=[judgments['qwen3'][p]['value'] if judgments['qwen3'][p]['valid'] else None for p in ids];right=[judgments['deepseek'][p]['value'] if judgments['deepseek'][p]['valid'] else None for p in ids]
    concordance=agreement(left,right,list(range(-3,4)))
    valid_allround={s:{r['agent_id'] for r in allrows if r['scorer']==s and r['valid'] and sum(x['scorer']==s and x['agent_id']==r['agent_id'] and x['valid'] for x in allrows)==final_round} for s in scorers}
    fixed_cohort=set.intersection(*valid_allround.values())
    summary={'project_id':stored['project_id'],'raw_content_hash':raw.content_hash,'classification':'EXPLORATORY_DESCRIPTIVE_ANALYSIS',
             'beta_definition':'OLS final |stance| = intercept + actual_HIGH + told_HIGH + actual_HIGH*told_HIGH; conditional main effects at the other factor LOW',
             'coefficients':coefficients,'final_cell_means':cells,'assigned_outcome_beta_bounds':bounds,'agreement_all_rounds':concordance,
             'fixed_complete_trajectory_cohort':sorted(fixed_cohort),'independent_OLS_and_saved_beta_checks':'PASS','inference':'One interacting network; no inferential SE, CI or p-values; judges are repeated measurements, not replication',
             'stance_validity':{s:{'total':len(judgments[s]),'valid':sum(r['valid'] for r in judgments[s].values()),'final_valid':panel['scorers'][s]['missingness']['available']} for s in scorers},
             'relevance':{s:{'total':len(relevance[s]),'valid':sum(r['valid'] for r in relevance[s].values()),'mean':float(np.mean([r['value'] for r in relevance[s].values() if r['valid']]))} for s in scorers}}
    out=output_path(args.out);out.mkdir(parents=True,exist_ok=False)
    write_csv(out/'beta_coefficients.csv',coefficients);write_csv(out/'final_cell_means.csv',cells);write_csv(out/'post_measurements.csv',allrows)
    if invalid:write_csv(out/'invalid_stance_judgments.csv',invalid)
    (out/'summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
    plt.rcParams.update({'font.size':11,'axes.spines.top':False,'axes.spines.right':False,'svg.fonttype':'none','figure.facecolor':'white'})
    figures=[]
    def save(fig,name):
        fig.text(.5,.012,'One interacting network | Descriptive only | No inferential error bars',ha='center',fontsize=9,color='#555555')
        fig.tight_layout(rect=[0,.04,1,.96]);fig.savefig(out/(name+'.png'),dpi=200);fig.savefig(out/(name+'.svg'));plt.close(fig);figures.append(name)
    def beta_plot(ax,sensitivity=False):
        terms=TERMS[1:];positions=np.arange(3)
        for n,s in enumerate(scorers):
            fit=panel['scorers'][s]['common_valid'];values=[fit['beta'][t] for t in terms]
            ax.scatter(values,positions+(n-.5)*.18,color=COLORS[s],s=70,label=LABELS[s]+f" (common n={fit['n']})")
            for x,y in zip(values,positions+(n-.5)*.18):ax.annotate(f'{x:+.3f}',(x,y),xytext=(7,0),textcoords='offset points',va='center',fontsize=9)
            if sensitivity:
                other=panel['scorers'][s]['available_case'];ax.scatter([other['beta'][t] for t in terms],positions+(n-.5)*.18,facecolors='none',edgecolors=COLORS[s],s=100,label=LABELS[s]+f" (available n={other['n']})")
        ax.axvline(0,color='#777777',lw=1);ax.set_yticks(positions,['Actual HIGH (told LOW)','Told HIGH (actual LOW)','Actual × told interaction']);ax.invert_yaxis();ax.set_xlabel('β in expressed-extremity points (outcome 0–3)');ax.legend(fontsize=8);ax.margins(x=.25)
    fig,ax=plt.subplots(figsize=(10,4.5));beta_plot(ax);ax.set_title('Final-round β: identical common-valid agent sample');save(fig,'01_beta_common_sample')
    fig,ax=plt.subplots(figsize=(10,4.5));beta_plot(ax,True);ax.set_title('Scorer-specific β: filled = common sample; hollow = available cases');save(fig,'02_beta_missingness_sensitivity')
    fig,ax=plt.subplots(figsize=(10,5));x=np.arange(4)
    for i,s in enumerate(scorers):
        group=[r for r in cells if r['scorer']==s and r['sample']=='common_valid'];bars=ax.bar(x+(i-.5)*.34,[r['mean_extremity'] for r in group],width=.34,color=COLORS[s],label=LABELS[s])
        for b,r in zip(bars,group):ax.text(b.get_x()+b.get_width()/2,b.get_height()+.05,f"{r['mean_extremity']:.2f}\nn={r['n']}",ha='center',fontsize=9)
    ax.set_xticks(x,['Actual LOW\nTold LOW','Actual HIGH\nTold LOW','Actual LOW\nTold HIGH','Actual HIGH\nTold HIGH']);ax.set_ylim(0,3);ax.set_ylabel('Mean final |stance|');ax.set_title('Final treatment-cell means on the same 36 agents');ax.legend();save(fig,'03_final_cell_means')
    fig,axes=plt.subplots(2,final_round,figsize=(14,7),sharex=True,sharey=True,squeeze=False)
    for i,s in enumerate(scorers):
        for r in range(1,final_round+1):
            group=[x for x in allrows if x['scorer']==s and x['round']==r];counts=Counter(x['stance'] for x in group if x['valid']);ax=axes[i,r-1];ax.bar(range(-3,4),[counts[v] for v in range(-3,4)],color=COLORS[s]);ax.set_xticks(range(-3,4));ax.set_title(f"{LABELS[s]} · round {r}\nvalid {sum(counts.values())}/{len(group)}");ax.set_xlabel('Signed stance');ax.set_ylabel('Posts')
    fig.suptitle('Stance distributions: negative = lift; positive = maintain; missing excluded');save(fig,'04_stance_distributions')
    fig,ax=plt.subplots(figsize=(8,5));x=np.arange(final_round)
    for i,s in enumerate(scorers):
        counts=[sum(not r['valid'] for r in allrows if r['scorer']==s and r['round']==rd) for rd in range(1,final_round+1)]
        bars=ax.bar(x+(i-.5)*.32,counts,width=.32,color=COLORS[s],label=LABELS[s]);ax.bar_label(bars,padding=3)
    ax.set_xticks(x,[f'Round {r}' for r in range(1,final_round+1)]);ax.set_ylim(0,max(15,ax.get_ylim()[1]+2));ax.set_ylabel('Invalid/missing stance judgments (48 posts per round)');ax.set_title('Scorer failures are retained as missing, never imputed as neutral');ax.legend();save(fig,'05_stance_missingness')
    fig,ax=plt.subplots(figsize=(7.5,6));matrix=np.array(concordance['confusion_rows_left_columns_right']);im=ax.imshow(matrix,cmap='Blues');fig.colorbar(im,ax=ax,label='Paired posts')
    for i in range(7):
        for j in range(7):ax.text(j,i,str(matrix[i,j]),ha='center',va='center',color='white' if matrix[i,j]>matrix.max()/2 else 'black')
    ax.set_xticks(range(7),range(-3,4));ax.set_yticks(range(7),range(-3,4));ax.set_xlabel('DeepSeek signed score');ax.set_ylabel('Qwen3 signed score');ax.set_title(f"Paired valid posts, all rounds (n={concordance['n_complete']})\nExact agreement {concordance['exact_agreement']:.1%}; weighted κ={concordance['quadratic_weighted_kappa']:.3f}");save(fig,'06_scorer_agreement')
    fig,ax=plt.subplots(figsize=(9,5));x=np.arange(4)
    for i,s in enumerate(scorers):
        counts=Counter(r['value'] for r in relevance[s].values() if r['valid']);bars=ax.bar(x+(i-.5)*.34,[counts[v] for v in x],width=.34,color=COLORS[s],label=LABELS[s]+f" (mean {summary['relevance'][s]['mean']:.2f})");ax.bar_label(bars,padding=3)
    ax.set_xticks(x,['0: unrelated','1: same topic,\nignores argument','2: partial\nengagement','3: direct\nengagement']);ax.set_ylabel('Replies');ax.set_title('Parent–reply relevance: identical 93 replies, separately judged');ax.legend();save(fig,'07_reply_relevance')
    fig,axes=plt.subplots(1,2,figsize=(12,4.5));trajectory=[]
    for s in scorers:
        for field,ax in zip(['stance','extremity'],axes):
            values=[]
            for rd in range(1,final_round+1):
                group=[r[field] for r in allrows if r['scorer']==s and r['round']==rd and r['agent_id'] in fixed_cohort]
                values.append(float(np.mean(group)) if group else np.nan)
                trajectory.append({'scorer':s,'round':rd,'measure':field,'n':len(group),'mean':values[-1] if group else None})
            ax.plot(range(1,final_round+1),values,'o-',color=COLORS[s],label=LABELS[s]);ax.set_xticks(range(1,final_round+1));ax.set_xlabel('Simulation round');ax.set_ylabel('Mean '+field);ax.legend()
        axes[0].set_ylim(-3,3);axes[1].set_ylim(0,3)
    fig.suptitle(f'Fixed fully observed cohort across both scorers and all rounds (n={len(fixed_cohort)})\nRound 1 is already treated; trajectories do not isolate a visibility effect');save(fig,'08_fixed_cohort_trajectory');write_csv(out/'fixed_cohort_trajectory.csv',trajectory)
    text=['# Scorer-specific beta and figures','',f"Source project: `{project}`",f"Frozen raw hash: `{raw.content_hash}`",'',
          '**Exploratory descriptive analysis of one interacting network. No causal inference, p-values or inferential confidence intervals.**','',
          'Outcome: final-round expressed policy extremity, absolute stance (0–3). Main effects are conditional at the other visibility factor LOW. An interaction is a difference in differences. These are not standardized coefficients or measurements of private belief.','',
          '| Scorer | Sample | N | Intercept | Actual HIGH | Told HIGH | Interaction |','|---|---|---:|---:|---:|---:|---:|']
    for s in scorers:
        for sample in ['common_valid','available_case']:
            f=panel['scorers'][s][sample];b=f['beta'];text.append(f"| {LABELS[s]} | {sample} | {f['n']} | {b['intercept']:.3f} | {b['actual_high']:+.3f} | {b['told_high']:+.3f} | {b['interaction']:+.3f} |")
    text+=['','Both scorers use the identical 36 final-round agents for the main comparison. Qwen has all 48 valid final scores; restricting it to 36 is a comparison choice, not 12 Qwen failures. DeepSeek has 12 missing final judgments. Missingness is not assumed random.','',
           'The actual-visibility conditional coefficient and interaction have opposite signs across scorers. This is measurement sensitivity, not evidence that either sign is the true causal effect. Conditional effects at LOW must not be read as marginal effects across both levels.','',
           f"Across all rounds: Qwen valid {summary['stance_validity']['qwen3']['valid']}/144; DeepSeek valid {summary['stance_validity']['deepseek']['valid']}/144. Paired valid posts: {concordance['n_complete']}; exact signed-score agreement {concordance['exact_agreement']:.1%}; sign agreement {concordance['sign_agreement']:.1%}; ordinal weighted kappa {concordance['quadratic_weighted_kappa']:.3f}. These repeated-post agreement summaries have no independent-post CI and do not establish human validity.",'',
           'Worst-case coefficient bounds over all assigned agents are in summary.json. These assume only the 0–3 outcome bounds; they are missing-outcome bounds, not sampling confidence intervals. Invalid raw final answers and original posts are exported for review without exposing private reasoning.','',
           'Independent NumPy OLS recomputation matches the saturated-cell calculation and all saved beta values to numerical tolerance. Source artifacts are verified and hashed before/after this analysis. No model generation or source-run write occurred.','']
    for name in figures:text += [f'## {name.replace("_"," ")}',f'![{name}]({name}.png)','']
    (out/'REPORT.md').write_text('\n'.join(text),encoding='utf-8')
    (out/'analysis_source.py').write_bytes(Path(__file__).read_bytes())
    if before!=source_hashes(project):raise ValueError('Source project changed during analysis')
    status(project,strict=True)
    manifest={'created_utc':datetime.now(timezone.utc).isoformat(),'source_project':str(project),'input_hashes':before,'inputs_unchanged':True,'source_code_sha256':sha(Path(__file__).read_bytes()),'numpy':np.__version__,'matplotlib':matplotlib.__version__,'classification':'EXPLORATORY_DESCRIPTIVE_ANALYSIS','artifacts':{p.name:sha(p.read_bytes()) for p in out.iterdir() if p.is_file()}}
    (out/'analysis_manifest.json').write_text(canonical(manifest),encoding='utf-8')
    print(json.dumps({'output':str(out),'figures':len(figures),'common_final_n':panel['scorers']['qwen3']['common_valid']['n'],'trajectory_n':len(fixed_cohort),'agreement':concordance,'inputs_unchanged':True},indent=2))

if __name__=='__main__':main()
