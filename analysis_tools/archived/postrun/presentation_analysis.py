import json, sqlite3, html, zipfile
from pathlib import Path
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

root=Path.cwd()
src=root/'analysis/css500x5-01'
run=root/'runs/css500x5-01'
out=src/'presentation_analysis'
out.mkdir(exist_ok=False)
raw=sqlite3.connect((run/'raw/sandbox.db').as_uri()+'?mode=ro',uri=True)
db=sqlite3.connect((src/'responses.sqlite').as_uri()+'?mode=ro',uri=True)
assert db.execute('PRAGMA integrity_check').fetchone()==('ok',)
assert raw.execute('PRAGMA quick_check').fetchone()==('ok',)
posts=pd.read_sql_query('SELECT * FROM responses',db)
feeds=pd.read_sql_query('SELECT * FROM incoming_details ORDER BY post_id,feed_position',db)
edges=pd.read_sql_query('SELECT * FROM edges',raw)
parents=pd.read_sql_query('SELECT post_id,parent_post_id FROM posts',raw)
posts=posts.merge(parents,how='left',on='post_id',validate='one_to_one')
posts['absolute_stance']=posts.stance_score.abs()
posts['cell']=posts.actual_visibility.str[0]+posts.told_visibility.str[0]
posts['feed_sd']=feeds.groupby('post_id').incoming_stance.std(ddof=0).reindex(posts.post_id).to_numpy()
posts['in_degree']=posts.agent_id.map(edges.followed_author_id.value_counts()).fillna(0).astype(int)
posts['out_degree']=posts.agent_id.map(edges.reader_agent_id.value_counts()).fillna(0).astype(int)
agents=pd.read_sql_query('SELECT agent_id,information_diet FROM agents',raw)
posts=posts.merge(agents,on='agent_id',validate='many_to_one')
def save(frame,name):
    frame.to_csv(out/(name+'.csv'),index=False)
def summary(group):
    y=group.stance_score
    return dict(posts=len(y),scored=y.count(),mean_signed=y.mean(),mean_absolute=y.abs().mean(),
                var_signed=y.var(),var_absolute=y.abs().var(),sd_signed=y.std(),sd_absolute=y.abs().std())
save(posts,'post_stance');save(feeds,'delivered_feeds');save(edges,'graph_edges')
save(pd.DataFrame([{'round':r,**summary(g)} for r,g in posts.groupby('round_number')]+[{'round':'ALL',**summary(posts)}]),'stance_summary')
save(pd.DataFrame([{'round':r,'cell':c,**summary(g)} for (r,c),g in posts.groupby(['round_number','cell'])]),'stance_by_cell')
save(pd.DataFrame([{'cell':c,**summary(g)} for c,g in posts.groupby('cell')]),'stance_all_rounds_by_cell')
scores=posts.dropna(subset=['outgoing_stance','previous_incoming_stance']).copy()
scores['actual_high']=(scores.actual_visibility=='HIGH').astype(int)
scores['told_high']=(scores.told_visibility=='HIGH').astype(int)

def fit_table(group,formula,label,round_num,cell='ALL'):
    model=smf.ols(formula,group)
    if len(group)<=model.exog.shape[1] or np.linalg.matrix_rank(model.exog)<model.exog.shape[1]:
        raise ValueError(f'Insufficient rank: {label}, {round_num}, {cell}')
    fit=model.fit(cov_type='cluster',cov_kwds={'groups':group.pair_id},use_t=True)
    interval=fit.conf_int()
    return [dict(model=label,round=round_num,cell=cell,term=term,n=len(group),pairs=group.pair_id.nunique(),
        estimate=fit.params[term],se=fit.bse[term],coefficient_variance=fit.bse[term]**2,
        t_zero=fit.tvalues[term],p_zero=fit.pvalues[term],ci_low=interval.loc[term,0],ci_high=interval.loc[term,1],
        r2=fit.rsquared,adjusted_r2=fit.rsquared_adj,residual_variance=fit.mse_resid,
        rmse=np.sqrt(np.mean(fit.resid**2)),incoming_variance=group.previous_incoming_stance.var(),
        outgoing_variance=group.outgoing_stance.var()) for term in fit.params.index]
reg=[]
for (r,c),g in scores.groupby(['round_number','cell']):
    reg+=fit_table(g,'outgoing_stance ~ previous_incoming_stance','cell OLS',r,c)
pooled_formula='outgoing_stance ~ previous_incoming_stance'
for r,g in scores.groupby('round_number'):
    reg+=fit_table(g,pooled_formula,'pooled OLS',r)
    reg+=fit_table(g,pooled_formula+'*actual_high*told_high','factorial OLS',r)
    reg+=fit_table(g,pooled_formula+' + actual_high*told_high + feed_sd + in_degree + C(model_name) + C(information_diet)',
                   'exploratory adjusted OLS',r)
reg+=fit_table(scores,pooled_formula+' + C(round_number)','pooled turns with round intercepts','ALL')
save(pd.DataFrame(reg),'regression_coefficients')
for name in ['round_statistics','paired_by_round','slope_contrasts_by_round']:
    (out/(name+'.csv')).write_bytes((src/(name+'.csv')).read_bytes())
c=pd.read_csv(src/'round_statistics.csv').dropna(subset=['beta'])
c['cell']=c.actual.str[0]+c.told.str[0]
drift=c.groupby('round_number').beta.agg(['mean','std','min','max']).reset_index()
drift['mean_absolute_beta']=c.groupby('round_number').beta.apply(lambda s:s.abs().mean()).to_numpy()
drift['range']=drift['max']-drift['min']
save(drift,'beta_dispersion')
# Pick the smallest ID with every response and all five feed slots in every interaction.
eligible=posts.groupby('agent_id').filter(lambda g: len(g)==5 and g.scored_peer_count.tolist().count(5)==4 and g.stance_score.notna().all())
agent=int(eligible.agent_id.min())
example=posts[posts.agent_id==agent].sort_values('round_number')
example_feeds=feeds[feeds.post_id.isin(example.post_id)].merge(example[['post_id','round_number']],on='post_id')
save(example,'example_responses');save(example_feeds,'example_feeds')
manifest=json.loads((run/'raw/initial_manifest.json').read_text(encoding='utf-8'))
profile=next(a for a in manifest['agents'] if a['agent_id']==agent)
observations=pd.read_sql_query('SELECT * FROM observations WHERE agent_id=? ORDER BY round_index',raw,params=(agent,))
with (out/'example_exact_prompts.txt').open('w',encoding='utf-8') as stream:
    for r in observations.itertuples():
        stream.write(f'ROUND {r.round_index}\nSHA-256 {r.prompt_sha256}\n{r.exact_prompt}\n\n')
def esc(x):return html.escape(str(x))
body=[f'<h1>Agent {agent}: baseline to round 4</h1>',
      f'<p>Writer {esc(example.iloc[0].model_name)}. Cell {esc(example.iloc[0].cell)}. Matched partner {profile["matched_partner_id"]}. Planned source order {esc(profile["planned_feed_authors"])}.</p>',
      '<p>The seeded design selects five distinct followees per matched pair before text generation. Each interaction uses accepted posts from those authors in the immediately preceding round, in the saved order. Missing posts leave gaps and the prompt budget can trim whole posts from the end. Stance scores are assigned after generation and play no part in feed selection. Evidence cards and persona are separate from peer exposure.</p>']
for row in example.itertuples():
    delivered=example_feeds[example_feeds.post_id==row.post_id]
    obs=json.loads(observations[observations.round_index==row.round_number].iloc[0].observation_json)
    body.append(f'<h2>Round {row.round_number}: {esc(row.post_id)}</h2><p>{esc(obs["audience_cue"])}</p>')
    body.append(f'<p>{len(delivered)} delivered post(s). Mean incoming stance {esc(row.previous_incoming_stance if len(delivered) else "undefined")}. Outgoing signed {row.stance_score}, absolute {row.absolute_stance}. Reply parent {esc(row.parent_post_id or "none")}.</p>')
    for feed in delivered.itertuples():
        body.append(f'<details open><summary>Slot {feed.feed_position} · Agent {feed.incoming_agent_id} · {esc(feed.incoming_post_id)} · stance {feed.incoming_stance}</summary><p>{esc(feed.incoming_text)}</p></details>')
    body.append(f'<h3>Generated response</h3><blockquote>{esc(row.response_text)}</blockquote>')
(out/'agent_workflow.html').write_text('<meta charset="utf-8"><style>body{font:17px/1.5 system-ui;max-width:1000px;margin:2em auto}details{padding:.4em;background:#eef3f8;margin:.3em}blockquote{border-left:4px solid #345;padding-left:1em}</style>'+''.join(body),encoding='utf-8')
reply=posts[posts.parent_post_id.notna()][['post_id','agent_id','round_number','parent_post_id']].merge(
    posts[['post_id','agent_id']].rename(columns={'post_id':'parent_post_id','agent_id':'parent_agent_id'}),on='parent_post_id',validate='many_to_one')
save(reply,'reply_edges')
# A compact explorer keeps the full planned graph distinct from realized exposure and reply.
exposure=feeds[['incoming_agent_id','incoming_post_id','post_id']].merge(posts[['post_id','agent_id','round_number']],on='post_id')
export=dict(agents=sorted(posts.agent_id.unique().tolist()), graph=edges.values.tolist(),
            feed=exposure[['agent_id','incoming_agent_id','round_number','post_id','incoming_post_id']].values.tolist(),
            replies=reply[['agent_id','parent_agent_id','round_number','post_id','parent_post_id']].values.tolist())
page='''<!doctype html><meta charset="utf-8"><title>Interaction explorer</title>
<style>body{font:17px system-ui;max-width:1050px;margin:2em auto}svg{width:100%;max-height:450px}line{stroke:#7a8f9c;stroke-width:1}text{font:12px sans-serif}table{border-collapse:collapse}td,th{padding:5px 12px;border-bottom:1px solid #ddd}</style>
<h1>Agent interaction explorer</h1><label>Agent <select id="agent"></select></label>
<label>Round <select id="round"><option>0</option><option>1</option><option>2</option><option>3</option><option>4</option></select></label>
<label>Layer <select id="layer"><option value="feed">Delivered feeds</option><option value="replies">Replies</option><option value="graph">Fixed follows</option></select></label>
<p>Left: authors this agent reads or replies to. Right: agents that read or reply to this agent. Lines show the selected connection type.</p>
<svg id="map" viewBox="0 0 860 420" aria-label="Selected agent and its neighbors"></svg><div id="rows"></div>
<script>const d=DATA;const a=document.querySelector('#agent'),r=document.querySelector('#round'),l=document.querySelector('#layer');
a.innerHTML=d.agents.map(i=>'<option>'+i+'</option>').join('');a.value='FOCAL';r.value='1';
function draw(){ const i=+a.value,k=+r.value,m=l.value;
const x=d[m].filter(z=>(z[0]===i||z[1]===i)&&(m==='graph'||z[2]===k));
let g='<circle cx="430" cy="210" r="25" fill="#dce8fc"/><text x="430" y="214" text-anchor="middle">'+i+'</text>';
for(const left of [true,false]) {const n=[...new Set(x.filter(z=>z[left?0:1]===i).map(z=>z[left?1:0]))].sort((a,b)=>a-b);
n.forEach((j,t)=>{const u=left?165:695,y=20+380*(t+1)/(n.length+1);g+='<line x1="'+(left?405:455)+'" y1="210" x2="'+u+'" y2="'+y+'"/><text x="'+(left?u-8:u+8)+'" y="'+(y+4)+'" text-anchor="'+(left?'end':'start')+'">'+j+'</text>';});}
document.querySelector('#map').innerHTML=g;
document.querySelector('#rows').innerHTML='<p>'+x.length+' connections</p><table><tr><th>Reader / replier</th><th>Source author</th><th>Response</th><th>Source post</th></tr>'+x.map(z=>'<tr><td>'+z[0]+'</td><td>'+z[1]+'</td><td>'+(z[3]||'')+'</td><td>'+(z[4]||'')+'</td></tr>').join('')+'</table>';}
for(const e of [a,r,l])e.onchange=draw;draw();</script>'''
(out/'interaction_explorer.html').write_text(page.replace('=DATA;','='+json.dumps(export,separators=(',',':'))+';').replace('FOCAL',str(agent)),encoding='utf-8')
print('Posts',len(posts),'valid',posts.stance_score.count(),'feeds',len(feeds),'replies',len(reply),'example',agent)
print(pd.read_csv(out/'stance_summary.csv').round(4).to_string(index=False))
print(c.pivot(index='cell',columns='round_number',values='beta').round(3))
print(drift.round(3).to_string(index=False))
print(pd.read_csv(out/'paired_by_round.csv').query("round_number==1").round(4).to_string(index=False))
