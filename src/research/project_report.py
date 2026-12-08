"""Offline researcher report; escaped saved text, no external scripts or services."""
import html
import json
from pathlib import Path
from sandbox.events import Store

def render(folder,result):
    folder=Path(folder);events=Store(folder/'raw/sandbox.db').events();m=next(e['payload'] for e in events if e['kind']=='manifest')
    tags={x['key']:x['tag'] for x in m['config']['models']};agents={a['agent_id']:a for a in m['agents']}
    esc=lambda x:html.escape(str(x),quote=True)
    beta=[]
    for scorer,data in result['scorers'].items():
        for sample in ['common_valid','available_case']:
            fit=data[sample]
            beta.append('<tr>'+''.join('<td>'+esc(v)+'</td>' for v in [scorer,sample,fit['n'],fit['status'],json.dumps(fit['beta'],sort_keys=True),data['missingness']['missing']])+'</tr>')
    posts=[]
    for e in events:
        if e['kind']!='post_created':continue
        p=e['payload'];a=agents[p['author_id']]
        feed=next((f['payload'] for f in events if f['kind']=='feed_delivery' and f['actor']==p['author_id'] and f['round_num']==p['round_num']),{})
        heading=f"Round {p['round_num']} | @u{p['author_id']} | {tags[a['llm_model']]} | actual {a['condition_actual_visibility']} | told {a['condition_told_visibility']}"
        posts.append('<article><h3>'+esc(heading)+'</h3><p>'+esc(p['text'])+'</p><details><summary>Thread and observed exposure</summary><pre>'+esc(json.dumps({'post':p,'delivered_post_ids':feed.get('post_ids',[]),'persona':a['persona_text']},indent=2))+'</pre></details></article>')
    exposure=''
    if 'exposure_expression' in result:
        rows=[]
        for label,data in result['exposure_expression']['scorers'].items():
            for cell,estimate in data['agent_level']['common_valid'].items():
                f=estimate
                rows.append('<tr>'+''.join('<td>'+esc(v)+'</td>' for v in [label,cell,f['n_turns'],f['status'],f['slope'],f['intercept']])+'</tr>')
        exposure='<section><h2>Incoming-to-outgoing stance slopes (primary exploratory analysis)</h2><p>Unique delivered peer posts; complete exposure scores; common valid turns. One aggregate per agent with complete eligible rounds; agents still interact. No causal exposure effects or automatic polarization/echo-chamber conclusions. Round-specific fits, exclusions, manipulation checks and realized delivery counts are in panel_results.json under exposure_expression.</p><table><tr><th>Scorer</th><th>Actual:Told</th><th>Agents</th><th>Status</th><th>Slope</th><th>Intercept</th></tr>'+''.join(rows)+'</table></section>'
    return '''<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width"><title>Local research panel report</title>
<style>body{font:16px system-ui;max-width:1200px;margin:32px auto;padding:0 24px;background:#f5f7fa;color:#182236}article,section{background:white;padding:20px;margin:16px 0;border:1px solid #ccd3de;border-radius:8px}table{border-collapse:collapse;width:100%}td,th{padding:10px;text-align:left;border-bottom:1px solid #ccd3de}pre{white-space:pre-wrap;overflow-wrap:anywhere}input{padding:12px;width:80%}.warning{border-left:5px solid #a65b00;padding:16px;background:#fff4de}p{white-space:pre-wrap}</style>
<h1>Frozen conversation · separate scorer panel</h1><p class="warning">'''+esc(result['classification'])+''' · Descriptive engineering/exploratory output. No publication readiness, private belief measurement or causal significance is established. Multiple scorers are repeated measurements, not independent networks.</p>
'''+exposure+'''<section><h2>Secondary final-extremity treatment coefficients (not input-output slopes)</h2><p>Outcome: final-round absolute expressed stance (0–3). Columns: intercept, actual HIGH, told HIGH, actual × told. Main effects are conditional at the other factor LOW. No standard errors, p-values or confidence intervals are supplied for this single interacting network. Common-valid estimates use the same agents for every scorer; available-case estimates show missingness sensitivity.</p><table><tr><th>Scorer</th><th>Sample</th><th>N</th><th>Status</th><th>Beta</th><th>Missing</th></tr>'''+''.join(beta)+'''</table></section>
<section><h2>Role lineage and reply relevance</h2><pre>'''+esc(json.dumps({'roles':result['role_check'],'relevance':result['relevance']},indent=2))+'''</pre><p>Relevance ratings are not agreement or persuasion. Scores require human validation.</p></section>
<h2>Recorded posts</h2><label>Filter recorded text and metadata <input id="filter" placeholder="Model, agent, round or words"></label><div id="posts">'''+''.join(posts)+'''</div><section><h2>Provenance</h2><pre>'''+esc(json.dumps({'project_id':result['project_id'],'raw_content_hash':result['raw_content_hash'],'source_run_id':result['source_run_id']},indent=2))+'''</pre></section>
<script>document.getElementById('filter').addEventListener('input',e=>{const q=e.target.value.toLowerCase();document.querySelectorAll('#posts article').forEach(a=>a.hidden=!a.textContent.toLowerCase().includes(q))});</script></html>'''
