"""Node-level audit and descriptive response diagnostics; read-only input databases."""
import argparse,csv,json,html,sqlite3
from pathlib import Path
from collections import Counter
import networkx as nx
from research.audit import sha
from evaluation.frozen import output_path


def export(project,out):
    project=Path(project).resolve();m=json.loads((project/'raw/initial_manifest.json').read_text(encoding='utf-8'));db=project/'raw/sandbox.db'
    c=sqlite3.connect(db.resolve().as_uri()+'?mode=ro',uri=True)
    events=[{'kind':k,'actor':a,'round':r,'payload':json.loads(p)} for k,a,r,p in c.execute('SELECT kind,actor,round_num,payload FROM sandbox_events ORDER BY seq')];c.close()
    posts={e['payload']['post_id']:e['payload'] for e in events if e['kind']=='post_created'};observations={(e['actor'],e['round']):e['payload']['observation'] for e in events if e['kind']=='observation'}
    g=nx.DiGraph();g.add_nodes_from(a['agent_id'] for a in m['agents']);g.add_edges_from(m['edges'])
    rank=nx.pagerank(g);between=nx.betweenness_centrality(g);reach=Counter();unique={a:set() for a in g};reply=Counter();edges=[]
    for (reader,r),o in observations.items():
        seen=set()
        for field in ['feed','thread_history','observed_memory']:
            for p in o[field]:
                if p['post_id'] in seen:continue
                seen.add(p['post_id']);author=posts[p['post_id']]['author_id']
                if reader!=author:reach[author]+=1;unique[author].add(reader);edges.append({'reader':reader,'author':author,'round':r,'source_post':p['post_id'],'response_post':f'p:{r}:{reader}','exposure_count':len(o['feed'])})
    for p in posts.values():
        if p['parent_post_id']:reply[posts[p['parent_post_id']]['author_id']]+=1
    out=output_path(out);out.mkdir(parents=True,exist_ok=False)
    def csvfile(name,records):
        if not records:return
        with (out/name).open('w',newline='',encoding='utf-8') as f:
            w=csv.DictWriter(f,fieldnames=list(records[0]));w.writeheader();w.writerows(records)
    rows=[]
    for a in m['agents']:
        aid=a['agent_id'];rows.append({'agent_id':aid,'pair_id':a.get('matched_pair_id'),'actual':a['condition_actual_visibility'],'told':a['condition_told_visibility'],'model':a['llm_model'],'indegree':g.in_degree(aid),'outdegree':g.out_degree(aid),'attention_pagerank':rank[aid],'betweenness':between[aid],'delivered_post_appearances':reach[aid],'unique_readers':len(unique[aid]),'replies_received':reply[aid]})
    csvfile('nodes.csv',rows);csvfile('deliveries.csv',edges)
    scores={}
    for path in sorted(project.glob('*-stance/evaluation.db')):
        c=sqlite3.connect(path.resolve().as_uri()+'?mode=ro',uri=True);scores[path.parent.name]={pid:value for pid,value,valid in c.execute('select item_key,value,valid from results') if valid and type(value)is int and -3<=value<=3};c.close()
    responses=[];post_edges=[]
    for scorer,values in scores.items():
        for a in m['agents']:
            aid=a['agent_id'];o=observations.get((aid,1));pid=f'p:1:{aid}'
            if not o or pid not in values:continue
            peers=list(dict.fromkeys(p['post_id'] for p in o['feed']))
            if not peers or any(p not in values for p in peers):continue
            x=sum(values[p] for p in peers)/len(peers);y=values[pid];baseline=values.get(f'p:0:{aid}')
            responses.append({'scorer':scorer,'agent_id':aid,'pair_id':a.get('matched_pair_id'),'actual':a['condition_actual_visibility'],'told':a['condition_told_visibility'],'incoming':x,'outgoing':y,'baseline':baseline,'signed_change_from_own_baseline':None if baseline is None else y-baseline,'extremity_change_vs_incoming_mean':abs(y)-abs(x),'mean_peer_extremity':sum(abs(values[p]) for p in peers)/len(peers),'peer_count':len(peers)})
            for p in peers:post_edges.append({'scorer':scorer,'reader':aid,'source_post':p,'source_author':posts[p]['author_id'],'source_stance':values[p],'reader_response':y,'weight':1/len(peers),'warning':'Repeated outcome across sources; not independent observations'})
    csvfile('response_diagnostics.csv',responses);csvfile('post_level_exposures.csv',post_edges)
    pair_differences=[]
    for scorer in scores:
        for pair_id in sorted({a.get('matched_pair_id') for a in m['agents']}):
            pair=[r for r in responses if r['scorer']==scorer and r['pair_id']==pair_id]
            if len(pair)!=2:continue
            low=next(r for r in pair if r['told']=='LOW');high=next(r for r in pair if r['told']=='HIGH')
            if abs(low['incoming']-high['incoming'])>1e-12:raise ValueError('Paired incoming mismatch')
            pair_differences.append({'scorer':scorer,'pair_id':pair_id,'actual':low['actual'],'incoming':low['incoming'],'input_band':'moderate' if abs(low['incoming'])<=1 else ('extreme' if abs(low['incoming'])>=2 else 'intermediate'),'told_high_minus_low_stance':high['outgoing']-low['outgoing'],'told_high_minus_low_extremity':abs(high['outgoing'])-abs(low['outgoing'])})
    csvfile('paired_differences.csv',pair_differences)
    esc=html.escape;cards=[]
    for n in rows:
        own=sorted([p for p in posts.values() if p['author_id']==n['agent_id']],key=lambda p:p['round_num'])
        linked='<details><summary>Followees and followers</summary><pre>'+esc(json.dumps({'reads_authors':sorted(g.successors(n['agent_id'])),'followed_by_readers':sorted(g.predecessors(n['agent_id']))},indent=2))+'</pre></details>'
        obs=observations.get((n['agent_id'],1),{})
        linked+='<details><summary>Exact delivered baseline feed</summary>'+''.join('<p><strong>'+esc(q['post_id'])+'</strong>: '+esc(q['text'])+'</p>' for q in obs.get('feed',[]))+'</details>'
        cards.append('<article><h2>Agent '+str(n['agent_id'])+'</h2><pre>'+esc(json.dumps(n,indent=2))+'</pre>'+linked+''.join('<h3>'+('Baseline' if p['round_num']==0 else 'Interaction')+'</h3><p>'+esc(p['text'])+'</p>' for p in own)+'</article>')
    page='<!doctype html><meta charset="utf-8"><title>Paired80 node inspection</title><style>body{font:16px system-ui;max-width:1050px;margin:30px auto;background:#f5f7fb}article{padding:20px;background:white;margin:15px 0;border:1px solid #ccd7e5}pre{white-space:pre-wrap}input{padding:12px;width:90%}p{white-space:pre-wrap}</style><h1>Node inspection: structural prominence and observed responses</h1><p>Centrality, reach, replies and stance changes are descriptive. No per-node causal influence or individual beta is established from one interaction. Network edges point reader to author; PageRank is attention prestige.</p><input id="q" placeholder="Filter by agent, model, condition or text">'+''.join(cards)+'<script>document.getElementById("q").oninput=e=>document.querySelectorAll("article").forEach(a=>a.hidden=!a.textContent.toLowerCase().includes(e.target.value.toLowerCase()))</script>'
    (out/'nodes.html').write_text(page,encoding='utf-8');(out/'inspection_manifest.json').write_text(json.dumps({'raw_manifest_sha256':sha((project/'raw/initial_manifest.json').read_bytes()),'posts_at_snapshot':len(posts),'nodes':len(rows),'model_calls':0,'warning':'Descriptive node metrics, not causal influence estimates.'},indent=2),encoding='utf-8')
    return out

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--project',required=True);p.add_argument('--out',required=True);a=p.parse_args();print(export(a.project,a.out))
