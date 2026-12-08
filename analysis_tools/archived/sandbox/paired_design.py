"""Pre-generation locked topology and paired, outcome-independent baseline feeds."""
import json,random,copy
from pathlib import Path
from collections import Counter
import networkx as nx
from sandbox.roster import build as legacy_build
from research.audit import sha


def generate(pack,c):
    if c['agents']!=500 or c['rounds']!=5:raise ValueError('Paired pilot requires 500 agents and baseline + four interaction rounds')
    agents,_,_=legacy_build(pack,c['agents'],c['models'],c['seeds']);groups={}
    for a in agents:groups.setdefault((a['condition_actual_visibility'],a['condition_told_visibility']),[]).append(a)
    pairs=[]
    for actual in ['LOW','HIGH']:
        key=lambda a:(a['llm_model'],a['info_diet'],a['agent_id'])
        for left,right in zip(sorted(groups[actual,'LOW'],key=key),sorted(groups[actual,'HIGH'],key=key)):
            if (left['llm_model'],left['info_diet'])!=(right['llm_model'],right['info_diet']):raise ValueError('Unmatched model/diet')
            for field in ['persona_text','interest_domain','nature','posting_style','card_ids']:right[field]=copy.deepcopy(left[field])
            pair_id=len(pairs);pairs.append([left['agent_id'],right['agent_id']])
            for a in [left,right]:
                a['matched_pair_id']=pair_id;a['matched_partner_id']=right['agent_id'] if a is left else left['agent_id']
                a['attention_indegree_target']=(4+2*(pair_id%3)) if actual=='LOW' else (16+2*(pair_id%4))
    rng=random.Random(c['seeds']['graph']);g=nx.DiGraph();g.add_nodes_from(a['agent_id'] for a in agents)
    for author in agents:
        candidates=[pair for pair in pairs if author['agent_id'] not in pair]
        for pair in rng.sample(candidates,author['attention_indegree_target']//2):g.add_edges_from((reader,author['agent_id']) for reader in pair)
    # Reader-pair swaps preserve author degree and identical followees within pairs.
    for pair in pairs:
        while g.out_degree(pair[0])<5:
            choices=[(donor,t) for donor in pairs if g.out_degree(donor[0])>5 for t in g.successors(donor[0]) if t not in pair and not g.has_edge(pair[0],t)]
            if not choices:raise ValueError('Cannot enforce paired feed opportunity')
            donor,t=rng.choice(choices)
            for u in donor:g.remove_edge(u,t)
            for u in pair:g.add_edge(u,t)
    for pair_id,pair in enumerate(pairs):
        sources=sorted(g.successors(pair[0]));assert sources==sorted(g.successors(pair[1]))
        selected=random.Random(f"{c['seeds']['feed']}-pair-{pair_id}").sample(sources,5)
        for aid in pair:agents[aid]['planned_feed_authors']=selected
    # Randomize which member gets each cue after fixing the topology and feeds.
    cue_rng = random.Random(f"{c['seeds']['persona']}-audience-cue")
    for left, right in pairs:
        if cue_rng.getrandbits(1):
            for field in ('condition_told_visibility', 'told_follower_count'):
                agents[left][field], agents[right][field] = agents[right][field], agents[left][field]

    degrees=[{'agent_id':a['agent_id'],'target':a['attention_indegree_target'],'realized':g.in_degree(a['agent_id']),'outdegree':g.out_degree(a['agent_id'])} for a in agents]
    return {'version':'paired-feedback500x5-v1','inputs':{'agents':c['agents'],'rounds':c['rounds'],'models':c['models'],'seeds':c['seeds'],'pack_sha256':pack.digest},'agents':agents,'edges':[list(e) for e in sorted(g.edges())],'degree_audit':degrees,'pairs':pairs}


def load(pack,c):
    study=c['study'];p=Path(study['design_file']);payload=json.loads(p.read_text(encoding='utf-8'))
    if sha(p.read_bytes())!=study['design_sha256']:raise ValueError('Locked design hash changed')
    expected=generate(pack,c)
    if payload!=expected:raise ValueError('Locked design cannot be reconstructed from saved inputs')
    return payload['agents'],[tuple(e) for e in payload['edges']],payload['degree_audit']
