"""Seeded degree-controlled dense-core/sparse-periphery network, without stance sorting."""
import random
import networkx as nx

SPEC={'version':'core-periphery-v1','low_indegree':8,'high_indegree':60,'high_target_core_share':0.70,'low_target_core_share':0.40,'minimum_outdegree':8}

def validate(spec,n):
    if not isinstance(spec,dict) or set(spec)!=set(SPEC) or spec['version']!=SPEC['version']:raise ValueError('Unknown network specification')
    for k in ['low_indegree','high_indegree','minimum_outdegree']:
        if type(spec[k])is not int or not 1<=spec[k]<n:raise ValueError('Invalid network degree')
    if spec['low_indegree']>=spec['high_indegree']:raise ValueError('Network visibility levels overlap')
    for k in ['high_target_core_share','low_target_core_share']:
        if type(spec[k]) not in {int,float} or not 0<=spec[k]<=1:raise ValueError('Invalid network mixing')
    if spec['minimum_outdegree']*n>n/2*(spec['low_indegree']+spec['high_indegree']):raise ValueError('Infeasible degree floor')
    return dict(spec)

def build(roster,spec,seed):
    validate(spec,len(roster));rng=random.Random(seed);g=nx.DiGraph();g.add_nodes_from(a['agent_id'] for a in roster)
    core=[a['agent_id'] for a in roster if a['condition_actual_visibility']=='HIGH'];other=[a['agent_id'] for a in roster if a['condition_actual_visibility']=='LOW']
    for a in roster:
        v=a['agent_id'];high=v in core;k=spec['high_indegree' if high else 'low_indegree']
        count=round(k*spec['high_target_core_share' if high else 'low_target_core_share'])
        sources=[u for u in core if u!=v];rest=[u for u in other if u!=v]
        if count>len(sources) or k-count>len(rest):raise ValueError('Infeasible block degrees')
        g.add_edges_from((u,v) for u in rng.sample(sources,count)+rng.sample(rest,k-count))
    # Swap sources while preserving every target indegree. No additional edges.
    for u in sorted(g):
        while g.out_degree(u)<spec['minimum_outdegree']:
            candidates=[(s,t) for s,t in g.edges() if s!=u and t!=u and not g.has_edge(u,t) and g.out_degree(s)>spec['minimum_outdegree']]
            if not candidates:raise ValueError('Cannot enforce outdegree floor')
            s,t=rng.choice(candidates);g.remove_edge(s,t);g.add_edge(u,t)
    return g,[(u,v,0) for u,v in sorted(g.edges())]

def audit(g,roster):
    groups={level:{a['agent_id'] for a in roster if a['condition_actual_visibility']==level} for level in ['LOW','HIGH']}
    blocks={}
    for s,ss in groups.items():
        for t,tt in groups.items():
            m=sum(u in ss and v in tt for u,v in g.edges());den=len(ss)*len(tt)-(len(ss) if s==t else 0)
            blocks[s+'->'+t]={'edges':m,'density':m/den if den else 0}
    und=g.to_undirected();distances=[d for _,ds in nx.all_pairs_shortest_path_length(g) for v,d in ds.items() if d>0]
    return {'edge_convention':'reader -> followed author; indegree = structural audience','nodes':len(g),'edges':g.number_of_edges(),'density':nx.density(g),'blocks':blocks,'mean_directed_clustering':nx.average_clustering(g),'weak_components':nx.number_weakly_connected_components(g),'strong_components':nx.number_strongly_connected_components(g),'reachable_pair_mean_distance':sum(distances)/len(distances) if distances else None,'reachable_pair_fraction':len(distances)/(len(g)*(len(g)-1)),'undirected_diameter':nx.diameter(und) if nx.is_connected(und) else None,'note':'Diagnostic descriptions, not evidence of echo chambers. Clustering here uses NetworkX directed definition.'}
