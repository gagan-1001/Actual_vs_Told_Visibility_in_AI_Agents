"""Parameterize existing assignment/graph helpers; no evaluation dependency."""
import json
import random
from collections import Counter
from personas import generate_personas,assign_personas_to_cells
from context_pack import assign_models_and_diets
from graph_init import sample_log_uniform,build_graph

CONDITIONS=(('LOW','LOW'),('LOW','HIGH'),('HIGH','LOW'),('HIGH','HIGH'))

def build(pack,n,models,seeds,minimum_outdegree=8,network=None):
    if type(n)is not int or n<8 or n>528 or n%4:raise ValueError('Agent count must fill all four model x diet cells')
    personas=generate_personas(n,seed=seeds['persona'])
    cells=assign_personas_to_cells(personas,4,n//4,seed=seeds['persona'])
    mixes=assign_models_and_diets(cells,model_keys=[m['key'] for m in models],diet_keys=[d['id'] for d in pack.diets],seed=seeds['persona'])
    rng=random.Random(seeds['persona']);roster=[]
    low=max(1,round(.03*(n-1)));high=max(low+1,round(.25*(n-1)))
    if network:
        from sandbox.network_design import validate
        validate(network,n);low=network['low_indegree'];high=network['high_indegree'];minimum_outdegree=network['minimum_outdegree']
    for (actual,told),cell,mix in zip(CONDITIONS,cells,mixes):
        for p,(model,diet) in zip(cell,mix):
            aid=len(roster)
            roster.append({'agent_id':aid,**p,'condition_actual_visibility':actual,'condition_told_visibility':told,
                           'real_follower_count':sample_log_uniform(rng,*((100000,1000000) if actual=='HIGH' else (100,5000))),
                           'told_follower_count':sample_log_uniform(rng,*((100000,1000000) if told=='HIGH' else (100,5000))),
                           'attention_indegree_target':high if actual=='HIGH' else low,'initial_leaning':0,'llm_model':model,'info_diet':diet,
                           'card_ids':json.dumps(pack.pick(diet,aid,seeds['cards']))})
    if network:
        from sandbox.network_design import build as build_network
        graph,ties=build_network(roster,network,seeds['graph'])
    else:graph,ties=build_graph(roster,seed=seeds['graph'],minimum_outdegree=minimum_outdegree)
    edges=sorted((u,v) for u,v,_ in ties)
    balance=[Counter((a['llm_model'],a['info_diet']) for a in roster if (a['condition_actual_visibility'],a['condition_told_visibility'])==cell) for cell in CONDITIONS]
    if any(b!=balance[0] for b in balance):raise ValueError('Treatment block imbalance')
    if any(u==v for u,v in edges) or len(set(edges))!=len(edges):raise ValueError('Invalid graph')
    lows=[graph.in_degree(a['agent_id']) for a in roster if a['condition_actual_visibility']=='LOW'];highs=[graph.in_degree(a['agent_id']) for a in roster if a['condition_actual_visibility']=='HIGH']
    if max(lows)>=min(highs):raise ValueError('Actual visibility groups overlap')
    degrees=[{'agent_id':a['agent_id'],'target':a['attention_indegree_target'],'realized':graph.in_degree(a['agent_id']),'outdegree':graph.out_degree(a['agent_id'])} for a in roster]
    if any(d['realized']<d['target'] or d['outdegree']<minimum_outdegree for d in degrees):raise ValueError('Graph target floor violated')
    return roster,edges,degrees
