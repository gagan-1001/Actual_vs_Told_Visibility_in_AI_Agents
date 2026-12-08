"""Observation construction receives only earlier-round material."""
import random
from sandbox.types import Observation,VisiblePost

def feed_for(agent,round_num,posts,edges,seed,limit):
    followees={v for u,v in edges if u==agent}
    eligible=[p for p in posts if p.author in followees and p.round_num<round_num]
    def key(p):return (-p.round_num,random.Random(f'{seed}-{agent}-{round_num}-{p.author}-{p.round_num}').random(),p.post_id)
    return tuple(sorted(eligible,key=key)[:limit])

def build_observation(profile,world,round_num,posts,edges,memory,permissions,seed,limit,public_ids=(),action_budget=1):
    feed=feed_for(profile.agent_id,round_num,posts,edges,seed,limit)
    own=tuple(sorted((p for p in posts if p.author==profile.agent_id and p.round_num<round_num),key=lambda p:(-p.round_num,p.post_id))[:limit])
    known={v for u,v in edges if u==profile.agent_id}
    known.update(public_ids)
    known.update(p.author for p in feed)
    for entry in memory:
        if entry['kind']=='observation':known.update(entry['payload']['known_agents'])
    known.discard(profile.agent_id)
    return Observation(profile.agent_id,round_num,profile.persona,world.context(profile.cards),profile.told_audience,feed,own,tuple(sorted(known)),tuple(memory),tuple(sorted(permissions)),following=tuple(sorted(v for u,v in edges if u==profile.agent_id)),action_budget=action_budget)
