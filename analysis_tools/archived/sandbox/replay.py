"""Reconstruct only recorded deliveries; no new model calls or inferred beliefs."""
from sandbox.events import Store

def replay(run_dir,agent,round_num):
    store=Store(__import__('pathlib').Path(run_dir)/'sandbox.db')
    observation=store.observation(agent,round_num)
    own_events=[e for e in store.events() if e['actor']==agent and e['round_num']==round_num and e['kind'] in {'inference','action_accepted','action_rejected','measurement'}]
    return {'agent_id':agent,'round_num':round_num,'observation':observation,'events':own_events}
