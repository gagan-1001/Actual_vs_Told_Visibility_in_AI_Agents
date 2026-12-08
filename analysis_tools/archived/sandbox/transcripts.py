"""Human-readable recorded debate. This module never calls a model."""
import json
from pathlib import Path
from sandbox.events import Store

def render(run):
    run=Path(run);store=Store(run/'sandbox.db');events=store.events()
    manifest=store.get('manifest')['payload']
    if manifest.get('protocol_id') not in {'controlled-neutral-threaded-v1','controlled-neutral-threaded-local-panel-v2'}:raise ValueError('Threaded export requires the explicit prospective protocol; legacy links are not invented')
    agents={a['agent_id']:a for a in manifest['agents']};models={m['key']:m['tag'] for m in manifest['config']['models']}
    posts=[e['payload'] for e in events if e['kind']=='post_created'];by_id={p['post_id']:p for p in posts}
    lines=['# Recorded debate transcript','',f"Run: {manifest['run_id']}",f"Protocol: {manifest['protocol_id']}",f"Classification: {manifest['classification']}",f"Topic: {manifest['pack']['topic']}",'',
           'Exported from raw events without model calls or stance/relevance evaluation.','']
    for p in sorted(posts,key=lambda p:(p['round_num'],p['author_id'])):
        a=agents[p['author_id']];depth=0;parent=p['parent_post_id'];seen={p['post_id']}
        while parent:
            if parent in seen or parent not in by_id:raise ValueError('Invalid reply tree')
            seen.add(parent);depth+=1;parent=by_id[parent]['parent_post_id']
        lines += [f"{'#'*min(6,2+depth)} Round {p['round_num']} · {p['author_handle']} · {p['post_id']}",
                  f"Model: {models[a['llm_model']]}  |  Parent: {p['parent_post_id'] or 'ROOT'}  |  Thread: {p['thread_id']}",f"Persona: {a['persona_text']}",'',p['text'],'']
    rejected=[e for e in events if e['kind']=='action_rejected']
    lines+=['## Rejected or missing post opportunities','']+[f"- Round {e['round_num']}, @u{e['actor']}: {e['payload']['reason']}" for e in rejected]
    return '\n'.join(lines)+'\n'

def export(run,out):
    out=Path(out).resolve();run=Path(run).resolve()
    from sandbox.events import protect_destination
    protect_destination(out)
    if out.is_relative_to(run):raise ValueError('Transcript exports must live outside raw run storage')
    out.parent.mkdir(parents=True,exist_ok=True)
    with out.open('x',encoding='utf-8') as f:f.write(render(run))
    return out
