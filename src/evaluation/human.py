"""Blinded annotation packets. No ratings are generated or imputed."""
import csv
import json
import random
from evaluation.frozen import FrozenRun,output_path
from evaluation.rubrics import rubric_for,make_prompt
from research.audit import canonical,sha

def export(run,task,out):
    raw=FrozenRun(run);rubric=rubric_for(raw,task);items=raw.text_items(task)
    random.Random(9127).shuffle(items)
    out=output_path(out);out.mkdir(parents=True,exist_ok=False)
    rows=[];key=[]
    for n,item in enumerate(items):
        token=f'item-{n+1:05d}'
        prompt,orientation=make_prompt(task,item,rubric,raw.manifest['config']['seeds']['feed'])
        rows.append({'item':token,'prompt':prompt,'rating':'','rationale':'','uncertainty_notes':''})
        key.append({'item':token,'post_id':item['post_id'],'orientation':orientation})
    for coder in ['A','B']:
        with (out/f'coder_{coder}.csv').open('x',encoding='utf-8',newline='') as f:
            w=csv.DictWriter(f,fieldnames=['item','prompt','rating','rationale','uncertainty_notes']);w.writeheader();w.writerows(rows)
    (out/'PRIVATE_KEY.json').write_text(canonical({'raw_content_hash':raw.content_hash,'task':task,'rubric':rubric,'key':key}),encoding='utf-8')
    (out/'INSTRUCTIONS.md').write_text('Independent coders must receive only their own CSV. Keep PRIVATE_KEY.json with the coordinator. Do not discuss ratings before submission. Stance rating is oriented SIDE A/B/NEITHER and strength 0..3; relevance rating is 0..3. Record uncertainty and abstain when needed. These packets contain no completed human validation. Text itself can disclose identity or treatment; assess residual unblinding.\n',encoding='utf-8')
    files={p.name:sha(p.read_bytes()) for p in out.iterdir() if p.is_file()}
    (out/'packet_manifest.json').write_text(json.dumps({'raw_content_hash':raw.content_hash,'files':files,'status':'UNANNOTATED'},indent=2),encoding='utf-8')
    raw.reverify();return out
