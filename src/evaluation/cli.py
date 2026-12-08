import argparse
import json
from evaluation.runner import create, Runner, verify
from evaluation.analysis import analyze, report, verify_analysis
from evaluation.human import export

def main():
    parser=argparse.ArgumentParser(description='Separate frozen-input evaluation and human validation')
    sub=parser.add_subparsers(dest='command',required=True)
    for name in ['score-stance','evaluate-relevance']:
        p=sub.add_parser(name);p.add_argument('--run',required=True);p.add_argument('--out',required=True)
        p.add_argument('--version',default='engineering-v1');p.add_argument('--max-items',type=int)
        p.add_argument('--backend',choices=['fake','local'],default='fake');p.add_argument('--model')
    p=sub.add_parser('resume-evaluation');p.add_argument('--evaluation',required=True);p.add_argument('--max-items',type=int)
    p=sub.add_parser('verify-evaluation');p.add_argument('--evaluation',required=True)
    p=sub.add_parser('analyze')
    for name in ['run','stance','relevance','out']:p.add_argument('--'+name,required=True)
    p=sub.add_parser('report');p.add_argument('--analysis',required=True);p.add_argument('--out',required=True)
    p=sub.add_parser('verify-analysis');p.add_argument('--analysis',required=True)
    p=sub.add_parser('export-human');p.add_argument('--run',required=True);p.add_argument('--out',required=True);p.add_argument('--task',choices=['stance','relevance'],required=True)
    p=sub.add_parser('compare-human');p.add_argument('--packet',required=True);p.add_argument('--submissions',required=True);p.add_argument('--out',required=True);p.add_argument('--allow-missing',action='store_true')
    p=sub.add_parser('controls');p.add_argument('--out',required=True)
    a=parser.parse_args()
    if a.command in ['score-stance','evaluate-relevance']:
        folder=create(a.run,'stance' if a.command=='score-stance' else 'relevance',a.out,a.version,backend=a.backend,model=a.model)
        print(Runner(folder).run(a.max_items))
    elif a.command=='resume-evaluation':print(Runner(a.evaluation).run(a.max_items))
    elif a.command=='verify-evaluation':
        m,raw,done=verify(a.evaluation,require_complete=True);print(json.dumps({'evaluation_id':m['evaluation_id'],'raw_content_hash':raw.content_hash,'complete':done}))
    elif a.command=='analyze':print(analyze(a.run,a.stance,a.relevance,a.out))
    elif a.command=='report':print(report(a.analysis,a.out))
    elif a.command=='verify-analysis':print(json.dumps(verify_analysis(a.analysis),ensure_ascii=False))
    elif a.command=='export-human':print(export(a.run,a.task,a.out))
    elif a.command=='compare-human':
        from pathlib import Path
        from evaluation.panel_validation import compare
        from evaluation.frozen import output_path
        data=compare(a.packet,json.loads(Path(a.submissions).read_text(encoding='utf-8')),allow_missing=a.allow_missing)
        out=output_path(a.out);out.parent.mkdir(parents=True,exist_ok=True)
        with out.open('x',encoding='utf-8') as f:json.dump(data,f,indent=2)
        print(out)
    elif a.command=='controls':
        from evaluation.panel_validation import semantic_controls
        from evaluation.frozen import output_path
        out=output_path(a.out);out.mkdir(parents=True,exist_ok=False);data=semantic_controls()
        for name,key in [('blinded.json','blinded'),('EXPECTED_PRIVATE.json','expected')]:
            with (out/name).open('x',encoding='utf-8') as f:json.dump(data[key],f,indent=2)
        print(out)
