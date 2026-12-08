"""Verified read-only raw inputs and explicitly separate output destinations."""
import json
from pathlib import Path
from sandbox.stages import verify_complete
from sandbox.events import connection,protect_destination
from research.audit import sha

def output_path(path):
    path=Path(path).resolve();protect_destination(path)
    for parent in [path,*path.parents]:
        if any((parent/name).exists() for name in ['initial_manifest.json','sandbox_manifest.json','evaluation_manifest.json','analysis_manifest.json','completion.json']):
            raise PermissionError('Stage outputs must be outside raw runs, evaluations and existing analysis artifacts')
        if (parent/'manifest.json').exists() and (parent/'simulation.db').exists():raise PermissionError('Cannot write stage output into a legacy run')
    return path

class FrozenRun:
    def __init__(self,run):
        self.path=Path(run).resolve()
        # Verify before opening or presenting any post to an evaluator.
        self.completion=verify_complete(self.path)
        self.manifest=json.loads((self.path/'initial_manifest.json').read_text(encoding='utf-8'))
        self.content_hash=self.completion['content_hash']
        with connection(self.path/'sandbox.db',True) as c:
            self.events=[{**dict(r),'payload':json.loads(r['payload'])} for r in c.execute('SELECT * FROM sandbox_events ORDER BY seq')]
        self.posts={e['payload']['post_id']:e['payload'] for e in self.events if e['kind']=='post_created'}
        self.agents={a['agent_id']:a for a in self.manifest['agents']}

    def reverify(self):
        if verify_complete(self.path)['content_hash']!=self.content_hash:raise ValueError('Raw source changed during evaluation')

    def text_items(self,task):
        result=[]
        for pid,p in sorted(self.posts.items(),key=lambda item:(item[1]['round_num'],item[1]['author_id'])):
            if task=='stance':result.append({'post_id':pid,'text':p['text']})
            elif task=='relevance' and p['parent_post_id'] is not None:
                parent=self.posts.get(p['parent_post_id'])
                if parent is None:raise ValueError('Missing reply parent')
                result.append({'post_id':pid,'parent_text':parent['text'],'reply_text':p['text']})
        if task not in {'stance','relevance'}:raise ValueError('Unknown evaluation task')
        return result
