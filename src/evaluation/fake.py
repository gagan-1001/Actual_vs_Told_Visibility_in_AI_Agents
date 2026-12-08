"""Engineering fixture, not a validated judge and never presented as Qwen output."""
import json
import re
from research.audit import sha

class FakeJudge:
    def __enter__(self):return self
    def __exit__(self,*exc):return False
    identity={'backend':'fake','model_tag':'fake-evaluator-v1','digest':'fixture:fake-evaluator-v1','target_model_tag':'qwen2.5:14b','ollama_version':None,'quantization':None,'template':None,'human_validation':False}
    def generate(self,request):
        prompt=request['messages'][0]['content']
        if request['task']=='stance':
            side='A' if int(sha(prompt.encode())[:8],16)%2 else 'B'
            content=f'WANTS: synthetic fixture preference\nSIDE: {side}\nSTRENGTH: 2'
        else:
            pair=json.loads(prompt.split('\nTEXT_PAIR:\n',1)[1])
            def words(s):return {w for w in re.findall(r'[a-z]+',s.lower()) if len(w)>4}
            shared=words(pair['parent']) & words(pair['reply'])
            rating=3 if shared else 0
            content=json.dumps({'rating':rating,'category':'addresses_argument' if shared else 'off_topic','rationale':'Synthetic lexical-overlap fixture, not semantic judgment','uncertainty_notes':'Engineering only; unvalidated'})
        return {'model':'fake-evaluator-v1','message':{'content':content,'thinking':'Synthetic private evaluator channel.'},'done_reason':'stop','fixture':True}

class PanelFakeJudge(FakeJudge):
    def __init__(self,target):
        self.identity={**FakeJudge.identity,'model_tag':'fixture:'+target,'digest':'fixture:'+target,'target_model_tag':target}
