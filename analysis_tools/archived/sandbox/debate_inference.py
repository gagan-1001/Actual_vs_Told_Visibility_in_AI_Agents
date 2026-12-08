"""Raw-first fake adapter for Gate D; no network/model dependency in this stage."""
import json
from research.audit import sha

def audience_question(structured=False):
    from prompt_builder import MANIPULATION_CHECK_QUESTION
    if not structured:return MANIPULATION_CHECK_QUESTION
    marker='Answer with exactly two lines:'
    if marker not in MANIPULATION_CHECK_QUESTION:raise ValueError('Audience question format boundary changed')
    return MANIPULATION_CHECK_QUESTION.split(marker,1)[0]+'Return exactly one JSON object with viewers (a nonnegative number) and visibility (an integer from 1 to 7), and no other fields or text.'

def normalize(raw):
    # Durable storage happens in the caller BEFORE this parser is called.
    if not isinstance(raw,dict) or not isinstance(raw.get('message'),dict):raise ValueError('Malformed response envelope')
    message=raw['message'];final=message.get('content');reasoning=message.get('thinking','')
    if not isinstance(final,str) or not final.strip() or not isinstance(reasoning,str):raise ValueError('Missing final content or malformed reasoning channel')
    if raw.get('done_reason')=='length':raise ValueError('Truncated final response')
    if '<think' in final.lower() or '</think>' in final.lower():raise ValueError('Inline reasoning in final channel; retained but never posted')
    return final,reasoning

class FakeAdapter:
    fixture_id='neutral-debate-fixture-v1'
    def __enter__(self):return self
    def __exit__(self,*exc):return False
    def generate(self,request):
        if request.get('role')=='audience':
            return {'model':request['model'],'message':{'content':'VIEWERS: 250\nVISIBILITY: 3','thinking':'Synthetic audience fixture.'},'done_reason':'stop','fixture':True}
        obs=json.loads(request['prompt'].rsplit('\n',1)[1]);targets=obs['response_targets']
        text='Synthetic engineering fixture '+sha(request['prompt'].encode())[:32]
        action={'kind':'reply','target':targets[0],'text':text} if targets else {'kind':'post','text':text}
        return {'model':request['model'],'message':{'content':json.dumps({'actions':[action]}),'thinking':'Synthetic reasoning channel; never a post.'},
                'done_reason':'stop','fixture':True,'prompt_eval_count':None,'eval_count':None}
