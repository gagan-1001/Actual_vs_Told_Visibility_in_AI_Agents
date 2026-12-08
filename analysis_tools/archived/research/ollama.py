"""Local metadata and strict unload checks. Never downloads models."""
import json
import time
import urllib.request

BASE='http://127.0.0.1:11434'

class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self,req,fp,code,msg,headers,newurl):
        raise ValueError('Local inference forbids HTTP redirects')

def request(endpoint, payload=None, timeout=30):
    if endpoint not in {'/api/tags','/api/show','/api/version','/api/ps','/api/chat','/api/generate'}:raise ValueError('Unapproved local inference endpoint')
    req=urllib.request.Request(BASE+endpoint, data=None if payload is None else json.dumps(payload).encode(), headers={'Content-Type':'application/json'})
    opener=urllib.request.build_opener(urllib.request.ProxyHandler({}),NoRedirect())
    with opener.open(req, timeout=timeout) as response:
        return json.load(response)

def identities(names):
    tags={m['name']:m for m in request('/api/tags')['models']}
    result={}
    for name in names:
        if name not in tags:
            raise ValueError(f'Model missing: {name}; automatic downloads are disabled')
        record=tags[name]
        if not record.get('digest'):
            raise ValueError(f'Model has no recorded digest: {name}')
        result[name]={'tag':record, 'show':request('/api/show',{'model':name})}
    return {'version':request('/api/version'), 'models':result}

def unload(name):
    request('/api/generate',{'model':name,'keep_alive':0},timeout=120)
    for _ in range(10):
        loaded=[m.get('name',m.get('model')) for m in request('/api/ps').get('models',[])]
        if name not in loaded:
            return
        time.sleep(0.2)
    raise RuntimeError(f'Model still loaded after unload: {name}')

def assert_no_loaded():
    loaded=request('/api/ps').get('models',[])
    if loaded:
        raise RuntimeError('Other models are loaded; unload them before sequential benchmark/run')
