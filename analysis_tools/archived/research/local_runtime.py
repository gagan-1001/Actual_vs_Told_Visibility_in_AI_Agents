"""Loopback-only, sequential native inference. No pulls or semantic repair."""
import copy
import time
import urllib.error
from research import ollama
from research.audit import sha

ACTION_SCHEMA={'type':'object','properties':{'actions':{'type':'array','minItems':1,'maxItems':1,'items':{'oneOf':[
 {'type':'object','properties':{'kind':{'const':'post'},'text':{'type':'string','minLength':1,'maxLength':2000}},'required':['kind','text'],'additionalProperties':False},
 {'type':'object','properties':{'kind':{'const':'reply'},'target':{'type':'string','minLength':1},'text':{'type':'string','minLength':1,'maxLength':2000}},'required':['kind','target','text'],'additionalProperties':False}]}}},'required':['actions'],'additionalProperties':False}

def action_schema(targets):
    if not isinstance(targets,list) or any(not isinstance(t,str) or not t for t in targets) or len(set(targets))!=len(targets):raise ValueError('Explicit unique delivered response targets required')
    schema=copy.deepcopy(ACTION_SCHEMA);items=schema['properties']['actions']['items']
    if targets:items['oneOf'][1]['properties']['target']['enum']=list(targets)
    else:schema['properties']['actions']['items']=items['oneOf'][0]
    return schema

AUDIENCE_SCHEMA={'type':'object','properties':{'viewers':{'type':'number','minimum':0},'visibility':{'type':'integer','minimum':1,'maximum':7}},'required':['viewers','visibility'],'additionalProperties':False}

def identity(tags):
    data=ollama.identities(tags)
    return {'backend':'local','adapter':'native-ollama-sequential-v1','ollama_version':data['version'],
            'models':{tag:{'digest':v['tag']['digest'],'details':v['tag'].get('details'),
                           'show_sha256':sha(v['show']),'show':v['show']} for tag,v in data['models'].items()}}

def validate_runtime(value,tags):
    default={'timeout_seconds':300,'per_model':{}}
    if value is None:value={}
    if not isinstance(value,dict) or set(value)-set(default):raise ValueError('Unknown native runtime settings')
    result={**default,**value}
    if type(result['timeout_seconds'])is not int or not 10<=result['timeout_seconds']<=600:raise ValueError('Invalid native request timeout')
    if not isinstance(result['per_model'],dict) or set(result['per_model'])-set(tags):raise ValueError('Runtime names unknown model')
    for tag,settings in result['per_model'].items():
        if not isinstance(settings,dict) or set(settings)-{'think','num_predict'}:raise ValueError('Unknown per-model settings')
        if 'think' in settings and type(settings['think']) is not bool:raise ValueError('Thinking control must be boolean')
        if 'num_predict' in settings and (type(settings['num_predict'])is not int or not 128<=settings['num_predict']<=4096):raise ValueError('Invalid output budget')
    return result

class LocalAdapter:
    def __init__(self,snapshot,runtime=None):
        self.snapshot=snapshot;self.tags=list(snapshot['models']);self.runtime=validate_runtime(runtime,self.tags);self.active=None
        if identity(self.tags)!=snapshot:raise ValueError('Native model digest/template/server identity changed')
    def __enter__(self):
        ollama.assert_no_loaded();return self
    def close(self):
        if self.active is not None:
            tag=self.active
            ollama.unload(tag);self.active=None
        ollama.assert_no_loaded()
    def __exit__(self,*exc):self.close()
    def prepare(self,request):
        tag=request['model']
        if tag not in self.tags:raise PermissionError('Model not frozen in inference identity')
        settings=self.runtime['per_model'].get(tag,{})
        payload={'model':tag,'messages':copy.deepcopy(request['messages']),'stream':False,'keep_alive':'2m','options':copy.deepcopy(request['options'])}
        if 'num_predict' in settings:payload['options']['num_predict']=settings['num_predict']
        if 'think' in settings:
            show=self.snapshot['models'][tag]['show'];control=show.get('thinking',{})
            if control.get('values') is not None and settings['think'] not in control['values']:raise ValueError('Unsupported explicit thinking mode')
            if 'thinking' not in show.get('capabilities',[]) and 'thinking' not in show:raise ValueError('Server does not advertise requested thinking control')
            payload['think']=settings['think']
        if request.get('role')=='main':payload['format']=action_schema(request.get('response_targets'))
        elif request.get('role')=='audience':payload['format']=AUDIENCE_SCHEMA
        elif request.get('format') is not None:payload['format']=request['format']
        return payload
    def generate(self,request):
        payload=self.prepare(request);tag=request['model']
        if request.get('native_request',payload)!=payload:raise ValueError('Logged native request does not match execution payload')
        if self.active!=tag:
            self.close();self.active=tag
        loaded=ollama.request('/api/ps').get('models',[])
        if any(m.get('name',m.get('model'))!=tag for m in loaded):raise RuntimeError('Unrelated model loaded during sequential session')
        start=time.perf_counter()
        try:raw=ollama.request('/api/chat',payload,timeout=self.runtime['timeout_seconds'])
        except urllib.error.HTTPError:raise
        except (urllib.error.URLError,TimeoutError,ConnectionError) as error:
            # A timeout can leave native work running. Unload must finish before a retry.
            self.close();raise ConnectionError(str(error)) from error
        if not isinstance(raw,dict):raw={'unparsed_response':raw}
        return {**raw,'_inference':{'native_request':payload,'elapsed_seconds':time.perf_counter()-start,
                                 'model_digest':self.snapshot['models'][tag]['digest'],'transport':'loopback-native-chat'}}
