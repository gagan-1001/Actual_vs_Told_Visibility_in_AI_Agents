"""Local-only bounded inference, with no downloads or tool dispatch."""
import json
import time
from research.audit import sha
from sandbox.types import Action

class FakeInference:
    def infer(self,model,prompt):
        token=sha(prompt.encode())[:32]
        raw=json.dumps({'actions':[{'kind':'post','text':'Synthetic fixture '+token}]})
        return {'request':{'model':model,'prompt':prompt,'backend':'fake'},'response':raw,'metadata':{'fixture':True,'deterministic':True}}

class InferenceFailure(RuntimeError):
    def __init__(self,message,result=None):
        super().__init__(message);self.result=result

class OllamaInference:
    def __init__(self,options,allow_inference=False):
        if not allow_inference:raise PermissionError('Ollama inference requires explicit --allow-inference')
        self.options=dict(options)
    def infer(self,model,prompt):
        from research.ollama import request,assert_no_loaded,unload
        assert_no_loaded()
        payload={'model':model,'messages':[{'role':'user','content':prompt}],'stream':False,'keep_alive':'2m','format':'json','options':self.options}
        start=time.perf_counter()
        result=None
        try:
            response=request('/api/chat',payload,timeout=600)
            text=response.get('message',{}).get('content','')
            result={'request':payload,'response':text,'metadata':{'elapsed_seconds':time.perf_counter()-start,'raw_response':response,'invalid_output':response.get('done_reason')=='length' or not text.strip()}}
            return result
        finally:
            try:unload(model)
            except Exception as error:raise InferenceFailure('Unload failed; execution stopped: '+str(error),result) from error
