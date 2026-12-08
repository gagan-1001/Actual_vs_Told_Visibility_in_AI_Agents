"""Native scorer isolated from simulation. Identity and family separation enforced."""
from research.local_runtime import LocalAdapter,identity,validate_runtime
from research.model_roles import family

class NativeJudge:
    def __init__(self,tag,writers,runtime=None,snapshot=None):
        if family(tag) in {family(w) for w in writers}:raise ValueError('Scorer overlaps writer/base-model family')
        snapshot=snapshot or identity([tag]);runtime=validate_runtime(runtime,[tag])
        self.adapter=LocalAdapter(snapshot,runtime)
        self.identity={'backend':'local','model_tag':tag,'digest':snapshot['models'][tag]['digest'],
                       'native_snapshot':snapshot,'runtime':runtime,'human_validation':False,'response_format':'structured-json-v2'}
    def __enter__(self):self.adapter.__enter__();return self
    def __exit__(self,*exc):return self.adapter.__exit__(*exc)
    def prepare(self,request):return self.adapter.prepare(request)
    def generate(self,request):return self.adapter.generate(request)
