"""Deterministic fixtures. Their outputs are engineering data, never evidence."""
import hashlib
from types import SimpleNamespace

class FakeClient:
    def __init__(self):
        self.chat=SimpleNamespace(completions=self)
        self.calls=0
        self.finish_reason='stop'

    def create(self, **kwargs):
        self.calls+=1
        messages=kwargs['messages']
        prompt=messages[-1]['content']
        token=hashlib.sha256(repr(messages).encode()).hexdigest()
        if 'VIEWERS' in prompt and len(messages)>1:
            text='VIEWERS: 250\nVISIBILITY: 3'
        elif 'Two opposite positions on this topic:' in prompt:
            text='WANTS: fixture preference\nSIDE: A\nSTRENGTH: 2'
        else:
            # Distinct filler exercises the legacy duplicate filter without
            # prescribing human-like opinions or treating it as a real model.
            text=f'FINAL_POST: Fixture opinion {token} {hashlib.sha256(token.encode()).hexdigest()}.'
        return SimpleNamespace(id='fake-'+token, model=kwargs['model'], usage={'prompt_tokens':len(prompt.split()),'completion_tokens':len(text.split())},
                               choices=[SimpleNamespace(message=SimpleNamespace(content=text), finish_reason=self.finish_reason)])
