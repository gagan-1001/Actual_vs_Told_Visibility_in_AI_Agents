"""Strict external action schema and immutable agent-visible values."""
from dataclasses import asdict, dataclass
from typing import Literal, Protocol
import json

KINDS=frozenset({'post','reply','react','follow','unfollow','inactive'})

@dataclass(frozen=True)
class Profile:
    agent_id: int
    handle: str
    persona: str
    model: str
    cards: tuple[str,...]
    told_audience: int | None = None

@dataclass(frozen=True)
class VisiblePost:
    post_id: str
    author: int
    handle: str
    round_num: int
    text: str

@dataclass(frozen=True)
class Observation:
    agent_id: int
    round_num: int
    persona: str
    world_context: str
    told_audience: int | None
    feed: tuple[VisiblePost,...]
    own_history: tuple[VisiblePost,...]
    known_agents: tuple[int,...]
    memory: tuple[dict,...]
    allowed_actions: tuple[str,...]
    exact_prompt: str | None = None
    following: tuple[int,...] = ()
    action_budget: int = 1

    def public(self):
        return asdict(self)

@dataclass(frozen=True)
class Action:
    kind: Literal['post','reply','react','follow','unfollow','inactive']
    text: str | None = None
    target: str | int | None = None
    reaction: str | None = None

    @classmethod
    def parse(cls,obj):
        if not isinstance(obj,dict) or set(obj)-{'kind','text','target','reaction'}:
            raise ValueError('Action must contain only kind/text/target/reaction')
        kind=obj.get('kind')
        if not isinstance(kind,str) or kind not in KINDS:raise ValueError('Unsupported action type')
        expected={'post':{'kind','text'},'reply':{'kind','text','target'},'react':{'kind','target','reaction'},'follow':{'kind','target'},'unfollow':{'kind','target'},'inactive':{'kind'}}[kind]
        if set(obj)!=expected:raise ValueError('Missing or extraneous action fields')
        if kind in {'post','reply'} and (not isinstance(obj['text'],str) or not obj['text'].strip() or len(obj['text'])>2000):raise ValueError('Invalid action text')
        if kind in {'reply','react'} and (not isinstance(obj['target'],str) or not obj['target']):raise ValueError('Post targets must be nonempty post IDs')
        if kind in {'follow','unfollow'} and (type(obj['target']) is not int or obj['target']<0):raise ValueError('Agent targets must be nonnegative integers')
        if kind=='react' and (not isinstance(obj['reaction'],str) or obj['reaction'] not in {'like','disagree'}):raise ValueError('Unsupported reaction')
        try:json.dumps(obj,ensure_ascii=False).encode('utf-8')
        except UnicodeEncodeError:raise ValueError('INVALID_UNICODE: unpaired surrogate in action') from None
        return cls(**obj)

    def public(self):
        return {k:v for k,v in asdict(self).items() if v is not None}

def parse_actions(raw,budget):
    def unique(pairs):
        obj={}
        for k,v in pairs:
            if k in obj:raise ValueError('Duplicate JSON field')
            obj[k]=v
        return obj
    try:
        value=json.loads(raw,object_pairs_hook=unique,parse_constant=lambda s:(_ for _ in ()).throw(ValueError('Nonfinite JSON')))
    except (json.JSONDecodeError,TypeError) as error:raise ValueError('Malformed action JSON') from error
    if not isinstance(value,dict) or set(value)!={'actions'} or not isinstance(value['actions'],list):raise ValueError('Expected exactly an actions list')
    if not 1<=len(value['actions'])<=budget:raise ValueError('Per-round action budget exceeded or empty response')
    actions=tuple(Action.parse(a) for a in value['actions'])
    if any(a.kind=='inactive' for a in actions) and len(actions)!=1:raise ValueError('Inactivity cannot accompany other actions')
    return actions

class Policy(Protocol):
    mode: str
    def prompt(self,observation:Observation)->str: ...
    def decode(self,raw:str,budget:int)->tuple[Action,...]: ...

class Inference(Protocol):
    def infer(self,model:str,prompt:str)->dict: ...

@dataclass(frozen=True)
class Agent:
    profile: Profile
    policy: Policy

    def request(self,observation):
        if observation.agent_id!=self.profile.agent_id:raise PermissionError('Agent cannot read another agent observation')
        return self.policy.prompt(observation)
