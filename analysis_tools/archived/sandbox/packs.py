"""User-authored, strictly validated YAML folder packs; never generate evidence."""
import json
import random
from dataclasses import dataclass
from pathlib import Path
import yaml
from research.audit import canonical,sha

class StrictLoader(yaml.SafeLoader):
    def compose_node(self,parent,index):
        if self.check_event(yaml.AliasEvent):raise ValueError('YAML aliases are not permitted')
        return super().compose_node(parent,index)

def mapping(loader,node,deep=False):
    result={}
    for key,value in node.value:
        k=loader.construct_object(key,deep=deep)
        if not isinstance(k,str) or k in result:raise ValueError('YAML mapping keys must be unique strings')
        result[k]=loader.construct_object(value,deep=deep)
    return result
StrictLoader.add_constructor(yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG,mapping)

def load_yaml(path):
    path=Path(path)
    if path.stat().st_size>2_000_000:raise ValueError('Pack member exceeds 2 MB')
    try:return yaml.load(path.read_text(encoding='utf-8-sig'),Loader=StrictLoader)
    except yaml.YAMLError as error:raise ValueError(f'Invalid YAML: {path.name}') from error

def fields(obj,required,optional=()):
    if not isinstance(obj,dict) or not set(required)<=set(obj) or set(obj)-set(required)-set(optional):raise ValueError('Missing/unknown schema fields')

def text(value,name):
    if not isinstance(value,str) or not value.strip():raise ValueError(f'{name} must be nonempty text')
    return value

def member(root,name):
    text(name,'file reference')
    normalized=name.replace('\\','/')
    if Path(normalized).is_absolute() or '..' in normalized.split('/') or ':' in normalized:raise ValueError('Unsafe pack file reference')
    file=(root/normalized).resolve()
    if not file.is_relative_to(root) or not file.is_file():raise ValueError('Missing/out-of-scope pack file')
    return file

@dataclass(frozen=True)
class Pack:
    root: Path
    manifest: dict
    brief: str
    cards: tuple[dict,...]
    poles: dict
    diets: tuple[dict,...]
    members: dict
    digest: str

    @classmethod
    def load(cls,directory):
        root=Path(directory).resolve()
        if not root.is_dir():raise ValueError('Content pack must be a folder')
        files={}
        for p in sorted(root.rglob('*')):
            if p.is_symlink() or (hasattr(p,'is_junction') and p.is_junction()):raise ValueError('Pack links/junctions are forbidden')
            if p.is_file():
                if p.name=='.env' or p.name.startswith('.env.') or p.suffix.lower() in {'.pem','.key','.pfx','.p12'} or '.git' in p.relative_to(root).parts:raise ValueError('Credential/VCS files are not content-pack members')
                if not p.resolve().is_relative_to(root) or p.stat().st_size>2_000_000:raise ValueError('Unsafe/oversized pack member')
                files[p.relative_to(root).as_posix()]=sha(p.read_bytes())
        if sum((root/p).stat().st_size for p in files)>10_000_000:raise ValueError('Pack exceeds 10 MB')
        m=load_yaml(root/'pack.yaml')
        fields(m,{'schema_version','pack_id','version','title','topic','brief','cards','poles','side_order'}, {'diets','provenance','release'})
        if type(m['schema_version'])is not int or m['schema_version']!=1:raise ValueError('Unsupported pack schema version')
        for name in ['pack_id','version','title','topic']:text(m[name],name)
        if 'provenance' in m:member(root,m['provenance'])
        if 'release' in m:
            release=m['release'];fields(release,{'mode','initial','per_round'})
            if release['mode']!='assigned-prefix-v1' or any(type(release[k])is not int or not 1<=release[k]<=50 for k in ['initial','per_round']):raise ValueError('Invalid fixed material release policy')
        brief=text(member(root,m['brief']).read_text(encoding='utf-8-sig'),'brief')
        cards=load_yaml(member(root,m['cards']));poles=load_yaml(member(root,m['poles']))
        fields(poles,{'negative','positive'})
        for k in poles:text(poles[k],k+' pole')
        if poles['negative']==poles['positive']:raise ValueError('Poles must be distinct')
        sides=m['side_order']
        if not isinstance(sides,list) or not sides or any(not isinstance(s,str) or not s for s in sides) or len(set(sides))!=len(sides):raise ValueError('Invalid ordered sides')
        if not isinstance(cards,list) or not cards:raise ValueError('Cards must be a nonempty list')
        ids=set();capacity={s:0 for s in sides}
        for card in cards:
            fields(card,{'id','side','title','text'})
            for k in card:text(card[k],k)
            if card['id'] in ids or card['side'] not in capacity:raise ValueError('Duplicate card ID or unknown side')
            if len(card['text'])>10000:raise ValueError('Card exceeds 10,000 characters')
            ids.add(card['id']);capacity[card['side']]+=1
        diets=m.get('diets',[{'id':'all','counts':dict(capacity)}])
        if not isinstance(diets,list) or not diets:raise ValueError('Invalid information diets')
        diet_ids=set()
        for diet in diets:
            fields(diet,{'id','counts'});text(diet['id'],'diet ID')
            if diet['id'] in diet_ids or not isinstance(diet['counts'],dict) or set(diet['counts'])!=set(sides):raise ValueError('Duplicate/invalid diet')
            diet_ids.add(diet['id'])
            if any(type(n)is not int or not 0<=n<=capacity[s] for s,n in diet['counts'].items()) or not sum(diet['counts'].values()):raise ValueError('Diet exceeds available evidence or is empty')
        return cls(root,m,brief,tuple(cards),poles,tuple(diets),files,sha(files))

    def pick(self,diet_id,agent_id,seed):
        diet=next((d for d in self.diets if d['id']==diet_id),None)
        if diet is None:raise ValueError('Unknown information diet')
        rng=random.Random(f'{seed}-cards-{agent_id}');chosen=[]
        for side in self.manifest['side_order']:
            pool=sorted(c['id'] for c in self.cards if c['side']==side)
            chosen+=rng.sample(pool,diet['counts'][side])
        rng.shuffle(chosen);return chosen

    def material(self,ids,round_num=None):
        by_id={c['id']:c['text'] for c in self.cards}
        if len(set(ids))!=len(ids) or any(cid not in by_id for cid in ids):raise ValueError('Invalid evidence assignment')
        if 'release' not in self.manifest:return {'brief':self.brief,'evidence':[by_id[cid] for cid in ids]}
        if type(round_num)is not int or round_num<0:raise ValueError('Staged pack requires a nonnegative simulation round')
        release=self.manifest['release'];visible=ids[:release['initial']+round_num*release['per_round']]
        return {'brief':self.brief,'evidence':[by_id[cid] for cid in visible],'evidence_ids':list(visible),
                'material_release':{'mode':release['mode'],'round':round_num,'assigned_total':len(ids),'released_total':len(visible)}}

    def copy_to(self,destination):
        destination=Path(destination);destination.mkdir(parents=True,exist_ok=False)
        for name,digest in self.members.items():
            data=(self.root/name).read_bytes()
            if sha(data)!=digest:raise ValueError('Pack changed while copying')
            target=destination/name;target.parent.mkdir(parents=True,exist_ok=True)
            with target.open('xb') as stream:stream.write(data)
        if Pack.load(destination).digest!=self.digest:raise ValueError('Pack snapshot mismatch')

    def describe(self):
        return {'pack_id':self.manifest['pack_id'],'version':self.manifest['version'],'topic':self.manifest['topic'],'sha256':self.digest,'members':self.members,'diets':list(self.diets),'poles':self.poles,
                **({'release':self.manifest['release']} if 'release' in self.manifest else {})}
