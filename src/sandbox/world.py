"""Version the supplied world verbatim; do not generate evidence."""
from dataclasses import dataclass
from pathlib import Path
from research.audit import sha

@dataclass(frozen=True)
class World:
    raw: str
    sha256: str
    background: str
    cards: tuple[tuple[str,str],...]

    @classmethod
    def load(cls,path):
        from context_pack import load_pack
        data=Path(path).read_bytes();pack=load_pack(str(path))
        return cls(data.decode('utf-8'),sha(data),pack['background'],tuple((k,v['text']) for k,v in pack['cards'].items()))

    def context(self,card_ids):
        cards=dict(self.cards)
        if len(set(card_ids))!=len(card_ids) or any(cid not in cards for cid in card_ids):raise ValueError('Unknown/duplicate evidence card; no substitutions permitted')
        # Keep the existing context block's byte-for-byte layout.
        from context_pack import context_block
        return context_block({'background':self.background,'cards':{k:{'text':v} for k,v in self.cards}},list(card_ids))

    def record(self):
        return {'raw':self.raw,'sha256':self.sha256,'background':self.background,'cards':[list(x) for x in self.cards]}
