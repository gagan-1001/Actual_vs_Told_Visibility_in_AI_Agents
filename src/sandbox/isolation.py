"""Static project-local import boundary for the prospective simulation runtime."""
import ast
from pathlib import Path

ENTRYPOINTS=('sandbox.debate','sandbox.debate_cli','sandbox.roster','sandbox.debate_observations','sandbox.debate_inference','sandbox.grounding','sandbox.stages','sandbox.transcripts')
FORBIDDEN={'analysis','stance_scorer','human_validation','evaluation'}

def check(root,entrypoints=ENTRYPOINTS):
    root=Path(root);visited=set();pending=list(entrypoints)
    def local(name):
        file=root.joinpath(*name.split('.')).with_suffix('.py')
        if file.is_file():return file
        file=root.joinpath(*name.split('.'))/'__init__.py'
        return file if file.is_file() else None
    while pending:
        name=pending.pop()
        if name.split('.')[0] in FORBIDDEN:raise ValueError(f'Simulation imports forbidden evaluator/analysis module: {name}')
        if name in visited:continue
        file=local(name)
        if file is None:continue
        visited.add(name);tree=ast.parse(file.read_text(encoding='utf-8-sig'))
        for node in ast.walk(tree):
            if isinstance(node,ast.Import):pending.extend(n.name for n in node.names)
            elif isinstance(node,ast.ImportFrom):
                base=node.module or ''
                if node.level:
                    parts=name.split('.')[:-node.level];base='.'.join([*parts,base]).strip('.')
                if base:pending.append(base)
                for imported in node.names:
                    candidate=base+'.'+imported.name
                    if local(candidate):pending.append(candidate)
            elif isinstance(node,ast.Call) and isinstance(node.func,ast.Name) and node.func.id in {'__import__','eval','exec'}:
                if node.func.id in {'eval','exec'}:raise ValueError(f'Dynamic execution in simulation dependency: {name}')
                if not node.args or not isinstance(node.args[0],ast.Constant) or not isinstance(node.args[0].value,str):raise ValueError('Nonliteral dynamic import in simulation runtime')
                pending.append(node.args[0].value)
    return sorted(visited)
