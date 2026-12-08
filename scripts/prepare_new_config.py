"""Create a portable configuration for a NEW run, without inference."""
from pathlib import Path
import hashlib
import json

ROOT = Path(__file__).resolve().parents[1]
source = ROOT / 'src/examples/research500x5.json'
design = ROOT / 'src/examples/locked_design.json'
config = json.loads(source.read_text(encoding='utf-8'))
assert hashlib.sha256(design.read_bytes()).hexdigest() == config['simulation']['study']['design_sha256']
config['simulation']['study']['design_file'] = str(design.resolve())
target = source.with_name('research500x5.portable.json')
if target.exists():
    raise SystemExit('Portable config already exists; inspect it before replacing it.')
target.write_text(json.dumps(config, indent=2), encoding='utf-8')
print(target)
