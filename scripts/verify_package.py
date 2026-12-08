"""Verify every distributed file recorded in the submission manifest."""
from pathlib import Path
import hashlib
import json

ROOT = Path(__file__).resolve().parents[1]


def main():
    records = json.loads((ROOT / 'provenance/submission_manifest.json').read_text())
    for row in records:
        p = ROOT / row['path']
        if not p.is_file() or hashlib.sha256(p.read_bytes()).hexdigest() != row['sha256']:
            raise SystemExit('Missing or modified submission file: ' + row['path'])
    print(f'PASS: {len(records)} distributed files match SHA-256 manifest.')


if __name__ == '__main__':
    main()
