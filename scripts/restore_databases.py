"""Losslessly restore archived gzip databases, verifying existing files."""
from pathlib import Path
import gzip
import hashlib
import shutil

ROOT = Path(__file__).resolve().parents[1]


def sha_stream(stream):
    h = hashlib.sha256()
    for b in iter(lambda: stream.read(1024 * 1024), b''):
        h.update(b)
    return h.hexdigest()


def main():
    for source in sorted((ROOT / 'data/run').rglob('*.db.gz')):
        target = source.with_suffix('')
        with gzip.open(source, 'rb') as stream:
            expected = sha_stream(stream)
        if target.exists():
            with target.open('rb') as stream:
                if sha_stream(stream) != expected:
                    raise SystemExit('Refusing to overwrite different database: ' + str(target))
            print('Already restored:', target.relative_to(ROOT))
            continue
        # Exclusive creation avoids clobbering a concurrent restoration.
        with gzip.open(source, 'rb') as src, target.open('xb') as dst:
            shutil.copyfileobj(src, dst)
        with target.open('rb') as stream:
            if sha_stream(stream) != expected:
                raise SystemExit('Restored hash mismatch: ' + str(target))
        print('Restored:', target.relative_to(ROOT))


if __name__ == '__main__':
    main()
