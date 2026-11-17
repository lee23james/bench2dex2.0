#!/usr/bin/env python3
"""Verify and export source, reports and small experiment inputs; no model download."""
import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath
import shutil

ROOT = Path(__file__).resolve().parent


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for data in iter(lambda: stream.read(4 * 1024 * 1024), b''):
            h.update(data)
    return h.hexdigest()


def relative(name):
    path = PurePosixPath(name)
    if path.is_absolute() or '..' in path.parts:
        raise ValueError(name)
    return Path(*path.parts)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--target', type=Path, default=Path.home())
    parser.add_argument('--verify-only', action='store_true')
    args = parser.parse_args()
    manifest = json.loads((ROOT / 'metadata/payload_checksums.json').read_text())
    for item in manifest:
        path = ROOT / relative(item['path'])
        if not path.is_file() or digest(path) != item['sha256']:
            raise RuntimeError(f'Checksum mismatch: {path}')
    print(f'Verified {len(manifest)} files.')
    if args.verify_only:
        return
    target = args.target.expanduser().resolve()
    sources = [x for x in manifest if x['path'].startswith('projects/')]
    names = [relative(x['path']).relative_to('projects') for x in sources]
    roots = {Path(*x.parts[:3]) if x.parts[0] == 'Documents' else Path(x.parts[0]) for x in names}
    for name in roots:
        dest = target / name
        if dest.exists() or dest.is_symlink():
            raise RuntimeError(f'Refuse to overwrite existing project: {dest}')
        if any(p.is_symlink() for p in dest.parents if p != target):
            raise RuntimeError(f'Symlinked destination parent: {dest}')
    for item, name in zip(sources, names):
        dest = target / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT / item['path'], dest)
        if digest(dest) != item['sha256']:
            raise RuntimeError(f'Export checksum mismatch: {dest}')
    print(f'Exported and verified {len(sources)} files under {target}.')
    print('Environments, pretrained weights and datasets are installed separately; see REPRODUCE.md.')


if __name__ == '__main__':
    main()
