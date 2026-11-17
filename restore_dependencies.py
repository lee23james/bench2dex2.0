#!/usr/bin/env python3
"""Clone pinned third-party source repositories and apply recorded local patches."""
import argparse
import json
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parent


def run(*args, cwd=None):
    subprocess.run(args, cwd=cwd, check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--project', required=True, choices=['bench2dex2', 'omnihoi-recon', 'adadex-hoi'])
    parser.add_argument('--target', type=Path, default=Path.home())
    args = parser.parse_args()
    entries = json.loads((ROOT / 'metadata/dependencies.json').read_text())
    entries = sorted((x for x in entries if x['path'].startswith(args.project + '/')),
                     key=lambda x: len(Path(x['path']).parts))
    for entry in entries:
        if '..' in Path(entry['path']).parts or Path(entry['path']).is_absolute():
            raise RuntimeError('Unsafe dependency path')
        dest = args.target.expanduser().resolve() / entry['path']
        if dest.is_symlink() or dest.exists() and any(dest.iterdir()):
            raise RuntimeError(f'Dependency already exists; inspect before retrying: {dest}')
        urls = [line.split('\t', 1)[1].removesuffix(' (fetch)')
                for line in entry['remotes'] if line.startswith('origin\t') and line.endswith(' (fetch)')]
        if not urls or not entry.get('head'):
            raise RuntimeError(f'Missing source provenance: {entry["path"]}')
        dest.parent.mkdir(parents=True, exist_ok=True)
        run('git', 'clone', '--no-checkout', urls[0], str(dest))
        run('git', 'checkout', '--detach', entry['head'], cwd=dest)
        if entry.get('patch'):
            patch = ROOT / entry['patch']
            run('git', 'apply', '--check', str(patch), cwd=dest)
            run('git', 'apply', str(patch), cwd=dest)
    print(f'Restored {len(entries)} pinned source repositories; no weights or environments installed.')


if __name__ == '__main__':
    main()
