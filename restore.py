#!/usr/bin/env python3
"""Verify and restore this migration snapshot using only Python and Git."""
import argparse
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import shutil
import subprocess
import tarfile
import tempfile

ROOT = Path(__file__).resolve().parent
OLD_HOME = '/home/guagua'


def read(name):
    return json.loads((ROOT / 'metadata' / name).read_text())


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(4 * 1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def relative(name):
    path = PurePosixPath(name)
    if path.is_absolute() or '..' in path.parts:
        raise ValueError(f'Unsafe archive path: {name}')
    return Path(*path.parts)


def run(*args, cwd=None):
    subprocess.run(args, cwd=cwd, check=True, stdout=subprocess.DEVNULL)


def origin(repo):
    for line in repo['remotes']:
        if line.startswith('origin\t') and line.endswith(' (fetch)'):
            return line.split('\t', 1)[1].removesuffix(' (fetch)')
    return None


def clone_revision(repo, target):
    dest = target / relative(repo['path'])
    url = origin(repo)
    if not url or not repo.get('head'):
        return
    if dest.is_symlink() or dest.exists() and any(dest.iterdir()):
        raise RuntimeError(f'Refuse to replace dependency directory: {dest}')
    dest.parent.mkdir(parents=True, exist_ok=True)
    run('git', 'clone', '--no-checkout', url, str(dest))
    run('git', 'checkout', '--detach', repo['head'], cwd=dest)
    patch = repo.get('patch')
    if patch:
        run('git', 'apply', '--check', str(ROOT / patch), cwd=dest)
        run('git', 'apply', str(ROOT / patch), cwd=dest)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--target', type=Path, default=Path.home(),
                        help='New project parent; existing project directories are refused')
    parser.add_argument('--verify-only', action='store_true',
                        help='Check every source/artifact hash without restoring')
    parser.add_argument('--with-dependencies', action='store_true',
                        help='Also clone pinned upstream/third-party sources (requires network/auth)')
    args = parser.parse_args()
    target = args.target.expanduser().resolve()
    files = read('files.json')
    repos = read('repositories.json')
    sources = [x for x in files if x['storage'].startswith('projects/')]
    assets = [x for x in files if x['storage'] == 'artifacts']

    for item in read('payload_checksums.json'):
        path = ROOT / relative(item['path'])
        if not path.is_file() or digest(path) != item['sha256']:
            raise RuntimeError(f'Payload integrity failed: {path}')
    print('All migration payload checksums passed.', flush=True)
    for item in sources:
        if digest(ROOT / relative(item['storage'])) != item['sha256']:
            raise RuntimeError(f'Source integrity failed: {item["path"]}')

    with tempfile.TemporaryDirectory(prefix='research-migration-') as temp:
        staging = Path(temp)
        archive = staging / 'artifacts.tar.gz'
        archive_info = read('artifact_archive.json')
        with archive.open('wb') as output:
            for part in archive_info['parts']:
                source = ROOT / relative(part['path'])
                if digest(source) != part['sha256']:
                    raise RuntimeError(f'Archive part checksum mismatch: {source}')
                with source.open('rb') as f:
                    shutil.copyfileobj(f, output)
        if digest(archive) != archive_info['archive_sha256']:
            raise RuntimeError('Combined archive checksum mismatch')
        extracted = staging / 'extracted'
        expected = {x['path']: x for x in assets}
        seen = set()
        with tarfile.open(archive, 'r:gz') as tf:
            for member in tf:
                rel = relative(member.name)
                if member.name not in expected or member.name in seen:
                    raise RuntimeError(f'Unexpected/duplicate archive member: {member.name}')
                dest = extracted / rel
                dest.parent.mkdir(parents=True, exist_ok=True)
                if member.islnk():
                    if member.linkname not in seen:
                        raise RuntimeError(f'Invalid hard link: {member.name}')
                    os.link(extracted / relative(member.linkname), dest)
                elif member.isfile():
                    with tf.extractfile(member) as source, dest.open('wb') as output:
                        shutil.copyfileobj(source, output)
                else:
                    raise RuntimeError(f'Unsupported archive member: {member.name}')
                dest.chmod(member.mode & 0o777)
                if digest(dest) != expected[member.name]['sha256']:
                    raise RuntimeError(f'Artifact integrity failed: {member.name}')
                seen.add(member.name)
        if seen != set(expected):
            raise RuntimeError('Archive is missing manifest entries')
        print(f'Verified {len(sources)} source files and {len(assets)} artifacts.', flush=True)
        if args.verify_only:
            return

        all_paths = [x['path'] for x in files] + list(read('symlinks.json'))
        owned_roots = set()
        for name in all_paths:
            parts = relative(name).parts
            owned_roots.add(Path(*parts[:3]) if parts[0] == 'Documents' else Path(parts[0]))
        for name in owned_roots:
            dest = target / name
            if dest.exists() or dest.is_symlink():
                raise RuntimeError(f'Refuse to overwrite existing project: {dest}')
            for parent in dest.parents:
                if parent == target:
                    break
                if parent.is_symlink():
                    raise RuntimeError(f'Refuse symlinked project parent: {parent}')
        target.mkdir(parents=True, exist_ok=True)
        # Bundles retain original history and branches without needing GitHub access.
        for repo in repos:
            if not repo.get('bundle'):
                continue
            dest = target / relative(repo['path'])
            dest.parent.mkdir(parents=True, exist_ok=True)
            run('git', 'clone', '--branch', repo['branch'], str(ROOT / repo['bundle']), str(dest))
            url = origin(repo)
            if url:
                run('git', 'remote', 'set-url', 'origin', url, cwd=dest)
        for item in files:
            dest = target / relative(item['path'])
            dest.parent.mkdir(parents=True, exist_ok=True)
            source = ROOT / relative(item['storage']) if item['storage'].startswith('projects/') else extracted / relative(item['path'])
            shutil.copy2(source, dest)
        for repo in repos:
            dest = target / relative(repo['path'])
            for name in repo['deleted']:
                p = dest / relative(name)
                if p.is_file() or p.is_symlink():
                    p.unlink()
            if repo['restore_mode'] == 'snapshot' and not repo.get('head'):
                run('git', 'init', '-b', 'codex/migrated-20261117', str(dest))
            if repo.get('index_patch'):
                run('git', 'apply', '--cached', str(ROOT / repo['index_patch']), cwd=dest)
        if args.with_dependencies:
            for repo in repos:
                if repo['restore_mode'] != 'clone_and_patch':
                    continue
                patch = ROOT / 'metadata/patches' / (repo['path'].replace('/', '__') + '.patch')
                repo['patch'] = str(patch.relative_to(ROOT)) if patch.exists() else None
                clone_revision(repo, target)
            for repo in read('dependencies.json'):
                clone_revision(repo, target)
        broken = []
        for name, link in read('symlinks.json').items():
            dest = target / relative(name)
            dest.parent.mkdir(parents=True, exist_ok=True)
            if dest.exists() or dest.is_symlink():
                dest.unlink()
            if link.startswith(OLD_HOME + '/'):
                link = str(target) + link[len(OLD_HOME):]
            dest.symlink_to(link)
            if not dest.exists():
                broken.append(str(dest))
        # Check restored files, not just the compressed transport archive.
        for item in files:
            if digest(target / relative(item['path'])) != item['sha256']:
                raise RuntimeError(f'Restored content mismatch: {item["path"]}')
        print(f'Restored and verified all files under {target}.')
        if broken:
            print('Unresolved optional symlinks:', *broken, sep='\n')
        print('Absolute paths inside experimental configs still reference /home/guagua.')
        print('Keep the same username/layout, or explicitly adapt paths before running experiments.')


if __name__ == '__main__':
    main()
