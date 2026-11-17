"""Independent source snapshots and requirements; never import old environments."""
from pathlib import Path
import json
import shutil
import hashlib

ROOT = Path(__file__).resolve().parents[1]
OLD = Path('/home/guagua/adadex-hoi')
sources = ['sam-3d-objects', 'FoundationPose', 'pytorch3d', 'dinov2', 'utils3d']
manifest = {}
for name in sources:
    src, dst = OLD/'third_party'/name, ROOT/'third_party'/name
    if not dst.exists():
        shutil.copytree(src, dst, ignore=shutil.ignore_patterns(
            '.git', '__pycache__', '*.so', '*.o', '*.egg-info', 'build', 'checkpoints', 'weights', '.pytest_cache'))
    files = {}
    for p in dst.rglob('*'):
        if p.is_file():
            files[str(p.relative_to(dst))] = hashlib.sha256(p.read_bytes()).hexdigest()
    manifest[name] = {'source_snapshot': str(src), 'destination': str(dst), 'files_sha256': files}
(ROOT/'envs/object_source_snapshots.json').write_text(json.dumps(manifest, indent=2))
lines = (OLD/'envs/object_resolved.txt').read_text().splitlines()
exclude = ['common ', 'moge ', 'utils3d ', 'pytorch3d ', 'nvdiffrast ', 'kaolin==']
lines = [s for s in lines if s and not any(s.startswith(x) for x in exclude)]
(ROOT/'envs/object_revision_requirements.txt').write_text('\n'.join(lines)+'\n')
print('Independent source snapshots and dependency list written')
