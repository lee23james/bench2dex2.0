"""Record actual independent environment, source adaptations and local weight hashes."""
import difflib
import json
import os
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
import torch
from omnihoi_recon.common import sha256,save_json


def main():
    old=Path('/home/guagua/adadex-hoi')
    source=ROOT/'third_party/FoundationPose'
    changed=['mycpp/CMakeLists.txt','bundlesdf/mycuda/setup.py','bundlesdf/mycuda/common.cu','estimater.py']
    patches=[];files={}
    for name in changed:
        src=old/'third_party/FoundationPose'/name;dst=source/name
        files[name]={'snapshot_source_sha256':sha256(src),'current_sha256':sha256(dst)}
        patches.extend(difflib.unified_diff(src.read_text().splitlines(True),dst.read_text().splitlines(True),
            fromfile='original_snapshot/'+name,tofile='independent_revision/'+name))
    (ROOT/'envs/object_revision_patches.diff').write_text(''.join(patches))
    weight_paths=[old/'weights/dinov2/dinov2_vitl14_reg4_pretrain.pth']
    weight_paths.extend(sorted((old/'weights/foundationpose').glob('*/*')))
    weight_paths.extend(sorted((old/'third_party/sam-3d-objects/checkpoints/hf').glob('*')))
    weights={str(p):{'bytes':p.stat().st_size,'sha256':sha256(p)} for p in weight_paths if p.is_file()}
    import pytorch3d._C,common,utils3d,moge
    import importlib.metadata
    versions={n:importlib.metadata.version(n) for n in ['torch','torchvision','numpy','pytorch3d','nvdiffrast','kaolin','utils3d','moge']}
    save_json(ROOT/'envs/object_runtime_audit.json',{'python':sys.version,'python_executable':sys.executable,
        'versions':versions,'CUDA_toolkit_for_build':'/home/guagua/bench2dex2/.cuda-build',
        'read_only_Boost_Eigen_native_toolkit':str(old/'.native'),'old_venv_imported':False,
        'extensions':{'pytorch3d':pytorch3d._C.__file__,'FoundationPose_common':common.__file__,
                      'FoundationPose_mycpp':[str(p) for p in (source/'mycpp/build').glob('*.so')]},
        'source_adaptations':files,'weight_files':weights,
        'note':'Hashes record local licensed inputs actually used; HF revision fields in generation report are references, not proof every local file matches upstream.'})
    print('Audited independent object environment,',len(weights),'local weight/config files',flush=True)

if __name__=='__main__':main()
