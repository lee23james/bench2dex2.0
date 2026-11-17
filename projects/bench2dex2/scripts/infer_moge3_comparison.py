"""Controlled full-frame MoGe v2/v3 inference; frozen human/CAD are read only.

Run in .venv-moge3. Actual v3 sparse refinement is required; no coarse fallback.
"""
import argparse
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import sys
import time
import warnings
os.environ.setdefault('FLEX_GEMM_AUTOTUNE_MODE', 'never')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('OMP_NUM_THREADS', '4')
ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'third_party/MoGe'), str(ROOT / 'third_party/utils3d-moge')]
import cv2
import numpy as np
import torch

OUT = ROOT / 'runs/moge3_depth_comparison'
IMAGES = ROOT / 'runs/hoi_method_comparison/pointmaps'
SNAP = ROOT / 'runs/phone_stand_task_v1/snapshot'


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for b in iter(lambda: stream.read(4*1024*1024), b''):
            h.update(b)
    return h.hexdigest()


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--model', choices=['v2', 'v3'], required=True)
    p.add_argument('--profile', required=True)
    p.add_argument('--tokens', type=int, default=2500)
    p.add_argument('--frames', help='Optional source IDs for smoke test; full run is 80-324')
    p.add_argument('--save-step0', action='store_true')
    a = p.parse_args()
    if a.model == 'v3':
        from moge.model.v3 import MoGeModel
        checkpoint = ROOT / 'weights/moge-3-vitl/model.pt'
        expected = json.loads((OUT / 'model_source.json').read_text())['files'][0]['lfs']['sha256']
    else:
        from moge.model.v2 import MoGeModel
        checkpoint = ROOT / 'weights/moge-2-vitl-normal/model.pt'
        expected = '280741fd09bc3f403ccff9967784c2a391b52d2c0742ae3efdb21d9f90cc1a01'
    actual = sha(checkpoint)
    assert actual == expected, 'Model SHA256 mismatch'
    torch.set_num_threads(4)
    torch.manual_seed(0)
    # Do not silently accept random/uninitialized refiner weights.
    with warnings.catch_warnings():
        warnings.filterwarnings('error', message=r'.*parameter\(s\).*checkpoint.*')
        model = MoGeModel.from_pretrained(str(checkpoint)).eval().to('cuda')
    if a.model == 'v3':
        assert hasattr(model, 'refiner'), 'Actual v3 refiner is required'
    profile = OUT / a.profile
    folder = profile / 'pointmaps'
    folder.mkdir(parents=True, exist_ok=True)
    ids = np.load(SNAP / 'hands.npz')['frame_indices']
    if a.frames:
        requested = [int(x) for x in a.frames.split(',')]
        assert set(requested).issubset(set(ids.tolist()))
        ids = np.array(requested)
    manifest_path = profile / 'inference.json'
    identity = {'model': a.model, 'profile': a.profile, 'weights_sha256': actual,
                'num_tokens': a.tokens, 'refine_steps': 3 if a.model == 'v3' else 0,
                'force_projection': False, 'use_fp16': True, 'apply_mask': True,
                'fov_prior': None, 'save_step0': a.save_step0,
                'rgb_source': str(IMAGES), 'hands_sha256': sha(SNAP / 'hands.npz')}
    old = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}
    if old:
        assert old['identity'] == identity, 'Cannot resume a different model/inference configuration'
    manifest = {'identity': identity, 'frames': old.get('frames', {}),
                'versions': {n: importlib.metadata.version(n) for n in ['torch', 'numpy', 'triton', 'flex-gemm']},
                'flex_gemm_autotune': os.environ['FLEX_GEMM_AUTOTUNE_MODE']}
    for f in ids:
        f = int(f)
        output = folder / f'{f:06d}_pointmap.npy'
        if str(f) in manifest['frames'] and output.exists():
            continue
        image_path = IMAGES / f'{f:06d}.png'
        rgb = cv2.cvtColor(cv2.imread(str(image_path)), cv2.COLOR_BGR2RGB)
        assert rgb.shape == (540, 960, 3)
        tensor = torch.from_numpy(rgb).permute(2, 0, 1).to('cuda', torch.float32)/255
        torch.cuda.reset_peak_memory_stats()
        kwargs = dict(num_tokens=a.tokens, force_projection=False, apply_mask=True, use_fp16=True)
        if a.model == 'v3':
            kwargs.update(refine_steps=3, return_per_step=a.save_step0)
        start = time.monotonic()
        with torch.inference_mode():
            predicted = model.infer(tensor, **kwargs)
        torch.cuda.synchronize()
        elapsed = time.monotonic()-start
        points = predicted['points'].float().cpu().numpy()
        valid = predicted['mask'].cpu().numpy().astype(bool) & np.isfinite(points).all(-1) & (points[..., 2] > 0)
        assert points.shape == (540, 960, 3)
        K = predicted['intrinsics'].float().cpu().numpy()*np.array([[960, 960, 960], [540, 540, 540], [1, 1, 1]])
        np.save(output, points)
        np.save(folder / f'{f:06d}_intrinsics.npy', K)
        np.save(folder / f'{f:06d}_valid.npy', valid)
        coarse = None
        if a.save_step0:
            coarse_folder = OUT / f'{a.profile}_step0' / 'pointmaps'
            coarse_folder.mkdir(parents=True, exist_ok=True)
            coarse = predicted['points_per_step'][0].float().cpu().numpy()
            coarse_K = predicted['intrinsics_per_step'][0].float().cpu().numpy()*np.array([[960, 960, 960], [540, 540, 540], [1, 1, 1]])
            np.save(coarse_folder / f'{f:06d}_pointmap.npy', coarse)
            np.save(coarse_folder / f'{f:06d}_intrinsics.npy', coarse_K)
        common_coarse = valid & np.isfinite(coarse).all(-1) if coarse is not None else None
        manifest['frames'][str(f)] = {'image_sha256': sha(image_path), 'inference_s': elapsed,
                                      'focal_px': float(K[0, 0]), 'valid_fraction': float(valid.mean()),
                                      'peak_gpu_gib': torch.cuda.max_memory_allocated()/1024**3,
                                      'refiner_change_mm_mean': float(np.mean(np.linalg.norm(points[common_coarse]-coarse[common_coarse], axis=-1))*1000) if coarse is not None and common_coarse.any() else None}
        manifest_path.write_text(json.dumps(manifest, indent=2))
        print(a.profile, f, f'{elapsed:.3f}s', f'GPU {manifest["frames"][str(f)]["peak_gpu_gib"]:.2f}GiB', flush=True)
        del predicted, tensor
    manifest['complete_requested_frames'] = ids.tolist()
    manifest['weights_checked_sha256'] = actual
    manifest_path.write_text(json.dumps(manifest, indent=2))


if __name__ == '__main__':
    main()
