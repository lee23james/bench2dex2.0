"""Execute official Do As I Do get_pointmap_dir.run_pointmap with MoGe v1.

Uses the upstream depth-model target from pipeline.yaml and original inference
wrapper. Only redirects the checkpoint to the verified local official download.
"""
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'runs/hoi_method_comparison'
RECON = ROOT / 'third_party/do-as-i-do/reconstruction'
sys.path[:0] = [str(ROOT / 'third_party/MoGe'), str(ROOT / 'third_party/utils3d-moge'), str(RECON / 'modules/Fast-SAM3D')]
os.environ['SAM3D_REPO_ROOT'] = str(RECON / 'modules/Fast-SAM3D')
import cv2
import numpy as np
import torch
from hydra.utils import instantiate
from omegaconf import OmegaConf


def main():
    torch.set_num_threads(4)
    checkpoint = ROOT / 'weights/moge-v1/model.pt'
    expected = json.loads((OUT / 'moge_model_source.json').read_text())['files'][0]['lfs']['sha256']
    actual = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    assert actual == expected, 'MoGe v1 official checkpoint SHA256 mismatch'
    cfg = OmegaConf.load(RECON / 'modules/Fast-SAM3D/checkpoints/hf/pipeline.yaml')
    cfg.depth_model.model.pretrained_model_name_or_path = str(checkpoint)
    depth_model = instantiate(cfg.depth_model, device='cuda')
    source_script = RECON / 'scripts/get_pointmap_dir.py'
    spec = importlib.util.spec_from_file_location('official_pointmaps', source_script)
    official = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(official)
    folder = OUT / 'pointmaps'
    folder.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(str(ROOT / 'runs/phone_stand_task_v1/snapshot/source.mov'))
    ids = np.load(ROOT / 'runs/phone_stand_task_v1/snapshot/hands.npz')['frame_indices']
    K = []
    for f in ids:
        image = folder / f'{f:06d}.png'
        pointmap = folder / f'{f:06d}_pointmap.npy'
        if not image.exists():
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(f))
            ok, pixels = cap.read()
            assert ok, f
            cv2.imwrite(str(image), pixels)
        if not pointmap.exists():
            official.run_pointmap(depth_model, str(image), str(pointmap), 'npy')
        points = np.load(pointmap, mmap_mode='r')
        assert points.shape == (540, 960, 3)
        K.append(np.load(folder / f'{f:06d}_intrinsics.npy'))
        if (int(f) - 80) % 20 == 0:
            print('OFFICIAL MOGE V1', int(f), flush=True)
    cap.release()
    (OUT / 'pointmap_provenance.json').write_text(json.dumps({
        'method': 'Original get_pointmap_dir.run_pointmap + original sam3d MoGe depth wrapper',
        'model': 'Ruicheng/moge-vitl (v1)', 'weights_sha256': actual,
        'frames': ids.tolist(), 'force_projection': False, 'num_tokens': 'model default 2500',
        'official_script_sha256': hashlib.sha256(source_script.read_bytes()).hexdigest(),
        'focal_px_median_p05_p95': np.percentile(np.array(K)[:, 0, 0], [50, 5, 95]).tolist(),
        'frozen_geometry_camera_K': np.load(ROOT / 'runs/phone_stand_task_v1/snapshot/hands.npz')['camera_K'][0].tolist(),
        'camera_note': 'V1 intrinsics differ from existing HaWoR/CAD calibration. Both strict upstream and shared-camera ray tests must be reported.'
    }, indent=2))


if __name__ == '__main__':
    main()
