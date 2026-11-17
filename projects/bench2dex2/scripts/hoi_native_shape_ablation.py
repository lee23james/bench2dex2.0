"""Isolate median-shape substitution using independent official MANO hands.

Run in .venv-hawor with the existing CUDA LD_LIBRARY_PATH, not the vision env.
Does not rerun the detector/network or change the frozen reference.
"""
import os
from pathlib import Path
import sys
import json
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
REPO = ROOT / 'third_party/do-as-i-do/reconstruction/modules/HaWoR'
SOURCE = ROOT / 'runs/articulated_temporal_reprocess/hawor'
OUT = ROOT / 'runs/hoi_method_comparison'
for key, value in [('bool', bool), ('int', int), ('float', float), ('complex', complex), ('object', object), ('str', str), ('unicode', str)]:
    if key not in np.__dict__:
        setattr(np, key, value)
os.chdir(REPO)
sys.path.insert(0, str(REPO))
from hawor.utils.process import run_mano, run_mano_left
from lib.eval_utils.custom_utils import load_slam_cam


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    native = dict(np.load(SOURCE / 'upstream_meshes_camera.npz'))
    ids = native['frame_indices']
    state = torch.load(SOURCE / 'infiller_result.pt', map_location='cpu', weights_only=False)
    R, t, _, _ = load_slam_cam(str(SOURCE / 'SLAM/hawor_slam_w_scale_0_410.npz'))
    vs, js, report = [], [], {}
    for s, side in enumerate(['left', 'right']):
        fn = run_mano_left if s == 0 else run_mano
        trans, root, pose, beta = [state[k][s, ids] for k in ['trans', 'rot', 'hand_pose', 'betas']]
        def forward(b):
            with torch.inference_mode():
                obj = fn(trans[None], root[None], pose[None], betas=b[None])
            v, j = obj['vertices'][0].cpu(), obj['joints'][0].cpu()
            return (torch.einsum('nij,nvj->nvi', R[ids], x) + t[ids, None] for x in [v, j])
        raw_v, raw_j = forward(beta)
        error = float(np.max(np.abs(raw_v.numpy() - native[f'{side}_vertices_camera_m'])))
        assert error < 1e-6, (side, error)
        fixed_beta = beta.median(dim=0).values[None].expand_as(beta)
        v, j = forward(fixed_beta)
        # Match the adapter's camera-wrist anchoring to isolate shape alone.
        shift = torch.tensor(native[f'{side}_joints_camera_m'][:, 0]) - j[:, 0]
        v, j = (v + shift[:, None]).numpy(), (j + shift[:, None]).numpy()
        native[f'{side}_vertices_camera_m'] = v
        native[f'{side}_joints_camera_m'] = j
        native[f'{side}_betas'] = fixed_beta.numpy()
        vs.append(v)
        js.append(j)
        report[side] = {'original_native_roundtrip_max_coordinate_error_m': error}
    native['vertices_camera_m'] = np.stack(vs, 1)
    native['joints_camera_m'] = np.stack(js, 1)
    native['valid'] = np.isfinite(native['vertices_camera_m']).all((2, 3))
    for s, side in enumerate(['left', 'right']):
        for key, values in [('vertices', native['vertices_camera_m'][:, s]), ('joints', native['joints_camera_m'][:, s])]:
            uvw = np.einsum('nij,nvj->nvi', native['camera_K'], values)
            native[f'{side}_{key}_image_xy_px'] = uvw[..., :2]/uvw[..., 2:]
        native.pop(f'{side}_translation_camera_m', None)
    native['joints_image_xy_px'] = np.stack([native[f'{s}_joints_image_xy_px'] for s in ['left', 'right']], 1)
    native['bundle_contract'] = np.array('Independent MANO geometry ablation; legacy detector auxiliary fields are not new measurements; no latent optimizer translation contract.')
    np.savez_compressed(OUT / 'native_median_shape.npz', **native)
    (OUT / 'native_shape_provenance.json').write_text(json.dumps(report, indent=2))
    print(report)


if __name__ == '__main__':
    main()
