"""Run the unchanged official alignment CLI on a posed-CAD frame.

Validates the adapted per-frame orchestration against the actual upstream main,
including source frame indexing, mesh preprocessing and both anchor hands.
"""
import contextlib
import json
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import cv2
import trimesh
from scipy.spatial.transform import Rotation
from compare_hoi_methods import OUT, SNAP, geometry, hands, official_module, object_parts, base_transform, save


def main():
    official, source = official_module()
    track, design, fk, parts = geometry()
    f = 200
    folder = OUT / 'official_validation_inputs'
    folder.mkdir(exist_ok=True, parents=True)
    C = track['camera_T_world'][f] @ base_transform(track['base_pose_world'][f])
    mesh = trimesh.util.concatenate([m for _, m in object_parts(track, f, parts, fk, design)])
    mesh.apply_transform(np.linalg.inv(C))
    mesh.export(folder / 'posed_stand.obj', digits=17)
    q = Rotation.from_matrix(C[:3, :3]).as_quat()[[3, 0, 1, 2]]
    layout = {'objects': [{'frame_index': f, 'local_to_scene': {'translation_camera_frame': C[:3, 3].tolist(), 'quat_wxyz_camera_frame': q.tolist(), 'scale': [1, 1, 1]}}]}
    save(folder / 'layout.json', layout)
    masks = np.load(SNAP / 'masks.npz')
    mask = masks['masks'][np.flatnonzero(masks['frame_indices'] == f)[0]]
    maskdir = folder / 'masks' / f'frame_{f:06d}_masks'
    maskdir.mkdir(parents=True, exist_ok=True)
    for s, name in enumerate(['left_hand_0', 'right_hand_0', 'stand']):
        cv2.imwrite(str(maskdir / f'{name}.png'), mask[s].astype('uint8') * 255)
    pm, K = official.load_pointmap_and_intrinsics(str(OUT / 'pointmaps'), f)
    loaded = trimesh.load_mesh(folder / 'posed_stand.obj')
    rows = {}
    for stage in ['native', 'current']:
        z = hands(stage)
        k = int(np.flatnonzero(z['frame_indices'] == f)[0])
        data = {}
        for s, side in enumerate(['left', 'right']):
            v = np.full((410, 778, 3), np.nan, np.float32)
            v[z['frame_indices']] = z['vertices_camera_m'][:, s]
            data[f'{side}_vertices'] = v
            data[f'{side}_faces'] = z[f'faces_{side}']
        handfile = folder / f'{stage}_hands.npz'
        np.savez_compressed(handfile, **data)
        for s, side in enumerate(['left', 'right']):
            output = folder / f'{stage}_{side}_official.json'
            args = SimpleNamespace(layout_json=str(folder / 'layout.json'), mesh=str(folder / 'posed_stand.obj'), scale=1.,
                                   pointmap_dir=str(OUT / 'pointmaps'), mask_dir=str(folder / 'masks'), mask_name='stand',
                                   hand_meshes=str(handfile), anchor_hand=side, output=str(output), ref_frame=None,
                                   min_mask_pixels=100, viz_dir=None, frames_dir=None)
            official.parse_args = lambda: args
            with (folder / f'{stage}_{side}.log').open('w') as log, contextlib.redirect_stdout(log):
                official.main()
            result = json.loads(output.read_text())['translation_scale_optimization']['per_frame'][0]
            fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
            hits, u, v = official.raycast_first_hits(z['vertices_camera_m'][k, s], z[f'faces_{side}'], mask[s], fx, fy, cx, cy, rng=np.random.default_rng(0))
            h, hp = hits.mean(0), pm[v, u].mean(0)
            target = h + h[2]/hp[2] * (pm[mask[2]].mean(0)-hp)
            rotated = np.array(loaded.vertices) @ official.get_rot_matrix(q).T
            uo, vo = official.project_to_pixels(rotated+C[:3, 3], fx, fy, cx, cy, pm.shape[1], pm.shape[0])
            centroid = rotated[mask[2][vo, uo]].mean(0)
            expected = official.compute_optimal_scale(centroid, C[:3, 3], target)
            diff = abs(expected-result['translation_scale'])
            assert diff < 1e-9, (stage, side, diff)
            rows[f'{stage}_{side}'] = {'official_translation_scale': result['translation_scale'], 'adapter_formula_scale': float(expected), 'abs_difference': float(diff), 'front_surface_rays': len(hits)}
    save(OUT / 'official_cli_equivalence.json', {'source_frame': f, 'strict_intrinsics': True, 'joint_pose_baked_into_cad': True, 'comparisons': rows, 'passed': True})
    print(json.dumps(rows, indent=2))


if __name__ == '__main__':
    main()
