"""Run the official Do As I Do GeoCalib aggregation and audit frozen coordinates.

GeoCalib's vector is UP in OpenCV camera coordinates (zero roll/pitch: 0,-1,0).
The saved transform maps the complete frozen world into a gravity-aligned world;
it must be applied to hands, CAD base, floor AND camera extrinsics together.
"""
import argparse
import importlib.util
import json
import hashlib
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, default=ROOT / 'runs/gravity_audit')
    args = parser.parse_args()
    out = args.output
    frames_dir = out / 'frames'
    frames_dir.mkdir(parents=True, exist_ok=True)
    source = ROOT / 'runs/phone_stand_task_v1/snapshot/source.mov'
    if not list(frames_dir.glob('*.jpg')):
        import cv2
        cap = cv2.VideoCapture(str(source))
        count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        for f in np.rint(np.linspace(0, count - 1, 32)).astype(int):
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(f))
            ok, image = cap.read()
            if not ok:
                raise RuntimeError(f'Cannot extract source frame {f}')
            cv2.imwrite(str(frames_dir / f'{f:06d}.jpg'), image)
        cap.release()
    (out / 'frames_manifest.json').write_text(json.dumps({
        'source': str(source), 'source_sha256': hashlib.sha256(source.read_bytes()).hexdigest(),
        'frames': [{'source_frame': int(p.stem), 'sha256': hashlib.sha256(p.read_bytes()).hexdigest()} for p in sorted(frames_dir.glob('*.jpg'))],
        'selection': 'Uniform full-frame sampling; no foreground crop',
    }, indent=2))
    spec = importlib.util.spec_from_file_location('official_gravity', ROOT / 'third_party/do-as-i-do/reconstruction/scripts/predict_video_gravity.py')
    official = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(official)
    result = official.predict_video_gravity(str(out / 'frames'), max_frames=32)
    up = result['vec'].numpy().astype(float)
    rows = []
    for row in result['per_frame']:
        rows.append({k: v.tolist() if hasattr(v, 'tolist') else v for k, v in row.items()})
    gravity = {k: result[k] for k in ['roll_deg', 'pitch_deg', 'n_frames', 'n_inliers']}
    gravity.update(vec3d=up.tolist(), vector_semantics='camera-frame world UP, not gravitational acceleration', per_frame=rows)
    (out / 'gravity.json').write_text(json.dumps(gravity, indent=2))
    obj = np.load(ROOT / 'runs/phone_stand_task_v1/snapshot/object_track.npz')
    hand = np.load(ROOT / 'runs/phone_stand_task_v1/snapshot/hands.npz')
    ids = hand['frame_indices']
    T = obj['camera_T_world'][ids]
    old_up = T[:, :3, 2]
    angle = np.rad2deg(np.arccos(np.clip(old_up @ up, -1, 1)))
    up_oldworld = np.einsum('nji,j->ni', T[:, :3, :3], up).mean(0)
    up_oldworld /= np.linalg.norm(up_oldworld)
    R, _ = Rotation.align_vectors([[0, 0, 1]], [up_oldworld])
    S = np.eye(4)
    S[:3, :3] = R.as_matrix()
    # Coordinate-change roundtrip: camera projections must remain unchanged.
    camera_T_sim = T @ np.linalg.inv(S)
    xyz = hand['joints_camera_m']
    oldworld = np.einsum('nij,nhkj->nhki', T[:, :3, :3].transpose(0, 2, 1), xyz - T[:, None, None, :3, 3])
    sim = oldworld @ S[:3, :3].T
    recovered = np.einsum('nij,nhkj->nhki', camera_T_sim[:, :3, :3], sim) + camera_T_sim[:, None, None, :3, 3]
    scatter = np.rad2deg(np.arccos(np.clip(np.array([r['vec'] for r in rows]) @ up, -1, 1)))
    report = {
        'schema': 'bench2dex.gravity_audit.v1',
        'official_entry': str(spec.origin), 'geocalib_up_camera': up.tolist(),
        'previous_up_camera_median': np.median(old_up, 0).tolist(),
        'previous_up_disagreement_deg_median_max': [float(np.median(angle)), float(angle.max())],
        'per_frame_scatter_deg_median_p95': np.percentile(scatter, [50, 95]).tolist(),
        'sim_T_frozen_world': S.tolist(),
        'gravity_sim_m_s2': [0, 0, -9.81],
        'table_normal_sim': (S[:3, :3] @ [0, 0, 1]).tolist(),
        'table_origin_sim': [0, 0, 0],
        'camera_roundtrip_max_m': float(np.abs(recovered - xyz).max()),
        'floor_policy': 'Transform the entire assumed CAD table plane with the same S. Never flatten only the floor or move only the hand.',
        'table_measurement': 'Existing CAD z=0 is an assumed table plane; GeoCalib does not measure height or independently validate it.',
        'status': 'gravity_candidate_consistent' if np.percentile(scatter, 95) < 5 else 'uncertain_background_calibration',
        'limitations': ['Network confidence is not calibrated ground-truth probability.', 'Repeated frames are correlated.', 'A tilted transformed floor reflects disagreement with the assumed table; physical parameter sensitivity is still required.'],
    }
    (out / 'report.json').write_text(json.dumps(report, indent=2))
    np.savez_compressed(out / 'aligned_reference.npz', frame_indices=ids, joints_sim_m=sim, camera_T_sim=camera_T_sim, sim_T_frozen_world=S)
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
