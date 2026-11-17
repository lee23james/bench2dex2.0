"""MoGe v1/v2/v3 comparison on immutable human/CAD references.

The primary test keeps the common camera and uses the same valid image pixels
and ray samples for every depth model. Only isolated whole-object translation
proposals are evaluated; no human, CAD shape/angles, or baseline is overwritten.
"""
import copy
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('OMP_NUM_THREADS', '4')
import numpy as np
import trimesh
from scipy.ndimage import map_coordinates

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'runs/moge3_depth_comparison'
sys.path.insert(0, str(ROOT / 'scripts'))
from compare_hoi_methods import geometry, object_parts, base_transform, official_module, annotate_alignment_track


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for b in iter(lambda: stream.read(4*1024*1024), b''):
            h.update(b)
    return h.hexdigest()


def save(path, data):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False))


def pct(values, quantiles=(50, 95)):
    return np.percentile(values, quantiles).tolist() if len(values) else None


def config():
    return json.loads((OUT / 'experiment_config.json').read_text())


def verify_refs(cfg):
    checks = {}
    for ref in cfg['references']:
        manifest = Path(ref['manifest'])
        data = json.loads(manifest.read_text())
        for entry in data['files']:
            assert sha(manifest.parent / entry['file']) == entry['sha256'], entry['file']
        assert sha(ref['hands']) == ref['hands_sha256']
        checks[ref['name']] = {'files': len(data['files']), 'hands_sha256': ref['hands_sha256'], 'manifest_sha256': sha(manifest)}
    return checks


def pointmaps(cfg, f):
    maps, intrinsics, masks = {}, {}, {}
    for model, item in cfg['models'].items():
        folder = Path(item['pointmaps'])
        points = np.load(folder / f'{f:06d}_pointmap.npy')
        assert points.shape == (540, 960, 3)
        maps[model] = points
        intrinsics[model] = np.load(folder / f'{f:06d}_intrinsics.npy')
        masks[model] = np.isfinite(points).all(-1) & (points[..., 2] > 0)
    return maps, intrinsics, masks


def depth_proposal(c_rot, t_cam, hand_real, hand_pointmap, object_pointmap, optimal_scale):
    """Official hand-anchor depth scale and translation LS, without pose edits."""
    k = float(hand_real[2]/hand_pointmap[2])
    target = hand_real + k*(object_pointmap-hand_pointmap)
    scale = float(optimal_scale(c_rot, t_cam, target))
    return k, target, scale


def evaluate():
    cfg = config()
    frozen_before = verify_refs(cfg)
    refs = {r['name']: dict(np.load(r['hands'])) for r in cfg['references']}
    track, design, fk, parts = geometry()
    ids = np.arange(cfg['source_frames'][0], cfg['source_frames'][1]+1)
    masks = dict(np.load(ROOT / 'runs/phone_stand_task_v1/snapshot/masks.npz'))
    np.testing.assert_array_equal(masks['frame_indices'], ids)
    for name, hand in refs.items():
        np.testing.assert_array_equal(hand['frame_indices'], ids)
        np.testing.assert_allclose(hand['camera_K'], np.broadcast_to(track['camera_K'], (245, 3, 3)), atol=1e-4)
        hand['vertices_camera_m'].flags.writeable = False
        hand['joints_camera_m'].flags.writeable = False
    reference_points = dict(np.load(ROOT / 'runs/articulated_temporal_reprocess/object_final/cad_projected_tracks.npz'))
    np.testing.assert_array_equal(reference_points['frame_indices'], ids)
    official, official_path = official_module()
    K = track['camera_K']
    fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
    directory = ROOT / 'runs/articulated_temporal_reprocess/final/asset_sdf'
    transforms = dict(np.load(directory / 'transforms.npz'))
    fields = [(dict(np.load(directory / f'{n}.npz')), transforms['body_T_camera'][:, b]) for b, n in enumerate(transforms['body_names'])]
    candidate_tracks = {}
    records = {}
    for ref in refs:
        names = [f'{ref}__baseline'] + [f'{ref}__{model}__{anchor}' for model in cfg['models'] for anchor in ['left', 'right']]
        for n in names:
            records[n] = []
            if not n.endswith('__baseline'):
                candidate_tracks[n] = copy.deepcopy(track)
    coverage = []

    def audit(k, f, hand, delta_cam, body_meshes):
        x = reference_points['points_camera_m'][:, k] + delta_cam
        pix = x @ K.T
        errors = np.linalg.norm(pix[:, :2]/pix[:, 2:]-reference_points['observed_xy_px'][:, k], axis=-1)
        visible = reference_points['visibility'][:, k] & np.isfinite(errors)
        row = {'source_frame': int(f), 'tapir_errors_visible_px': errors[visible].tolist()}
        for s, side in enumerate(['left', 'right']):
            tips = hand['joints_camera_m'][k, s, [4, 8, 12, 16, 20]] - delta_cam
            _, distance, _ = trimesh.proximity.closest_point(body_meshes['base' if s == 0 else 'tray'], tips)
            sample = hand['vertices_camera_m'][k, s]
            faces = hand[f'faces_{side}']
            sample = np.concatenate([sample, sample[faces].mean(1)]) - delta_cam
            penetration = np.full(len(sample), -.1)
            for field, T in fields:
                points = sample @ T[k, :3, :3].T + T[k, :3, 3]
                lo, hi, grid = field['lo'], field['hi'], field['sdf_m']
                coords = (points-lo)/(hi-lo)*(np.array(grid.shape[::-1])-1)
                distance_sdf = map_coordinates(grid, coords[:, ::-1].T, order=1, mode='nearest')
                outside = np.linalg.norm(points-np.clip(points, lo, hi), axis=-1)
                penetration = np.maximum(penetration, distance_sdf-outside)
            row[side] = {'contact_distance_mm': float((distance.min() if s == 0 else distance[:2].mean())*1000),
                         'sampled_sdf_penetration_mm': float(max(0., penetration.max())*1000)}
        return row

    for k, f in enumerate(ids):
        f = int(f)
        maps, intrinsics, validity = pointmaps(cfg, f)
        common = np.logical_and.reduce(list(validity.values()))
        object_mask = masks['masks'][k, 2]
        supported_object = object_mask & common
        coverage.append({'frame': f, 'object_common_fraction': float(supported_object.sum()/max(1, object_mask.sum())),
                         'object_model_fraction': {m: float((v & object_mask).sum()/max(1, object_mask.sum())) for m, v in validity.items()},
                         'native_focal_px': {m: float(mat[0, 0]) for m, mat in intrinsics.items()}})
        posed = object_parts(track, f, parts, fk, design)
        body_meshes = {n: trimesh.util.concatenate([mesh for body, mesh in posed if body == n]) for n in ['base', 'tray']}
        mesh = trimesh.util.concatenate([m for _, m in posed])
        mesh.process()
        CB = track['camera_T_world'][f] @ base_transform(track['base_pose_world'][f])
        t = CB[:3, 3]
        uo, vo = official.project_to_pixels(mesh.vertices, fx, fy, cx, cy, 960, 540)
        vertex_support = supported_object[vo, uo]
        c_rot = (mesh.vertices-t)[vertex_support].mean(0) if vertex_support.sum() >= 10 else None
        object_hits, object_u, object_v = official.raycast_first_hits(mesh.vertices, mesh.faces, supported_object,
                            fx, fy, cx, cy, max_rays=cfg['sampling_rays'], rng=np.random.default_rng(f*2+99))
        for ref, hand in refs.items():
            baseline = audit(k, f, hand, np.zeros(3), body_meshes)
            baseline.update(valid=True, translation_scale=1., base_shift_world_m=[0., 0., 0.],
                            base_height_world_m=float(track['base_pose_world'][f, 2]))
            records[f'{ref}__baseline'].append(baseline)
            for s, anchor in enumerate(['left', 'right']):
                hand_mask = masks['masks'][k, s] & common
                hits, u, v = official.raycast_first_hits(hand['vertices_camera_m'][k, s], hand[f'faces_{anchor}'], hand_mask,
                                    fx, fy, cx, cy, max_rays=cfg['sampling_rays'], rng=np.random.default_rng(f*2+s))
                usable = len(hits) >= 10 and len(object_hits) >= 10 and supported_object.sum() >= 100 and c_rot is not None
                for model, pm in maps.items():
                    name = f'{ref}__{model}__{anchor}'
                    if not usable:
                        row = copy.deepcopy(baseline)
                        row.update(valid=False, missing_reason='insufficient_common_model_support', anchor_rays=len(hits))
                        records[name].append(row)
                        continue
                    hr = hits.mean(0)
                    hp = pm[v, u].mean(0)
                    op = pm[supported_object].mean(0)
                    scale, target, alpha = depth_proposal(c_rot, t, hr, hp, op, official.compute_optimal_scale)
                    if not np.isfinite(alpha) or alpha <= 0:
                        row = copy.deepcopy(baseline)
                        row.update(valid=False, missing_reason='nonpositive_translation_scale', anchor_rays=len(hits))
                        records[name].append(row)
                        continue
                    delta_cam = t*(alpha-1)
                    delta_world = track['camera_T_world'][f, :3, :3].T @ delta_cam
                    candidate_tracks[name]['base_pose_world'][f, :3] = track['base_pose_world'][f, :3]+delta_world
                    row = audit(k, f, hand, delta_cam, body_meshes)
                    matched_pm = pm[object_v, object_u].mean(0)
                    relative_model = float(scale*(matched_pm[2]-hp[2])*1000)
                    relative_geometry = float((object_hits[:, 2].mean()-hr[2])*1000)
                    row.update(valid=True, translation_scale=alpha, anchor_scale=scale,
                               anchor_surface_camera_m=hr.tolist(), anchor_pointmap_m=hp.tolist(),
                               base_shift_world_m=delta_world.tolist(),
                               base_height_world_m=float(candidate_tracks[name]['base_pose_world'][f, 2]),
                               anchor_rays=len(hits), object_rays=len(object_hits),
                               matched_relative_depth_model_mm=relative_model,
                               matched_relative_depth_geometry_mm=relative_geometry,
                               relative_depth_residual_mm=relative_model-relative_geometry,
                               official_target_residual_before_after_mm=[float(np.linalg.norm(c_rot+t-target)*1000), float(np.linalg.norm(c_rot+t*alpha-target)*1000)])
                    records[name].append(row)
        if k % 25 == 0:
            print('evaluate', f, flush=True)
    tracks_dir = OUT / 'candidates'
    tracks_dir.mkdir(exist_ok=True)
    for name, candidate in candidate_tracks.items():
        rows = [{'frame': r['source_frame'], **r} for r in records[name]]
        annotate_alignment_track(candidate, rows, name)
        np.testing.assert_array_equal(candidate['object_joint_q_rad'], track['object_joint_q_rad'])
        np.testing.assert_array_equal(candidate['camera_T_world'], track['camera_T_world'])
        np.savez_compressed(tracks_dir / f'{name}.npz', **candidate)
    summaries = {}
    for name, all_rows in records.items():
        intervals = {}
        for label, selected in [('full', all_rows), ('interaction', [r for r in all_rows if 95 <= r['source_frame'] <= 309])]:
            rows = [r for r in selected if r['valid']]
            shift = np.array([r['base_shift_world_m'] for r in rows])
            errors = [x for r in rows for x in r['tapir_errors_visible_px']]
            intervals[label] = {'valid_frames': len(rows), 'total_frames': len(selected),
                               'object_reprojection_px_median_p95': pct(errors),
                               'base_shift_mm_median_p95_max': pct(np.linalg.norm(shift, axis=-1)*1000, [50, 95, 100]) if len(rows) else None,
                               'base_height_mm_p05_p50_p95': pct([r['base_height_world_m']*1000 for r in rows], [5, 50, 95]),
                               'base_drift_span_xyz_mm': (np.ptp(shift, axis=0)*1000).tolist() if len(rows) else None,
                               'relative_depth_abs_residual_mm_median_p95': pct([abs(r['relative_depth_residual_mm']) for r in rows if 'relative_depth_residual_mm' in r]),
                               'hands': {s: {'contact_distance_mm_median_p95': pct([r[s]['contact_distance_mm'] for r in rows]),
                                             'sampled_sdf_penetration_mm_max': max([r[s]['sampled_sdf_penetration_mm'] for r in rows], default=None),
                                             'frames_over_3mm_sampled_penetration': sum(r[s]['sampled_sdf_penetration_mm'] > 3 for r in rows)} for s in ['left', 'right']}}
        summaries[name] = intervals
    save(OUT / 'evaluation.json', {'config': cfg, 'common_support': coverage, 'summary': summaries, 'records': records,
                                  'official_script_sha256': sha(official_path),
                                  'frozen_before': frozen_before, 'frozen_after': verify_refs(cfg),
                                  'hand_and_cad_geometry_updated': False,
                                  'candidate_scope': cfg['candidate_scope'],
                                  'limits': cfg['metric_limits'] + ['SDF is finite vertex/face-center sampling, not exact collision-free verification.',
                                                                    'For immutable geometry, baseline contact is unchanged; changed contact scores apply only to uncommitted translation proposals.']})
    print(json.dumps({n: r['interaction'] for n, r in summaries.items() if n.startswith(cfg['primary_reference'])}, indent=2))


if __name__ == '__main__':
    evaluate()
