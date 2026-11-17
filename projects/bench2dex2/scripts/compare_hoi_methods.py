"""Controlled human-HOI ablations; no robot, no frozen input changes.

Official alignment uses the upstream raycast_first_hits/compute_optimal_scale.
Articulated CAD is posed first; its known metric scale and joint angles stay
fixed. Strict MoGe intrinsics and an explicitly shared-camera variant are kept
separate. Neither variant edits human finger poses.
"""
import argparse
import copy
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys
os.environ.setdefault('PYOPENGL_PLATFORM', 'egl')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('OMP_NUM_THREADS', '4')
import av
import cv2
import numpy as np
import pyrender
import trimesh
from scipy.ndimage import map_coordinates
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'runs/hoi_method_comparison'
SNAP = ROOT / 'runs/phone_stand_task_v1/snapshot'
BASE = ROOT / 'runs/articulated_temporal_reprocess'
sys.path.insert(0, str(ROOT / 'scripts'))
from render_asset_mesh import load_parts, base_transform
from render_hand_object_meshes import object_parts
from bench2dex2.surface_reconstruction import render_meshes

STAGES = {
    'native': BASE / 'hawor/upstream_meshes_camera.npz',
    'native_median': OUT / 'native_median_shape.npz',
    'adapter': BASE / 'hawor/hand_meshes_camera.npz',
    'first_fit': BASE / 'newhand/refined/hand_meshes_camera.npz',
    'contact_shift': BASE / 'contact_initialized.npz',
    'current': SNAP / 'hands.npz',
}
COLORS = [[83, 194, 237, 255], [79, 132, 222, 255], [95, 197, 114, 255]]


def save(p, x):
    Path(p).parent.mkdir(parents=True, exist_ok=True)
    Path(p).write_text(json.dumps(x, indent=2, ensure_ascii=False, allow_nan=False))


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def geometry():
    track = dict(np.load(SNAP / 'object_track.npz'))
    design = json.loads((SNAP / 'asset/design.json').read_text())
    spec = importlib.util.spec_from_file_location('ablation_fk', SNAP / 'asset/mechanism.py')
    fk = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(fk)
    parts = load_parts(SNAP / 'asset')
    return track, design, fk, parts


def hands(name):
    return dict(np.load(STAGES[name]))


def rotation_degrees(a, b):
    shape = a.shape[:-2]
    ra = Rotation.from_matrix(np.asarray(a, float).reshape(-1, 3, 3))
    rb = Rotation.from_matrix(np.asarray(b, float).reshape(-1, 3, 3))
    return np.rad2deg((ra.inv()*rb).magnitude()).reshape(shape)


def prepare():
    stages = {n: hands(n) for n in STAGES}
    ids = stages['native']['frame_indices']
    for n, z in stages.items():
        np.testing.assert_array_equal(z['frame_indices'], ids)
        np.testing.assert_allclose(z['camera_K'], stages['native']['camera_K'], atol=1e-6)
    records = {}
    for name, z in stages.items():
        rows = {}
        for s, side in enumerate(['left', 'right']):
            v = z['vertices_camera_m'][:, s]
            ref = stages['native']['vertices_camera_m'][:, s]
            j = z['joints_camera_m'][:, s]
            rj = stages['native']['joints_camera_m'][:, s]
            centered, original = v - j[:, :1], ref - rj[:, :1]
            residual = []
            for a, b in zip(original, centered):
                R, _ = Rotation.align_vectors(b, a)
                residual.append(np.linalg.norm(a @ R.as_matrix().T - b, axis=-1))
            R = z[f'{side}_rotmat_canonical_right']
            raw_R = stages['native'][f'{side}_rotmat_canonical_right']
            deviations = rotation_degrees(raw_R, R)
            temporal = rotation_degrees(R[:-1], R[1:])
            rows[side] = {
                'vertex_from_native_mm_p50_p95_max': np.percentile(np.linalg.norm(v-ref, axis=-1)*1000, [50, 95, 100]).tolist(),
                'wrist_shift_from_native_mm_p50_p95': np.percentile(np.linalg.norm(j[:, 0]-rj[:, 0], axis=-1)*1000, [50, 95]).tolist(),
                'wrist_centered_vertex_change_mm_p50_p95': np.percentile(np.linalg.norm(centered-original, axis=-1)*1000, [50, 95]).tolist(),
                'after_rigid_rotation_vertex_change_mm_p50_p95': np.percentile(np.array(residual)*1000, [50, 95]).tolist(),
                'root_from_native_deg_p50_p95': np.percentile(deviations[:, 0], [50, 95]).tolist(),
                'finger_from_native_deg_p50_p95': np.percentile(deviations[:, 1:], [50, 95]).tolist(),
                'finger_step_deg_p50_p95_max': np.percentile(temporal[:, 1:], [50, 95, 100]).tolist(),
            }
        records[name] = rows
    save(OUT / 'stage_decomposition.json', {
        'source_frames': ids.tolist(), 'inputs': {n: {'path': str(p), 'sha256': sha(p)} for n, p in STAGES.items()},
        'stage_metrics_relative_to_native': records,
        'interpretation': 'Differences measure intervention, not ground-truth errors. SAM3/MediaPipe were already used during fitting.',
    })
    print(json.dumps(records, indent=2))


def official_module():
    path = ROOT / 'third_party/do-as-i-do/reconstruction/scripts/optimize_translation_scale.py'
    spec = importlib.util.spec_from_file_location('official_alignment', path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod, path


def align():
    official, source = official_module()
    track, design, fk, parts = geometry()
    masks = dict(np.load(SNAP / 'masks.npz'))
    mapping = {int(f): i for i, f in enumerate(masks['frame_indices'])}
    stages = {n: hands(n) for n in ['native', 'current']}
    ids = stages['native']['frame_indices']
    candidates = {f'{n}_{s}_{camera}': copy.deepcopy(track) for n in stages for s in ['left', 'right'] for camera in ['strict', 'shared']}
    rows = {n: [] for n in candidates}
    input_dir = OUT / 'official_validation_inputs'
    input_dir.mkdir(parents=True, exist_ok=True)
    for k, f in enumerate(ids):
        pm = np.load(OUT / 'pointmaps' / f'{f:06d}_pointmap.npy')
        Kpm = np.load(OUT / 'pointmaps' / f'{f:06d}_intrinsics.npy')
        mesh = trimesh.util.concatenate([m for _, m in object_parts(track, int(f), parts, fk, design)])
        # Match upstream load_mesh's default welding instead of weighting STL
        # triangle-duplicated vertices repeatedly in the centroid.
        mesh.process()
        CB = track['camera_T_world'][f] @ base_transform(track['base_pose_world'][f])
        t = CB[:3, 3]
        verts_rot = mesh.vertices - t
        mask = masks['masks'][mapping[int(f)], 2].copy()
        # Official code assumes valid pointmap samples. This scene must satisfy
        # that assumption; no silent NaN filtering of the upstream algorithm.
        assert np.isfinite(pm[mask]).all()
        for n, z in stages.items():
            for s, side in enumerate(['left', 'right']):
                hm = masks['masks'][mapping[int(f)], s]
                for camera in ['strict', 'shared']:
                    name = f'{n}_{side}_{camera}'
                    K = Kpm if camera == 'strict' else z['camera_K'][k]
                    fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
                    hits, u, v = official.raycast_first_hits(z['vertices_camera_m'][k, s], z[f'faces_{side}'], hm,
                                                          fx, fy, cx, cy, rng=np.random.default_rng(int(f)*2+s))
                    if len(hits) < 10:
                        rows[name].append({'frame': int(f), 'valid': False, 'reason': 'fewer_than_10_anchor_rays', 'rays': len(hits)})
                        continue
                    assert np.isfinite(pm[v, u]).all()
                    h_real, h_pm = hits.mean(0), pm[v, u].mean(0)
                    o_pm = pm[mask].mean(0)
                    scale = float(h_real[2] / h_pm[2])
                    target = h_real + scale * (o_pm - h_pm)
                    u_obj, v_obj = official.project_to_pixels(mesh.vertices, fx, fy, cx, cy, pm.shape[1], pm.shape[0])
                    in_mask = mask[v_obj, u_obj]
                    if in_mask.sum() < 10:
                        rows[name].append({'frame': int(f), 'valid': False, 'reason': 'fewer_than_10_object_vertices'})
                        continue
                    c_rot = verts_rot[in_mask].mean(0)
                    value = float(official.compute_optimal_scale(c_rot, t, target))
                    if not np.isfinite(value) or value <= 0:
                        rows[name].append({'frame': int(f), 'valid': False, 'reason': 'nonpositive_translation_scale'})
                        continue
                    new_CB = CB.copy()
                    new_CB[:3, 3] = t * value
                    Bnew = np.linalg.inv(track['camera_T_world'][f]) @ new_CB
                    candidates[name]['base_pose_world'][f, :3] = Bnew[:3, 3]
                    rows[name].append({'frame': int(f), 'valid': True, 'rays': len(hits),
                                       'translation_scale': value, 'pointmap_scale': scale,
                                       'object_target_m': target.tolist(),
                                       'target_residual_before_after_mm': [float(np.linalg.norm(c_rot+t-target)*1000), float(np.linalg.norm(c_rot+t*value-target)*1000)],
                                       'object_translation_delta_camera_mm': ((value-1)*t*1000).tolist(),
                                       'base_position_world_m': Bnew[:3, 3].tolist()})
        if k % 25 == 0:
            print('ALIGN', int(f), flush=True)
    summary = {}
    for name, data in candidates.items():
        annotate_alignment_track(data, rows[name], name)
        np.savez_compressed(OUT / f'object_{name}.npz', **data)
        valid = [r for r in rows[name] if r['valid']]
        delta = data['base_pose_world'][ids, :3] - track['base_pose_world'][ids, :3]
        summary[name] = {'valid_frames': len(valid), 'total_frames': len(ids),
                         'translation_delta_mm_p50_p95_max': np.percentile(np.linalg.norm(delta, axis=-1)*1000, [50, 95, 100]).tolist(),
                         'base_drift_span_mm': (np.ptp(data['base_pose_world'][ids, :3], axis=0)*1000).tolist(),
                         'base_height_change_mm_p05_p50_p95': np.percentile(delta[:, 2]*1000, [5, 50, 95]).tolist(),
                         'translation_step_mm_p95_max': np.percentile(np.linalg.norm(np.diff(delta, axis=0), axis=-1)*1000, [95, 100]).tolist()}
    save(OUT / 'alignment_report.json', {
        'official_script': str(source), 'official_script_sha256': sha(source),
        'method': 'upstream first-hit hand rays + upstream scalar translation least squares; posed articulated CAD per frame',
        'mesh_scale': 1, 'ref_frame_rescale': False, 'reason': 'CAD has known metric dimensions; no-ref mode is supported upstream.',
        'joint_angles_unchanged': True, 'human_vertices_unchanged': True,
        'camera_modes': {'strict': 'exact pointmap intrinsic convention used by upstream no-ref algorithm',
                         'shared': 'explicit adaptation: ray/project with existing HaWoR/CAD K; pointmap predictions unchanged'},
        'limitations': ['Candidate object translations may violate fixed-base/table evidence.', 'Alignment cannot correct human finger pose.',
                       'No new SAM3D/Fast-SAM3D geometry/tracking; this is the depth-alignment component comparison.'],
        'summary': summary, 'per_frame': rows})
    print(json.dumps(summary, indent=2))


def annotate_alignment_track(data, rows, name):
    """Do not carry parent diagnostic values as if they scored new base poses."""
    count = len(data['timestamp_s'])
    scales, valid = np.full(count, np.nan), np.zeros(count, bool)
    for row in rows:
        f = row['frame']
        valid[f] = row['valid']
        if row['valid']:
            scales[f] = row['translation_scale']
        data['base_pose_observed'][f] = False
        data['inferred'][f] = True
    data['candidate_alignment_valid'] = valid
    data['candidate_translation_scale'] = scales
    data['candidate_alignment_name'] = np.array(name)
    for key in ['feature_model_world_m', 'feature_model_projected_px', 'feature_reprojection_error_px',
                'reprojection_error_px', 'upper_hinge_reprojection_error_px']:
        data.pop(key, None)


def visible_scene(meshes, K, renderer):
    scene = pyrender.Scene(bg_color=[1, 1, 1, 1], ambient_light=[.45, .45, .45])
    nodes = []
    for s, mesh in enumerate(meshes):
        m = mesh.copy()
        m.visual.vertex_colors = COLORS[s]
        rendered = pyrender.Mesh.from_trimesh(m, smooth=s<2)
        for p in rendered.primitives:
            p.material.doubleSided = True
            p.material.metallicFactor = 0
        nodes.append(scene.add(rendered))
    pose = np.diag([1., -1., -1., 1.])
    scene.add(pyrender.IntrinsicsCamera(K[0, 0], K[1, 1], K[0, 2], K[1, 2], znear=.001), pose=pose)
    scene.add(pyrender.DirectionalLight(color=np.ones(3), intensity=1), pose=pose)
    rgb, depth = renderer.render(scene, flags=pyrender.RenderFlags.SKIP_CULL_FACES)
    seg, _ = renderer.render(scene, flags=pyrender.RenderFlags.SEG,
                             seg_node_map={node: np.array([s+1, 0, 0]) for s, node in enumerate(nodes)})
    return rgb[..., ::-1].copy(), depth, seg[..., 0]


def hand_meshes(z, k):
    return [trimesh.Trimesh(z['vertices_camera_m'][k, s], z[f'faces_{side}'], process=False) for s, side in enumerate(['left', 'right'])]


def title(image, line, note=''):
    panel = np.full((422, 640, 3), 249, np.uint8)
    panel[62:] = cv2.resize(image, (640, 360))
    cv2.putText(panel, line, (12, 25), 0, .56, (35, 35, 35), 1, cv2.LINE_AA)
    cv2.putText(panel, note, (12, 48), 0, .43, (80, 80, 80), 1, cv2.LINE_AA)
    return panel


class Video:
    def __init__(self, path, width, height):
        self.file = av.open(str(path), 'w', options={'movflags': '+faststart'})
        self.stream = self.file.add_stream('libx264', rate=30)
        self.stream.width, self.stream.height, self.stream.pix_fmt = width, height, 'yuv420p'
        self.stream.thread_count = 4
        self.stream.options = {'crf': '19', 'preset': 'fast'}
    def add(self, pixels):
        for p in self.stream.encode(av.VideoFrame.from_ndarray(np.ascontiguousarray(pixels), format='bgr24')):
            self.file.mux(p)
    def close(self):
        for p in self.stream.encode():
            self.file.mux(p)
        self.file.close()


def render(which):
    track, design, fk, parts = geometry()
    z0 = hands('native')
    ids = z0['frame_indices']
    if which == 'stages':
        variants = [(n, hands(n), track) for n in STAGES]
    elif which == 'rigid':
        variants = [('native', hands('native'), track),
                    ('current', hands('current'), track),
                    ('rigid_only', dict(np.load(OUT / 'rigid_only/hand_meshes_camera.npz')), track)]
    else:
        variants = [('native_CAD', hands('native'), track), ('current_CAD', hands('current'), track)]
        for n, s in [('native', 'left'), ('native', 'right'), ('current', 'left'), ('current', 'right')]:
            variants.append((f'{n}_anchor_{s}', hands(n), dict(np.load(OUT / f'object_{n}_{s}_shared.npz'))))
    masks = dict(np.load(SNAP / 'masks.npz'))
    mask_lookup = {int(f): i for i, f in enumerate(masks['frame_indices'])}
    renderer = pyrender.OffscreenRenderer(960, 540)
    writers = {key: Video(OUT / f'{which}_{key}.mp4', 1920, 422 if which == 'rigid' else 844) for key in ['overlay', '3d']}
    primary = (Video(OUT / 'native_vs_current.mp4', 1280, 844) if which == 'stages' else
               Video(OUT / 'rigid_comparison.mp4', 1920, 844) if which == 'rigid' else None)
    center_points = trimesh.util.concatenate([m for _, m in object_parts(track, 200, parts, fk, design)]).vertices
    center = (np.percentile(center_points, 1, axis=0) + np.percentile(center_points, 99, axis=0))/2
    radius = max(.12, float(np.ptp(center_points, axis=0).max())*1.2)
    cap = cv2.VideoCapture(str(SNAP / 'source.mov'))
    metrics = {n: [] for n, _, _ in variants}
    # Positive-inside SDFs from frozen-CAD geometry; independent of rendering.
    sdf_dir = BASE / 'final/asset_sdf'
    transforms = np.load(sdf_dir / 'transforms.npz')
    fields = [(dict(np.load(sdf_dir / f'{n}.npz')), transforms['body_T_camera'][:, b]) for b, n in enumerate(transforms['body_names'])]
    world_T = np.linalg.inv(track['camera_T_world'][ids])
    for k, f in enumerate(ids):
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(f))
        ok, original = cap.read()
        assert ok
        overlays, views = [], []
        posed_parts = object_parts(track, int(f), parts, fk, design)
        base_mesh = trimesh.util.concatenate([m for _, m in posed_parts])
        contact_bodies = {n: trimesh.util.concatenate([m for body, m in posed_parts if body == n]) for n in ['base', 'tray']} if which == 'rigid' else None
        for name, z, objtrack in variants:
            K = z['camera_K'][k]
            objmesh = base_mesh.copy()
            camera_delta = track['camera_T_world'][f, :3, :3] @ (objtrack['base_pose_world'][f, :3]-track['base_pose_world'][f, :3])
            objmesh.apply_translation(camera_delta)
            meshes = hand_meshes(z, k) + [objmesh]
            renderer.viewport_width, renderer.viewport_height = 960, 540
            rgb, depth, seg = visible_scene(meshes, K, renderer)
            overlay = original.copy()
            visible = depth > 0
            overlay[visible] = (.5*overlay[visible] + .5*rgb[visible]).astype(np.uint8)
            label = f'{name} | source {f}'
            overlays.append(title(overlay, label, 'Same camera + source | no robot'))
            for s, mesh in enumerate(meshes):
                mesh.visual.vertex_colors = COLORS[s]
            renderer.viewport_width, renderer.viewport_height = 640, 360
            view = render_meshes(meshes, renderer, yaw=-20, center=center, radius=radius)
            views.append(title(view, label, 'Fixed view | hidden geometry inferred'))
            row = {'frame': int(f)}
            object_observation = masks['masks'][mask_lookup[int(f)], 2]
            row['object_visible_sam3_iou'] = float(((seg == 3) & object_observation).sum() / max(1, ((seg == 3) | object_observation).sum()))
            for s, side in enumerate(['left', 'right']):
                pred, obs = seg == s+1, masks['masks'][mask_lookup[int(f)], s]
                union = (pred | obs).sum()
                intersect = (pred & obs).sum()
                # Evaluate every hand vertex and face centroid against current CAD SDF.
                v = z['vertices_camera_m'][k, s]
                faces = z[f'faces_{side}']
                sample = np.concatenate([v, v[faces].mean(1)]) - camera_delta
                penetration = np.full(len(sample), -.1)
                for field, Ts in fields:
                    T = Ts[k]
                    points = sample @ T[:3, :3].T + T[:3, 3]
                    lo, hi, grid = field['lo'], field['hi'], field['sdf_m']
                    coords = (points-lo)/(hi-lo)*(np.array(grid.shape[::-1])-1)
                    signed = map_coordinates(grid, coords[:, ::-1].T, order=1, mode='nearest')
                    outside = np.linalg.norm(points-np.clip(points, lo, hi), axis=-1)
                    penetration = np.maximum(penetration, signed-outside)
                world = v @ world_T[k, :3, :3].T + world_T[k, :3, 3]
                row[side] = {'visible_sam3_iou': float(intersect/max(1, union)),
                             'predicted_visible_pixels': int(pred.sum()), 'sam3_visible_pixels': int(obs.sum()),
                             'sampled_sdf_penetration_mm_max': float(max(0, penetration.max())*1000),
                             'below_assumed_table_mm': float(max(0, -world[:, 2].min())*1000)}
                if contact_bodies is not None:
                    active = (85 <= f <= 309) if s == 0 else (95 <= f <= 309)
                    if active:
                        target = contact_bodies['base' if s == 0 else 'tray']
                        _, distances, _ = trimesh.proximity.closest_point(target, z['joints_camera_m'][k, s, [4, 8, 12, 16, 20]]-camera_delta)
                        row[side]['contact_distance_mm'] = float((distances.min() if s == 0 else distances[:2].mean())*1000)
            metrics[name].append(row)
        for key, cells in [('overlay', overlays), ('3d', views)]:
            panel = np.hstack(cells) if which == 'rigid' else np.vstack([np.hstack(cells[:3]), np.hstack(cells[3:])])
            writers[key].add(panel)
            if int(f) in [100, 122, 150, 200, 250, 300, 324]:
                cv2.imwrite(str(OUT / f'{which}_{key}_{f:06d}.jpg'), panel)
        if primary:
            image = (np.vstack([np.hstack(overlays), np.hstack(views)]) if which == 'rigid' else
                     np.vstack([np.hstack([overlays[0], overlays[-1]]), np.hstack([views[0], views[-1]])]))
            primary.add(image)
            if int(f) in [122, 150, 200, 300]:
                cv2.imwrite(str(OUT / f'{"rigid_comparison" if which == "rigid" else "native_vs_current"}_{f:06d}.jpg'), image)
        if k % 30 == 0:
            print(which, int(f), flush=True)
    for video in writers.values():
        video.close()
    if primary:
        primary.close()
    renderer.delete()
    cap.release()
    summary = {}
    for n, rows in metrics.items():
        summary[n] = {s: {
            'visible_sam3_iou_median_p05': np.percentile([r[s]['visible_sam3_iou'] for r in rows], [50, 5]).tolist(),
            'sampled_sdf_penetration_mm_max': max(r[s]['sampled_sdf_penetration_mm_max'] for r in rows),
            'frames_over_3mm_sampled_penetration': sum(r[s]['sampled_sdf_penetration_mm_max']>3 for r in rows),
            'below_assumed_table_mm_max': max(r[s]['below_assumed_table_mm'] for r in rows),
            'contact_distance_mm_median': float(np.median([r[s]['contact_distance_mm'] for r in rows if 'contact_distance_mm' in r[s]])) if any('contact_distance_mm' in r[s] for r in rows) else None,
        } for s in ['left', 'right']}
    save(OUT / f'{which}_metrics.json', {
        'source_frames': ids.tolist(), 'summary': summary, 'per_frame': metrics,
        'limits': ['SAM3 masks were used by existing fitting: IoU is not an independent accuracy measurement.',
                   'SDF sampling is not an exact intersection or measured contact test.',
                   'All rows use identical fixed display camera and source timestamps.']})
    print(json.dumps(summary, indent=2))


def main():
    p = argparse.ArgumentParser()
    p.add_argument('stage', choices=['prepare', 'align', 'stages', 'alignment', 'rigid'])
    a = p.parse_args()
    OUT.mkdir(exist_ok=True, parents=True)
    if a.stage == 'prepare':
        prepare()
    elif a.stage == 'align':
        align()
    else:
        render(a.stage)


if __name__ == '__main__':
    main()
