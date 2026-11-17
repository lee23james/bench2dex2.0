"""Evaluate source observations, summarize ablations and validate deliverables."""
import hashlib
import json
from pathlib import Path
import importlib.metadata
import platform
import av
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from compare_hoi_methods import ROOT, OUT, SNAP, BASE, geometry, base_transform, save, sha


def observations():
    track, design, fk, _ = geometry()
    tracks = dict(np.load(BASE / 'object_final/cad_projected_tracks.npz'))
    ids = tracks['frame_indices']
    K = track['camera_K']
    ann = json.loads((SNAP / 'annotations.json').read_text())
    inputs = {'CAD_baseline': track}
    inputs.update({p.stem.removeprefix('object_'): dict(np.load(p)) for p in OUT.glob('object_*.npz')})
    result = {}
    active = (ids >= 95) & (ids <= 309)
    for name, obj in inputs.items():
        delta = obj['base_pose_world'][ids, :3]-track['base_pose_world'][ids, :3]
        delta_cam = np.einsum('nij,nj->ni', track['camera_T_world'][ids, :3, :3], delta)
        x = tracks['points_camera_m'] + delta_cam[None]
        pix = x @ K.T
        uv = pix[..., :2]/pix[..., 2:]
        error = np.linalg.norm(uv-tracks['observed_xy_px'], axis=-1)
        good = tracks['visibility'] & np.isfinite(error)
        heldout = []
        pivot = [design['parameters']['pivot_x'], 0, design['dimensions_m']['lower_pivot_height']]
        for key in ann.get('heldout_validation_keyframes', []):
            f = key['frame']
            if f not in ids:
                continue
            poses = fk.pose_transforms(design, pivot, *np.rad2deg(np.nan_to_num(obj['object_joint_q_rad'][f])))
            T = obj['camera_T_world'][f] @ base_transform(obj['base_pose_world'][f])
            for feature, observed in key['points'].items():
                definition = ann['features'][feature]
                point = (T @ poses[definition['body']] @ np.r_[definition['local_xyz_m'], 1])[:3]
                q = K @ point
                heldout.append({'frame': f, 'feature': feature, 'error_px': float(np.linalg.norm(q[:2]/q[2]-observed))})
        result[name] = {
            'visible_tapir_error_px_median_p95': np.percentile(error[good], [50, 95]).tolist(),
            'active_visible_tapir_error_px_median_p95': np.percentile(error[good & active[None]], [50, 95]).tolist(),
            'active_base_shift_mm_p50_p95': np.percentile(np.linalg.norm(delta[active], axis=-1)*1000, [50, 95]).tolist(),
            'active_base_height_mm_p05_p50_p95': np.percentile(obj['base_pose_world'][ids[active], 2]*1000, [5, 50, 95]).tolist(),
            'heldout_manual_features': heldout,
        }
    save(OUT / 'object_observation_comparison.json', {
        'results': result,
        'limits': ['TAPIR observations participated in original CAD fitting; not held out.', 'Independent held-out manual features are few.',
                   'No scoring rule treats the pointmap target as ground truth.'],
    })
    return result


def main():
    obs = observations()
    stages = json.loads((OUT / 'stage_decomposition.json').read_text())
    alignment = json.loads((OUT / 'alignment_report.json').read_text())
    rigid = json.loads((OUT / 'rigid_metrics.json').read_text())
    cli = json.loads((OUT / 'official_cli_equivalence.json').read_text())
    assert cli['passed'] and len(cli['comparisons']) == 4
    raw = np.load(BASE / 'hawor/hand_meshes_camera.npz')
    z = np.load(OUT / 'rigid_only/hand_meshes_camera.npz')
    fixed = {}
    for side in ['left', 'right']:
        fixed[side] = float(np.max(np.abs(raw[f'{side}_rotmat_canonical_right'][:, 1:]-z[f'{side}_rotmat_canonical_right'][:, 1:])))
        assert fixed[side] == 0
    manifest = json.loads((SNAP / 'manifest.json').read_text())
    for item in manifest['files']:
        assert sha(SNAP / item['file']) == item['sha256'], item['file']
    videos = {}
    for name in ['native_vs_current', 'stages_overlay', 'stages_3d', 'alignment_overlay', 'alignment_3d', 'rigid_comparison', 'rigid_overlay', 'rigid_3d']:
        p = OUT / f'{name}.mp4'
        n = 0
        with av.open(str(p)) as file:
            rate = float(file.streams.video[0].average_rate)
            for frame in file.decode(video=0):
                n += 1
        assert n == 245 and abs(rate-30) < 1e-8, (name, n, rate)
        videos[name] = {'frames': n, 'fps': rate, 'sha256': sha(p)}
    recommendation = {
        'working_hand_bundle': str(SNAP / 'hands.npz'), 'working_object_bundle': str(SNAP / 'object_track.npz'),
        'selection': 'Retain current CAD-constrained reconstruction as a working baseline; do not replace it with raw native, rigid-only or ungated pointmap translations.',
        'basis': ['Current has the strongest visible-mask agreement and closest candidate contacts among the three human-pose variants.',
                  'Rigid-only exactly preserves native fingers but worsens left silhouette and right contact gap.',
                  'Official alignment improves its own target residual but violates base/table and source-feature agreement.',
                  'First custom fitting stage introduces most pose change; this is an intervention location, not ground-truth proof of error.'],
        'not_accepted_as_ground_truth': True, 'frozen_snapshot_replaced': False,
        'retargeting': 'remain_on_hold',
        'next': 'Keep native finger priors; inspect occluded fingers and use bounded/confidence-weighted pose updates rather than locking all fingers or trusting one depth anchor.',
    }
    save(OUT / 'selection.json', recommendation)
    files = ['scripts/compare_hoi_methods.py', 'scripts/hoi_native_shape_ablation.py', 'scripts/hoi_official_pointmaps.py',
             'scripts/validate_official_hoi_alignment.py', 'scripts/summarize_hoi_methods.py', 'scripts/refine_hawor_mesh.py', 'scripts/run_hoi_method_comparison.sh']
    save(OUT / 'validation.json', {'frozen_files_verified': 79, 'native_mano_roundtrip': json.loads((OUT / 'native_shape_provenance.json').read_text()),
                                  'official_cli_equivalence': cli, 'locked_finger_rotation_max_abs_diff': fixed,
                                  'videos': videos, 'source_sha256': {f: sha(ROOT / f) for f in files}})
    save(ROOT / 'envs/current/hoi_comparison.json', {'python': platform.python_version(), 'packages': {n: importlib.metadata.version(n) for n in ['torch', 'numpy', 'trimesh', 'embreex', 'av', 'pyrender', 'scipy']},
                                                   'moge_v1': json.loads((OUT / 'moge_model_source.json').read_text())})
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    names = ['native', 'current', 'rigid_only']
    x = np.arange(3)
    for s, color, dx in [('left', '#35accb', -.18), ('right', '#4f84de', .18)]:
        axes[0].bar(x+dx, [rigid['summary'][n][s]['visible_sam3_iou_median_p05'][0] for n in names], .34, label=s, color=color)
        axes[1].bar(x+dx, [rigid['summary'][n][s]['contact_distance_mm_median'] for n in names], .34, label=s, color=color)
        axes[2].bar(x+dx, [rigid['summary'][n][s]['sampled_sdf_penetration_mm_max'] for n in names], .34, label=s, color=color)
    for ax, title in zip(axes, ['Median visible SAM3 IoU (not held-out)', 'Candidate contact distance, median mm', 'Maximum sampled SDF penetration, mm']):
        ax.set_title(title, fontsize=10)
        ax.set_xticks(x, names)
        ax.grid(axis='y', alpha=.2)
    axes[0].legend()
    fig.tight_layout()
    fig.savefig(OUT / 'hand_metrics.png', dpi=160)
    plt.close(fig)
    fig, axes = plt.subplots(2, 1, figsize=(11, 7), sharex=True)
    for name in ['native_left_shared', 'native_right_shared', 'current_left_shared', 'current_right_shared']:
        rows = alignment['per_frame'][name]
        valid = [r for r in rows if r['valid']]
        fs = [r['frame'] for r in valid]
        axes[0].plot(fs, [r['object_translation_delta_camera_mm'][2] for r in valid], label=name)
        axes[1].plot(fs, [r['base_position_world_m'][2]*1000 for r in valid], label=name)
    for ax in axes:
        ax.axhline(0, color='k', linestyle='--', label='fixed CAD baseline')
        ax.axvspan(95, 309, alpha=.07, color='green')
        ax.grid(alpha=.2)
    axes[0].set_ylabel('Object camera-Z adjustment (mm)')
    axes[1].set_ylabel('Base height in CAD world (mm)')
    axes[1].set_xlabel('Source frame; green interval is interaction 95-309')
    axes[0].legend(fontsize=8, ncol=2)
    fig.tight_layout()
    fig.savefig(OUT / 'pointmap_alignment.png', dpi=160)
    plt.close(fig)
    print(json.dumps({'selection': recommendation, 'observations': obs}, indent=2, ensure_ascii=False))


if __name__ == '__main__':
    main()
