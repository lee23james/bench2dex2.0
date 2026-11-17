"""Validate frozen MoGe comparison artifacts and export tables/time plots.

Consumes actual inference/evaluation outputs; never edits baseline or candidates.
"""
import csv
import json
from pathlib import Path
import sys

import cv2
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from scipy.spatial.distance import pdist

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
from evaluate_moge3_depths import OUT, sha, save, verify_refs


def main():
    data = json.loads((OUT / 'evaluation.json').read_text())
    cfg = data['config']
    ids = np.arange(cfg['source_frames'][0], cfg['source_frames'][1]+1)
    original = dict(np.load(cfg['object_track']))
    frozen = verify_refs(cfg)
    assert frozen == data['frozen_before'] == data['frozen_after']
    validation = {'frozen_references': frozen, 'profiles': {}, 'videos': {},
                  'candidate_count': 0, 'baseline_updated': False}
    rgb_hashes = {str(f): sha(Path(cfg['images']) / f'{f:06d}.png') for f in ids}
    for model, item in cfg['models'].items():
        folder = Path(item['pointmaps'])
        actual = sorted(int(p.name.split('_')[0]) for p in folder.glob('*_pointmap.npy'))
        assert actual == ids.tolist(), (model, actual)
        for f in ids:
            pm = np.load(folder / f'{f:06d}_pointmap.npy', mmap_mode='r')
            assert pm.shape == (540, 960, 3) and pm.dtype == np.float32
            K = np.load(folder / f'{f:06d}_intrinsics.npy')
            assert K.shape == (3, 3) and np.isfinite(K).all()
        v = {'frames': len(actual), 'shape': [540, 960, 3], 'dtype': 'float32'}
        if model != 'v1':
            inf = json.loads((OUT / model / 'inference.json').read_text())
            assert inf['complete_requested_frames'] == ids.tolist()
            assert set(inf['frames']) == set(rgb_hashes)
            assert all(inf['frames'][f]['image_sha256'] == digest for f, digest in rgb_hashes.items())
            expected = 'v2' if model == 'v2' else 'v3'
            assert inf['identity']['model'] == expected
            assert inf['identity']['num_tokens'] == item['num_tokens']
            assert inf['identity']['refine_steps'] == item.get('refine_steps', 0)
            weights = ROOT / 'weights' / ('moge-2-vitl-normal' if model == 'v2' else 'moge-3-vitl') / 'model.pt'
            assert sha(weights) == inf['identity']['weights_sha256'] == inf['weights_checked_sha256']
            times = [r['inference_s'] for r in inf['frames'].values()]
            v.update(rgb_sha256_matched=True, weights_sha256=inf['weights_checked_sha256'],
                     versions=inf['versions'], tokens=item['num_tokens'],
                     refine_steps=inf['identity']['refine_steps'],
                     inference_seconds_p50_p95=np.percentile(times, [50, 95]).tolist(),
                     peak_gpu_gib=max(r['peak_gpu_gib'] for r in inf['frames'].values()))
        validation['profiles'][model] = v
    for name, rows in data['records'].items():
        assert [r['source_frame'] for r in rows] == ids.tolist()
        assert all(r['valid'] for r in rows), name
        if name.endswith('__baseline'):
            continue
        candidate = dict(np.load(OUT / 'candidates' / f'{name}.npz'))
        for key in ['object_joint_q_rad', 'camera_T_world', 'camera_K']:
            np.testing.assert_array_equal(candidate[key], original[key])
        np.testing.assert_array_equal(candidate['base_pose_world'][:, 3:], original['base_pose_world'][:, 3:])
        delta = np.array([r['base_shift_world_m'] for r in rows])
        np.testing.assert_allclose(candidate['base_pose_world'][ids, :3], original['base_pose_world'][ids, :3]+delta, atol=1e-8)
        validation['candidate_count'] += 1
    assert validation['candidate_count'] == 16
    for path in sorted((OUT / 'videos').glob('*.mp4')):
        cap = cv2.VideoCapture(str(path))
        assert cap.isOpened(), path
        fps = cap.get(cv2.CAP_PROP_FPS)
        count, sizes = 0, set()
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            count += 1
            sizes.add(tuple(frame.shape[:2]))
        cap.release()
        assert count == 245 and abs(fps-30) < .01 and len(sizes) == 1, (path, count, fps, sizes)
        validation['videos'][path.name] = {'decoded_frames': count, 'fps': fps,
                                         'size_hw': list(next(iter(sizes))), 'sha256': sha(path)}
    assert len(validation['videos']) == 5

    summary = data['summary']
    table = []
    for name, rows in data['records'].items():
        for interval, bounds in [('full', (80, 324)), ('interaction', (95, 309))]:
            rr = [r for r in rows if bounds[0] <= r['source_frame'] <= bounds[1]]
            fids = np.array([r['source_frame'] for r in rr])
            # Actual root positions: preserves any motion in original track.
            positions = original['base_pose_world'][fids, :3]+np.array([r['base_shift_world_m'] for r in rr])
            step = np.linalg.norm(np.diff(positions, axis=0), axis=-1)*1000
            temporal = {'root_peak_to_peak_mm': float(pdist(positions).max()*1000),
                        'root_displacement_from_first_mm_max': float(np.linalg.norm(positions-positions[0], axis=-1).max()*1000),
                        'root_step_mm_p50_p95_max': np.percentile(step, [50, 95, 100]).tolist()}
            s = summary[name][interval]
            s['temporal_drift'] = temporal
            depth = s['relative_depth_abs_residual_mm_median_p95']
            ref, *rest = name.split('__')
            row = {'reference': ref, 'model': rest[0], 'anchor': rest[1] if len(rest) > 1 else 'none',
                   'interval': interval, 'frames': len(rr),
                   'relative_depth_abs_residual_median_mm': depth[0] if depth else '',
                   'relative_depth_abs_residual_p95_mm': depth[1] if depth else '',
                   'base_offset_median_mm': s['base_shift_mm_median_p95_max'][0],
                   'base_offset_p95_mm': s['base_shift_mm_median_p95_max'][1],
                   'base_peak_to_peak_mm': temporal['root_peak_to_peak_mm'],
                   'base_step_p95_mm': temporal['root_step_mm_p50_p95_max'][1],
                   'reprojection_median_px': s['object_reprojection_px_median_p95'][0],
                   'reprojection_p95_px': s['object_reprojection_px_median_p95'][1]}
            for side in ['left', 'right']:
                row[f'{side}_contact_median_mm'] = s['hands'][side]['contact_distance_mm_median_p95'][0]
                row[f'{side}_contact_p95_mm'] = s['hands'][side]['contact_distance_mm_median_p95'][1]
                row[f'{side}_sampled_penetration_max_mm'] = s['hands'][side]['sampled_sdf_penetration_mm_max']
            table.append(row)
    save(OUT / 'summary.json', {'config': cfg, 'summary': summary, 'validation': validation,
                              'limits': data['limits'], 'baseline_selection': 'unchanged'})
    save(OUT / 'validation.json', validation)
    with (OUT / 'metrics.csv').open('w') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(table[0]))
        writer.writeheader()
        writer.writerows(table)

    labels = {'v1': 'MoGe-1 (2500)', 'v2': 'MoGe-2 (2500)',
              'v3': 'MoGe-3 (2500)', 'v3_default': 'MoGe-3 (3600)'}
    colors = dict(zip(labels, ['#7b3294', '#d95f02', '#1b9e77', '#377eb8']))
    for anchor in ['left', 'right']:
        fig, axes = plt.subplots(2, 2, figsize=(14, 8), sharex=True)
        for model, label in labels.items():
            rows = data['records'][f'selected_right__{model}__{anchor}']
            color = colors[model]
            axes[0, 0].plot(ids, [r['relative_depth_residual_mm'] for r in rows], color=color, label=label, lw=1)
            axes[0, 1].plot(ids, np.linalg.norm([r['base_shift_world_m'] for r in rows], axis=-1)*1000, color=color, lw=1)
            axes[1, 0].plot(ids, [np.median(r['tapir_errors_visible_px']) for r in rows], color=color, lw=1)
            axes[1, 1].plot(ids, [r['left']['contact_distance_mm'] for r in rows], color=color, lw=1)
            axes[1, 1].plot(ids, [r['right']['contact_distance_mm'] for r in rows], color=color, lw=.9, ls=':')
        base = data['records']['selected_right__baseline']
        axes[1, 0].plot(ids, [np.median(r['tapir_errors_visible_px']) for r in base], color='black', ls='--', lw=1)
        for side, ls in [('left', '--'), ('right', ':')]:
            axes[1, 1].plot(ids, [r[side]['contact_distance_mm'] for r in base], color='black', ls=ls, lw=1)
        titles = ['Signed relative-depth residual vs frozen geometry (mm)',
                  'Proposal base offset from frozen track (mm)',
                  'Median object reprojection residual per frame (px)',
                  'Tip-to-CAD distance (mm): left solid / right dotted']
        for ax, title in zip(axes.flat, titles):
            ax.set_title(title, fontsize=10)
            ax.grid(alpha=.25)
            ax.axvspan(80, 95, color='gray', alpha=.08)
            ax.axvspan(309, 324, color='gray', alpha=.08)
        for ax in axes[1]:
            ax.set_xlabel('Source frame (30 fps)')
        axes[0, 0].legend(ncol=2, fontsize=8)
        fig.suptitle(f'Frozen selected hands/CAD | {anchor} anchor | compatibility, not depth ground truth')
        fig.text(.5, .015, 'Black = unchanged baseline where defined. Contact is a tip heuristic; smaller distance does not imply less penetration.', ha='center', fontsize=9)
        fig.tight_layout(rect=(0, .035, 1, .96))
        fig.savefig(OUT / f'metrics_{anchor}.png', dpi=150)
        plt.close(fig)

    lines = ['# MoGe-3受控深度比较：实测数值', '',
             '首表为完整245帧；其余分锚表为交互段源帧95–309（215帧）。两种区间均保留在metrics.csv与summary.json。',
             '人手、CAD形状/尺度/关节角、相机全部冻结。表中平移是独立候选的诊断，不写回原始轨迹。',
             '相对深度残差以冻结几何为参考，不是深度真值；selected_right已有MoGe-v1对齐，v1兼容性具有偏向。', '',
             '## 完整245帧 / selected_right / left anchor', '',
             '| 模型 | 深度残差中位 mm | 底座偏移中位 mm | 时间峰峰值 mm | 步长P95 mm/帧 | 重投影中位/P95 px | 接触L/R中位 mm | 采样穿透L/R最大 mm |',
             '|---|---:|---:|---:|---:|---:|---:|---:|']
    for r in table:
        if r['reference'] != 'selected_right' or r['interval'] != 'full' or r['anchor'] not in ['none', 'left']:
            continue
        d = r['relative_depth_abs_residual_median_mm']
        depth = f'{d:.2f}' if d != '' else '—'
        lines.append(f"| {r['model']} | {depth} | {r['base_offset_median_mm']:.2f} | {r['base_peak_to_peak_mm']:.2f} | {r['base_step_p95_mm']:.2f} | {r['reprojection_median_px']:.2f}/{r['reprojection_p95_px']:.2f} | {r['left_contact_median_mm']:.2f}/{r['right_contact_median_mm']:.2f} | {r['left_sampled_penetration_max_mm']:.2f}/{r['right_sampled_penetration_max_mm']:.2f} |")
    lines += ['']
    for ref in [r['name'] for r in cfg['references']]:
        for anchor in ['left', 'right']:
            lines += [f'## {ref} / {anchor} anchor', '',
                      '| 模型 | 深度残差中位 mm | 底座偏移中位 mm | 时间峰峰值 mm | 步长P95 mm/帧 | 重投影中位/P95 px | 接触L/R中位 mm | 采样穿透L/R最大 mm |',
                      '|---|---:|---:|---:|---:|---:|---:|---:|']
            rr = [r for r in table if r['reference'] == ref and r['interval'] == 'interaction' and r['anchor'] in [anchor, 'none']]
            for r in rr:
                d = r['relative_depth_abs_residual_median_mm']
                depth = f'{d:.2f}' if d != '' else '—'
                lines.append(f"| {r['model']} | {depth} | {r['base_offset_median_mm']:.2f} | {r['base_peak_to_peak_mm']:.2f} | {r['base_step_p95_mm']:.2f} | {r['reprojection_median_px']:.2f}/{r['reprojection_p95_px']:.2f} | {r['left_contact_median_mm']:.2f}/{r['right_contact_median_mm']:.2f} | {r['left_sampled_penetration_max_mm']:.2f}/{r['right_sampled_penetration_max_mm']:.2f} |")
            lines += ['']
    lines += ['## 指标口径', '',
              '- 深度：相同随机射线与四模型共有有效像素，前表面camera-Z相对深度，手锚标尺归一化，和同像素冻结手物几何比较。',
              '- 底座偏移：候选相对原轨迹的位置偏差。时间峰峰值：候选根位置最大两两距离；步长P95：连续帧根位置变化P95，不是速度单位。',
              '- 重投影：可见TAPIR点的残差汇总；这些点参与过原CAD拟合，不能视作独立真值。表格先合并所有点取分位数；图使用逐帧中位。',
              '- 接触：左手五指尖到base最近值，右手拇/食指尖到tray距离均值。它是候选接触诊断，不能保证接触身份或隐藏指位。',
              '- 穿透：原CAD SDF，对手顶点与面中心采样；为最大采样穿透，不是精确连续网格碰撞证明。',
              '- 完全固定手物时，几何接触与重投影不会随深度模型变化；表格变化只属于未采纳的独立物体整体平移候选。',
              '- 没有改变手姿、物体角度/尺度、相机，没有进行重定向或仿真训练。', '']
    (OUT / 'measured_results.md').write_text('\n'.join(lines))
    print(json.dumps({'validation': validation, 'primary_left': summary['selected_right__v3_default__left']['interaction']}, indent=2))


if __name__ == '__main__':
    main()
