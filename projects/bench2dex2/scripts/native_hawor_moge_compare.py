"""Native HaWoR/MANO with MoGe-2 vs MoGe-3: two videos and a paired view.

The native hand mesh is identical in both branches. Only official-style
hand-anchored object depth translation differs. Original CAD and inputs persist.
"""
import argparse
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

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'runs/native_hawor_moge2_vs_moge3'
sys.path.insert(0, str(ROOT / 'scripts'))
import evaluate_moge3_depths as evaluator
from compare_hoi_methods import (STAGES, SNAP, geometry, object_parts, hand_meshes,
                                 visible_scene, title, Video, COLORS)
from bench2dex2.surface_reconstruction import render_meshes


def prepare():
    OUT.mkdir(parents=True, exist_ok=True)
    config = json.loads((ROOT / 'runs/moge3_depth_comparison/experiment_config.json').read_text())
    native_sha = evaluator.sha(STAGES['native'])
    provenance = json.loads((ROOT / 'runs/hoi_method_comparison/stage_decomposition.json').read_text())
    assert native_sha == provenance['inputs']['native']['sha256']
    review = ROOT / 'runs/hoi_method_comparison/individual_videos'
    manifest = json.loads((review / 'manifest.json').read_text())
    source_video = review / '01_native_hawor_mano.mp4'
    assert evaluator.sha(source_video) == manifest['videos'][source_video.name]['sha256']
    config['references'] = [{'name': 'native', 'hands': str(STAGES['native']),
                             'hands_sha256': native_sha,
                             'manifest': str(SNAP / 'manifest.json'),
                             'description': 'Exact original native HaWoR/MANO geometry underlying user-linked video; manifest protects shared CAD snapshot'}]
    config['primary_reference'] = 'native'
    config['models'] = {m: config['models'][m] for m in ['v2', 'v3_default']}
    config.pop('additional_diagnostic', None)
    config['video_anchor'] = 'left'
    config['metric_limits'] = ['Frozen native reconstruction is not metric ground truth.',
                               'Native finger pose and shape remain unchanged. Depth models only affect separate whole-object translation proposals.',
                               'Same left anchor and shared original camera for both branches; v2 uses2500 tokens, v3 default3600 tokens and actual3 sparse refinement steps.',
                               'TAPIR observations also participated in original CAD fitting.']
    evaluator.save(OUT / 'experiment_config.json', config)
    inference = {}
    for name, item in config['models'].items():
        infpath = Path(item['pointmaps']).parent / 'inference.json'
        inf = json.loads(infpath.read_text())
        assert inf['complete_requested_frames'] == list(range(80, 325))
        for f in range(80, 325):
            assert inf['frames'][str(f)]['image_sha256'] == evaluator.sha(Path(config['images']) / f'{f:06d}.png')
        inference[name] = {'manifest': str(infpath), 'sha256': evaluator.sha(infpath), 'identity': inf['identity']}
    evaluator.save(OUT / 'input_provenance.json', {'native_hands': str(STAGES['native']),
                    'native_hands_sha256': native_sha, 'reference_video': str(source_video),
                    'reference_video_sha256': evaluator.sha(source_video), 'inference': inference})
    return config


def render(config):
    evaluation = json.loads((OUT / 'evaluation.json').read_text())
    assert evaluation['config'] == config, 'Existing evaluation does not match current experiment'
    hand = dict(np.load(STAGES['native']))
    ids = hand['frame_indices']
    track, design, fk, parts = geometry()
    candidates = {m: dict(np.load(OUT / 'candidates' / f'native__{m}__left.npz'))
                  for m in config['models']}
    for candidate in candidates.values():
        for key in ['object_joint_q_rad', 'camera_T_world', 'camera_K']:
            np.testing.assert_array_equal(candidate[key], track[key])
        np.testing.assert_array_equal(candidate['base_pose_world'][:, 3:], track['base_pose_world'][:, 3:])
    folder = OUT / 'videos'
    folder.mkdir(exist_ok=True)
    stems = {'v2': 'native_hawor_moge2', 'v3_default': 'native_hawor_moge3'}
    labels = {'v2': 'Native HaWoR / MANO + MoGe-2', 'v3_default': 'Native HaWoR / MANO + MoGe-3'}
    writers = {m: Video(folder / f'{s}.mp4', 1280, 422) for m, s in stems.items()}
    comparison = Video(folder / 'moge2_vs_moge3.mp4', 1280, 844)
    renderer = pyrender.OffscreenRenderer(960, 540)
    center_points = trimesh.util.concatenate([m for _, m in object_parts(track, 200, parts, fk, design)]).vertices
    center = (np.percentile(center_points, 1, axis=0)+np.percentile(center_points, 99, axis=0))/2
    radius = max(.12, float(np.ptp(center_points, axis=0).max())*1.2)
    for k, f in enumerate(ids):
        f = int(f)
        source = cv2.imread(str(Path(config['images']) / f'{f:06d}.png'))
        assert source.shape == (540, 960, 3)
        K = hand['camera_K'][k]
        human = hand_meshes(hand, k)
        cad = trimesh.util.concatenate([m for _, m in object_parts(track, f, parts, fk, design)])
        overlays, views = [], []
        for model in stems:
            row = evaluation['records'][f'native__{model}__left'][k]
            assert row['valid'] and row['source_frame'] == f
            candidate = candidates[model]
            delta = track['camera_T_world'][f, :3, :3] @ (candidate['base_pose_world'][f, :3]-track['base_pose_world'][f, :3])
            obj = cad.copy()
            obj.apply_translation(delta)
            meshes = human+[obj]
            renderer.viewport_width, renderer.viewport_height = 960, 540
            rgb, depth, _ = visible_scene(meshes, K, renderer)
            overlay = source.copy()
            visible = depth > 0
            overlay[visible] = (.5*source[visible]+.5*rgb[visible]).astype('uint8')
            for s, mesh in enumerate(meshes):
                mesh.visual.vertex_colors = COLORS[s]
            renderer.viewport_width, renderer.viewport_height = 640, 360
            view = render_meshes(meshes, renderer, yaw=-20, center=center, radius=radius)
            overlay_cell = title(overlay, f'{labels[model]} | {f}', 'Source overlay | native fingers unchanged')
            view_cell = title(view, 'Human hands + articulated stand | fixed view', 'Left hand depth anchor | same CAD angles and scale')
            overlays.append(overlay_cell)
            views.append(view_cell)
            standalone = np.hstack([overlay_cell, view_cell])
            writers[model].add(standalone)
            if f in [100, 150, 200, 250, 300, 324]:
                cv2.imwrite(str(folder / f'{stems[model]}_{f:06d}.jpg'), standalone)
        paired = np.vstack([np.hstack(overlays), np.hstack(views)])
        comparison.add(paired)
        if f in [100, 150, 200, 250, 300, 324]:
            cv2.imwrite(str(folder / f'comparison_{f:06d}.jpg'), paired)
        if k % 30 == 0:
            print('render', f, flush=True)
    for writer in writers.values():
        writer.close()
    comparison.close()
    renderer.delete()
    evaluator.save(OUT / 'render_config.json', {'native_hand_sha256': evaluator.sha(STAGES['native']),
                    'models': config['models'], 'anchor': 'left', 'frames': ids.tolist(), 'fps': 30,
                    'camera': {'view': 'Same static yaw -20 camera as user-linked native review', 'center_camera_m': center.tolist(), 'radius_m': radius},
                    'comparison_layout': 'MoGe2 left / MoGe3 right; source overlay top / fixed3D bottom',
                    'standalone_layout': 'Source overlay left / fixed3D right', 'hand_pose_refit': False})


def validate(config):
    data = json.loads((OUT / 'evaluation.json').read_text())
    assert evaluator.verify_refs(config) == data['frozen_before'] == data['frozen_after']
    assert data['config'] == config
    checks = {}
    for path in sorted((OUT / 'videos').glob('*.mp4')):
        with av.open(str(path)) as source:
            stream = source.streams.video[0]
            assert float(stream.average_rate) == 30
            previous, count = None, 0
            for frame in source.decode(video=0):
                assert frame.pts is not None and (previous is None or frame.pts > previous)
                previous = frame.pts
                count += 1
            assert count == 245, (path, count)
            checks[path.name] = {'decoded_frames': count, 'fps': 30, 'size_wh': [stream.width, stream.height],
                                  'sha256': evaluator.sha(path), 'duration_s': count/30}
    assert len(checks) == 3
    baseline_error = data['summary']['native__baseline']['full']['object_reprojection_px_median_p95'][0]
    quality = {}
    for model in config['models']:
        summary = data['summary'][f'native__{model}__left']['full']
        quality[model] = {'reprojection_median_px': summary['object_reprojection_px_median_p95'][0],
                          'baseline_reprojection_median_px': baseline_error,
                          'base_offset_median_mm': summary['base_shift_mm_median_p95_max'][0],
                          'base_height_median_mm': summary['base_height_mm_p05_p50_p95'][1],
                          'regressed_vs_baseline': summary['object_reprojection_px_median_p95'][0] > baseline_error}
    rejected = any(q['regressed_vs_baseline'] for q in quality.values())
    evaluator.save(OUT / 'validation.json', {'videos': checks, 'native_geometry_unchanged': True,
                    'frozen_files_verified': data['frozen_after'], 'config': config,
                    'metrics': data['summary'], 'baseline_replaced': False,
                    'video_integrity_passed': True, 'quality_review': quality,
                    'reconstruction_status': 'alignment_regression_diagnostic_only' if rejected else 'requires_review',
                    'accepted_as_replacement': False})
    (OUT / 'README.md').write_text('''# 原生HaWoR/MANO + MoGe-2 / MoGe-3

**质量复核：这两支是深度对齐失败的诊断视频，不能作为改善后的重建。** 仅视频完整性通过；物体平移明显偏离原片。详见audit/README.md与validation.json的quality_review。原版支架轨迹仍保留。

用户指定的01_native_hawor_mano.mp4对应的原生手网格作为共同输入；不是当前拟合版或WiLoR版。源帧80–324，共245帧、30fps、约8.17秒。

- [MoGe-2单独视频](videos/native_hawor_moge2.mp4)
- [MoGe-3单独视频](videos/native_hawor_moge3.mp4)
- [两者对比](videos/moge2_vs_moge3.mp4)：左MoGe-2，右MoGe-3；上原片叠加，下固定三维。

单独视频左为原片叠加、右为固定三维，和用户指定视频相同布局及静态三维相机。颜色为左手青、右手蓝、CAD绿。

MoGe-2使用已完成的逐帧2500tokens pointmap；MoGe-3使用默认3600tokens及实际3步细化的逐帧pointmap，均来自同一245张RGB。复用真实推理缓存，不重新下载或重复推理。两支采用相同原生左手前表面锚、相同内参与官方Do As I Do平移尺度求解，只改变整个CAD的深度对齐平移。没有改变手指姿态、shape、整手旋转或原生人手位置；CAD尺寸、关节角及底座朝向保持一致。MoGe不是手网格生成器，两边手指形态相同是预期行为。

这是原生手网格配合两种深度的受控手物对齐比较，不是SAM3D物体生成、重新拟合手指或机器人重定向。仍可能有穿透与底座漂移，未替换冻结基线。精确输入hash、245帧观测和分支参数见input_provenance.json、experiment_config.json、evaluation.json及validation.json。

复现：在/home/guagua/bench2dex2运行 `.venv/bin/python scripts/native_hawor_moge_compare.py`；仅重渲染可添加 `--skip-evaluation`。复用的MoGe推理来源与环境见docs/MOGE3_DEPTH_COMPARISON.md。

MANO/SMPL+H was used for character animation courtesy of the Max Planck Institute for Intelligent Systems.
''')
    print(json.dumps(checks, indent=2))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--skip-evaluation', action='store_true')
    args = parser.parse_args()
    config = prepare()
    if not args.skip_evaluation:
        # Use the same audited evaluator in an isolated experiment directory.
        evaluator.OUT = OUT
        evaluator.evaluate()
    render(config)
    validate(config)


if __name__ == '__main__':
    main()
