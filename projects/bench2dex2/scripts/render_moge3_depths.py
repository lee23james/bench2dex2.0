"""Visualize fixed-geometry depth-model comparisons and translation proposals."""
import json
import os
from pathlib import Path
import sys
os.environ.setdefault('PYOPENGL_PLATFORM', 'egl')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
import av
import cv2
import numpy as np
import pyrender
import trimesh

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'runs/moge3_depth_comparison'
sys.path.insert(0, str(ROOT / 'scripts'))
from compare_hoi_methods import geometry, object_parts, hand_meshes, title, Video, COLORS
from render_hand_object_meshes import source_render
from bench2dex2.surface_reconstruction import look_at


def color_depth(values_mm, valid):
    # One range for all frames/models. Never normalize each panel independently.
    t = (np.clip(np.nan_to_num(values_mm, nan=0, posinf=120, neginf=-120), -120, 120)+120)/240
    colored = cv2.applyColorMap(np.rint(t*255).astype('uint8'), cv2.COLORMAP_TURBO)
    colored[~valid] = 245
    return colored


def frontal(meshes_camera, world_T_camera, renderer):
    scene = pyrender.Scene(bg_color=[.96, .97, .98, 1], ambient_light=[.45, .45, .45])
    for s, mesh in enumerate(meshes_camera):
        m = mesh.copy()
        m.apply_transform(world_T_camera)
        m.visual.vertex_colors = COLORS[s]
        material = pyrender.Mesh.from_trimesh(m, smooth=s<2)
        for p in material.primitives:
            p.material.doubleSided = True
            p.material.metallicFactor = 0
        scene.add(material)
    table = trimesh.creation.box(extents=[.5, .5, .0005])
    table.apply_translation([.07, 0, -.0005])
    table.visual.vertex_colors = [225, 229, 230, 255]
    scene.add(pyrender.Mesh.from_trimesh(table, smooth=False))
    center = np.array([.07, 0, .075])
    pose = look_at(center+[.8, 0, 0], center, up=np.array([0., 0., 1.]))
    np.testing.assert_allclose(pose[:3, 2], [1, 0, 0], atol=1e-12)
    scene.add(pyrender.OrthographicCamera(xmag=.54/2, ymag=.54*360/640/2, znear=.001, zfar=5), pose=pose)
    scene.add(pyrender.DirectionalLight(color=np.ones(3), intensity=1.3), pose=pose)
    rgb, _ = renderer.render(scene, flags=pyrender.RenderFlags.SKIP_CULL_FACES)
    return rgb[..., ::-1].copy()


def main():
    cfg = json.loads((OUT / 'experiment_config.json').read_text())
    evaluation = json.loads((OUT / 'evaluation.json').read_text())
    primary = cfg['primary_reference']
    ref = next(r for r in cfg['references'] if r['name'] == primary)
    hand = dict(np.load(ref['hands']))
    masks = dict(np.load(ROOT / 'runs/phone_stand_task_v1/snapshot/masks.npz'))
    track, design, fk, parts = geometry()
    ids = hand['frame_indices']
    folder = OUT / 'videos'
    folder.mkdir(exist_ok=True)
    writers = {f'{anchor}_{kind}': Video(folder / f'{anchor}_{kind}.mp4', 1280, 844)
               for anchor in ['left', 'right'] for kind in ['overlay', 'front']}
    depth_video = Video(folder / 'depth_comparison.mp4', 1920, 844)
    panels = ['baseline', 'v1', 'v2', 'v3_default']
    model_labels = {'baseline': 'Frozen hands/CAD', 'v1': 'MoGe-1', 'v2': 'MoGe-2', 'v3': 'MoGe-3 2500 tokens', 'v3_default': 'MoGe-3 default 3600 tokens'}
    renderer = pyrender.OffscreenRenderer(960, 540)
    keys = [100, 136, 148, 170, 200, 250, 300, 324]
    for k, f in enumerate(ids):
        f = int(f)
        source = cv2.imread(str(Path(cfg['images']) / f'{f:06d}.png'))
        K = hand['camera_K'][k]
        posed = object_parts(track, f, parts, fk, design)
        cad = trimesh.util.concatenate([m for _, m in posed])
        human = hand_meshes(hand, k)
        meshes = human+[cad]
        renderer.viewport_width, renderer.viewport_height = 960, 540
        rgb, reference_depth = source_render(meshes, K, renderer)
        visible = reference_depth > 0
        base_overlay = source.copy()
        base_overlay[visible] = (.5*source[visible]+.5*rgb[visible]).astype('uint8')
        world_T = np.linalg.inv(track['camera_T_world'][f])
        renderer.viewport_width, renderer.viewport_height = 640, 360
        base_front = frontal(meshes, world_T, renderer)
        for anchor in ['left', 'right']:
            overlays, fronts = [], []
            for model in panels:
                name = f'{primary}__baseline' if model == 'baseline' else f'{primary}__{model}__{anchor}'
                row = evaluation['records'][name][k]
                delta_world = np.asarray(row['base_shift_world_m'])
                delta_camera = track['camera_T_world'][f, :3, :3] @ delta_world
                if model == 'baseline':
                    overlay, view = base_overlay, base_front
                else:
                    obj = cad.copy()
                    obj.apply_translation(delta_camera)
                    candidate = human+[obj]
                    renderer.viewport_width, renderer.viewport_height = 960, 540
                    rgb, depth = source_render(candidate, K, renderer)
                    overlay = source.copy()
                    active = depth > 0
                    overlay[active] = (.5*source[active]+.5*rgb[active]).astype('uint8')
                    renderer.viewport_width, renderer.viewport_height = 640, 360
                    view = frontal(candidate, world_T, renderer)
                label = f'{model_labels[model]} | source {f}'
                shift = np.linalg.norm(delta_world)*1000
                note = f"Proposal shift {shift:.1f}mm | tips L/R {row['left']['contact_distance_mm']:.1f}/{row['right']['contact_distance_mm']:.1f}mm"
                if not row['valid']:
                    note = 'Missing depth support; baseline shown'
                overlays.append(title(overlay, label, note))
                fronts.append(title(view, label, f'{anchor} anchor | fixed frontal +X | baseline not updated'))
            for kind, cells in [('overlay', overlays), ('front', fronts)]:
                image = np.vstack([np.hstack(cells[:2]), np.hstack(cells[2:])])
                writers[f'{anchor}_{kind}'].add(image)
                if f in keys:
                    cv2.imwrite(str(folder / f'{anchor}_{kind}_{f:06d}.jpg'), image)
        anchor_row = evaluation['records'][f'{primary}__v1__left'][k]
        support = masks['masks'][k].any(0)
        geometry_rel = (reference_depth-anchor_row.get('anchor_surface_camera_m', [0, 0, 0])[2])*1000
        tiles = [title(source, f'Source RGB | {f}', 'Same 245 frames; hands and CAD reference unchanged'),
                 title(color_depth(geometry_rel, support & visible), 'Frozen geometry depth (reference only)', 'Relative camera Z to left anchor; NOT depth ground truth')]
        for model in ['v1', 'v2', 'v3', 'v3_default']:
            row = evaluation['records'][f'{primary}__{model}__left'][k]
            pm = np.load(Path(cfg['models'][model]['pointmaps']) / f'{f:06d}_pointmap.npy')
            valid = np.isfinite(pm).all(-1) & (pm[..., 2]>0) & support
            if row['valid']:
                relative = row['anchor_scale']*(pm[..., 2]-row['anchor_pointmap_m'][2])*1000
            else:
                relative, valid = np.zeros(pm.shape[:2]), np.zeros(pm.shape[:2], bool)
            tiles.append(title(color_depth(relative, valid), model_labels[model], 'Same color range: -120..+120mm relative Z; left anchor'))
        image = np.vstack([np.hstack(tiles[:3]), np.hstack(tiles[3:])])
        depth_video.add(image)
        if f in keys:
            cv2.imwrite(str(folder / f'depth_{f:06d}.jpg'), image)
        if k % 30 == 0:
            print('render', f, flush=True)
    for writer in writers.values():
        writer.close()
    depth_video.close()
    renderer.delete()
    (OUT / 'render_config.json').write_text(json.dumps({
        'reference': primary, 'frames': ids.tolist(), 'fps': 30,
        'front_view': 'World +X toward -X, +Z up; orthographic center [.07,0,.075], width .54m; fixed for every model/frame',
        'source_overlay': 'Original frozen K and input human geometry; only separate translation proposals move the object',
        'depth_color_range_mm': [-120, 120], 'depth_normalization': 'Per-frame frozen left front-surface anchor scale, same algorithm for all models',
        'fixed_geometry_is_ground_truth': False,
    }, indent=2))


if __name__ == '__main__':
    main()
