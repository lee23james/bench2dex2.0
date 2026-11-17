"""Same source keyframe/CAD/view comparisons, including honest failure diagnostics.

Sparse pilot video holds each KEYFRAME for 1 s; it is explicitly not a dense
reconstructed trajectory. --dense is allowed only with every source frame.
"""
import os
os.environ.setdefault("PYOPENGL_PLATFORM", "egl")
os.environ.setdefault("OMP_NUM_THREADS", "4")
import argparse
import json
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import av
import cv2
import numpy as np
import pyrender
from scipy.spatial.transform import Rotation
import trimesh
from omnihoi_recon.common import config, save_json, sha256
from omnihoi_recon.geometry import Asset, BODY_NAMES, transform, bone_crossings

COLORS = [[83, 194, 237, 255], [79, 132, 222, 255], [95, 197, 114, 255]]


def camera_pose(eye, center):
    back = np.array(eye, float) - center
    back /= np.linalg.norm(back)
    right = np.cross([0., 0., 1.], back)
    right /= np.linalg.norm(right)
    up = np.cross(back, right)
    T = np.eye(4)
    T[:3, :3] = np.stack([right, up, back], 1)
    T[:3, 3] = eye
    return T


def render(meshes, renderer, K=None, view="front", T_world_camera=None):
    scene = pyrender.Scene(bg_color=[.96, .97, .98, 1], ambient_light=[.45, .45, .45])
    for n, m in enumerate(meshes):
        m = m.copy()
        if K is None:
            m.apply_transform(T_world_camera)
        m.visual.vertex_colors = COLORS[min(n, 2)]
        pr = pyrender.Mesh.from_trimesh(m, smooth=n < 2)
        for primitive in pr.primitives:
            primitive.material.doubleSided = True
            primitive.material.metallicFactor = 0
        scene.add(pr)
    if K is not None:
        pose = np.diag([1., -1., -1., 1.])
        camera = pyrender.IntrinsicsCamera(K[0, 0], K[1, 1], K[0, 2], K[1, 2], znear=.001, zfar=10)
    else:
        center = np.array([.065, 0, .075])
        eye = center + (np.array([.8, 0, 0]) if view == "front" else np.array([0, -.8, 0]))
        pose = camera_pose(eye, center)
        camera = pyrender.OrthographicCamera(xmag=.27, ymag=.27 * 360 / 640, znear=.001, zfar=5)
        table = trimesh.creation.box(extents=[.5, .5, .0005])
        table.apply_translation([.065, 0, -.0005])
        table.visual.vertex_colors = [225, 229, 230, 255]
        scene.add(pyrender.Mesh.from_trimesh(table, smooth=False))
    scene.add(camera, pose=pose)
    scene.add(pyrender.DirectionalLight(color=np.ones(3), intensity=1.4), pose=pose)
    rgb, depth = renderer.render(scene, flags=pyrender.RenderFlags.SKIP_CULL_FACES)
    return rgb[..., ::-1].copy(), depth


def label(image, text, subtitle):
    im = cv2.resize(image, (640, 360))
    band = np.full((52, 640, 3), 246, np.uint8)
    cv2.putText(band, text, (12, 21), cv2.FONT_HERSHEY_SIMPLEX, .54, (25, 35, 30), 1, cv2.LINE_AA)
    cv2.putText(band, subtitle, (12, 43), cv2.FONT_HERSHEY_SIMPLEX, .42, (65, 75, 70), 1, cv2.LINE_AA)
    return np.vstack([band, im])


def legacy_object(track, f, asset):
    T = track["camera_T_world"][f].copy()
    B = np.eye(4)
    B[:3, :3] = Rotation.from_quat(track["base_pose_world"][f, 3:7]).as_matrix()
    B[:3, 3] = track["base_pose_world"][f, :3]
    return asset.whole(track["object_joint_q_rad"][f], T @ B), np.linalg.inv(T)


def triangle_diagnostics(hand, joints, obj, objects):
    sample = np.vstack([hand.vertices, hand.triangles_center])
    penetration = np.zeros(len(sample))
    # Independent true triangles, not the optimization voxel field. Component
    # signs use actual closed solids; duplicate/internal faces can overcount bones.
    for m in objects:
        lo, hi = m.bounds
        rows = np.flatnonzero(((sample >= lo) & (sample <= hi)).all(1))
        if not len(rows):
            continue
        inside = m.contains(sample[rows])
        q = rows[inside]
        if len(q):
            _, d, _ = trimesh.proximity.closest_point(m, sample[q])
            penetration[q] = np.maximum(penetration[q], d)
    _, tipdistance, _ = trimesh.proximity.closest_point(obj, joints[[4, 8, 12, 16, 20]])
    crossings = bone_crossings(obj, joints)
    return {"max_sample_penetration_mm": float(penetration.max() * 1000),
            "sample_fraction_inside": float((penetration > 1e-6).mean()),
            "samples": len(sample), "penetrating_face_area_mm2": float(hand.area_faces[penetration[len(hand.vertices):] > .0001].sum() * 1e6),
            "tip_to_object_mm": (tipdistance * 1000).tolist(),
            "bone_crossings": crossings, "crossing_fingers": sum(r["crossings"] > 0 for r in crossings)}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run", default="pilot_v1")
    p.add_argument("--stage", default="refined_dense")
    p.add_argument("--dense", action="store_true")
    p.add_argument("--output", help="Run-relative output directory (default comparison for refined_dense)")
    a = p.parse_args()
    cfg = config()
    run = ROOT / "runs" / a.run
    out = run / (a.output or ("comparison" if a.stage == "refined_dense" else f"comparison_{a.stage}"))
    out.mkdir(exist_ok=True)
    path = (run / a.stage / "hands.npz" if a.stage.startswith("refined") else
            run / "initialization" / ("wilor_raw.npz" if a.stage == "raw" else f"hands_{a.stage}.npz"))
    new = dict(np.load(path))
    ids = new["source_frame_idx"]
    if a.dense and not np.array_equal(ids, np.arange(80, 325)):
        raise ValueError("Refuse to label a sparse keyframe video as dense reconstruction")
    old = dict(np.load(Path(cfg["legacy_baseline"]) / "hands.npz"))
    selected = dict(np.load(Path(cfg["baseline"]) / "hands.npz"))
    oldtrack = np.load(Path(cfg["legacy_baseline"]) / "object_track.npz")
    selectedtrack = np.load(Path(cfg["baseline"]) / "object_track.npz")
    newtrack = np.load(run / "objects/articulated_initial.npz")
    nmap = {int(f): k for k, f in enumerate(newtrack["source_frame_idx"])}
    oldmap = {int(f): k for k, f in enumerate(old["frame_indices"])}
    selmap = {int(f): k for k, f in enumerate(selected["frame_indices"])}
    asset = Asset()
    local_components = {n: [p for p in m.split(only_watertight=False, repair=False) if p.is_watertight]
                        for n, m in asset.meshes.items()}
    renderer = pyrender.OffscreenRenderer(960, 540)
    video_path = out / ("full_comparison.mp4" if a.dense else "keyframe_comparison.mp4")
    writer = av.open(str(video_path), "w")
    stream = writer.add_stream("libx264", rate=30)
    stream.width, stream.height = 1920, 1236
    stream.pix_fmt = "yuv420p"
    stream.options = {"crf": "20", "preset": "fast"}
    records = []
    pictures = []
    # A dense run still saves every full-size inspection frame, but the two
    # summary JPEGs use at most nine frames (avoid >65k-pixel JPEG dimensions).
    overview_ids = ids[np.linspace(0, len(ids) - 1, min(9, len(ids))).astype(int)]
    baseline_hashes = {str(Path(cfg[x]) / n): sha256(Path(cfg[x]) / n)
                       for x in ["baseline", "legacy_baseline"] for n in ["hands.npz", "object_track.npz"]}
    for k, f in enumerate(ids):
        f = int(f)
        source = cv2.imread(str(run / "frames" / f"{f:06d}.png"))
        nk = nmap[f]
        oldobj, oldworld = legacy_object(oldtrack, f, asset)
        selobj, selworld = legacy_object(selectedtrack, f, asset)
        newobj = asset.whole(newtrack["object_joint_q_rad"][nk], newtrack["T_camera_base"][nk])
        newworld = np.linalg.inv(newtrack["T_camera_base"][nk])
        cols = []
        for name, z, hi, obj, world, K, track in [
            ("Previous Do As I Do adaptation", old, oldmap[f], oldobj, oldworld, old["camera_K"][oldmap[f]], oldtrack),
            ("Latest selected WiLoR/Dyn baseline", selected, selmap[f], selobj, selworld, selected["camera_K"][selmap[f]], selectedtrack),
            (f"OmniHOI-guided PARTIAL: {a.stage}", new, k, newobj, newworld, new["camera_K"], newtrack),
        ]:
            human = [trimesh.Trimesh(z["vertices_camera_m"][hi, h], z[f"faces_{side}"], process=False)
                     for h, side in enumerate(["left", "right"])]
            meshes = human + [obj]
            renderer.viewport_width, renderer.viewport_height = 960, 540
            rgb, depth = render(meshes, renderer, K=K)
            visible = depth > 0
            overlay = source.copy()
            overlay[visible] = (.5 * source[visible] + .5 * rgb[visible]).astype("uint8")
            renderer.viewport_width, renderer.viewport_height = 640, 360
            front, _ = render(meshes, renderer, view="front", T_world_camera=world)
            sideview, _ = render(meshes, renderer, view="side", T_world_camera=world)
            note = f"source {f} | " + ("30fps source timeline" if a.dense else "KEYFRAME HOLD: 1s; NOT dense motion")
            col = np.vstack([label(overlay, name, note), label(front, "Fixed front: world +X", "Same CAD, scale, camera width 540mm"),
                             label(sideview, "Fixed side: world -Y", "Unknown hooks shown at nominal zero")])
            cols.append(col)
            poses = asset.poses(track["object_joint_q_rad"][nk if z is new else f])
            if z is new:
                cb = newtrack["T_camera_base"][nk]
            else:
                cb = np.linalg.inv(world)
                B = np.eye(4)
                B[:3, :3] = Rotation.from_quat(track["base_pose_world"][f, 3:7]).as_matrix()
                B[:3, 3] = track["base_pose_world"][f, :3]
                cb = cb @ B
            components = []
            for n in BODY_NAMES:
                for m in local_components[n]:
                    mm = m.copy()
                    mm.apply_transform(cb @ poses[n])
                    components.append(mm)
            hands_diag = [triangle_diagnostics(human[h], z["joints_camera_m"][hi, h], obj, components) for h in range(2)]
            records.append({"source_frame_idx": f, "method": name, "hands": hands_diag})
        image = np.hstack(cols)
        for _ in range(1 if a.dense else 30):
            for packet in stream.encode(av.VideoFrame.from_ndarray(image, format="bgr24")):
                writer.mux(packet)
        if not cv2.imwrite(str(out / f"comparison_{f:06d}.jpg"), image):
            raise OSError(f"Failed to save inspection frame {f}")
        if f in overview_ids:
            pictures.append(cv2.resize(image, (960, 618)))
        save_json(out / ("per_frame_geometry.json" if a.dense else "per_keyframe_geometry.json"), records)
        print("Compare/geometry", f, flush=True)
    for packet in stream.encode():
        writer.mux(packet)
    writer.close()
    renderer.delete()
    sheet = np.full((len(pictures) * 618, 960, 3), 245, np.uint8)
    for i, picture in enumerate(pictures):
        sheet[i*618:(i+1)*618] = picture
    cv2.imwrite(str(out / "contact_sheet.jpg"), sheet)
    # Compact overview: all pilot frames, or nine representative dense frames.
    rows = int(np.ceil(len(pictures) / 3))
    overview = np.full((rows * 412, 1920, 3), 245, np.uint8)
    for i, picture in enumerate(pictures):
        y, x = (i // 3) * 412, (i % 3) * 640
        overview[y:y+412, x:x+640] = cv2.resize(picture, (640, 412))
    cv2.imwrite(str(out / "overview.jpg"), overview)
    with av.open(str(video_path)) as reader:
        decoded = sum(1 for _ in reader.decode(video=0))
    expected = len(ids) * (1 if a.dense else 30)
    if decoded != expected:
        raise ValueError("Comparison video frame validation failed")
    for filename, expected_hash in baseline_hashes.items():
        if sha256(filename) != expected_hash:
            raise ValueError("Frozen baseline changed during comparison")
    save_json(out / "validation.json", {"video": str(video_path), "decoded_frames": decoded, "fps": 30,
              "source_frames": ids.tolist(), "dense_reconstruction": a.dense,
              "overview_source_frames": overview_ids.tolist(),
              "keyframe_hold_seconds": None if a.dense else 1,
              "baseline_hashes_unchanged": baseline_hashes,
              "new_input": str(path), "limitations": ["Partial paper-guided pilot; inspect method.json for missing modules.",
                "Geometric vertex/face-center samples are NOT a continuous collision-free proof.",
                "Internal/overlapping component surfaces may overcount bone crossings; open decoration is excluded from volume signs, not bone intersections.",
                "No 3D ground truth; no accuracy improvement percentage is reported."]})
    print("Validated", video_path, decoded, "frames", flush=True)


if __name__ == "__main__":
    main()
