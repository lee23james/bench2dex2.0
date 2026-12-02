"""Finite tabletop collider built from JSON and offline signed-distance tests."""
import json
from pathlib import Path

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation
from scipy.optimize import brentq, minimize_scalar

from eval_suite import write_json
from penetration import STAND_PARTS
from policy_v0 import RIGHT_TIPS

OUT = Path(__file__).resolve().parent
EPS_MM = .001
TILT_DEG, TILT_STEP_DEG = 20., .5
TIP_GAP_TOLERANCE_MM = .5


def spans(frames):
    return [[int(g[0]), int(g[-1])] for g in np.split(frames, np.flatnonzero(np.diff(frames) != 1) + 1) if g.size]


def add_tabletop(spec, cfg, *, frame_origin=(0., 0., 0.), frame_rotation=None):
    """Add the fixed, finite tabletop to a MuJoCo scene in its calibrated stand frame."""
    xyz = np.asarray(cfg["size_xyz_m"], dtype=float)
    if xyz.shape != (3,) or not np.isfinite(xyz).all() or not (xyz > 0.).all():
        raise ValueError("Tabletop dimensions must be finite positive XYZ values")
    center = np.array([*cfg["center_xy_m"], cfg["top_z_m"] - xyz[2] / 2.])
    rotation = Rotation.identity() if frame_rotation is None else frame_rotation
    return spec.worldbody.add_geom(name=cfg["name"], type=mujoco.mjtGeom.mjGEOM_BOX,
                                   pos=np.asarray(frame_origin) + rotation.apply(center),
                                   quat=rotation.as_quat()[[3, 0, 1, 2]], size=xyz / 2.)


class NativeTabletop:
    def __init__(self, geometry, cfg):
        native = geometry.model
        ref_names = [mujoco.mj_id2name(native, mujoco.mjtObj.mjOBJ_GEOM, i) for i in range(native.ngeom)]
        self.geometry = geometry
        labels = geometry.newton.shape_label
        paths = [labels[i] if i >= 0 else "" for i in geometry.shape_mapping]
        self.right = [i for i, path in enumerate(paths) if "/right/" in path]
        self.tray = geometry.ids(-1 - STAND_PARTS.index("tray")).tolist()
        assert len(self.right) == 27 and len(self.tray) == 8
        self.native_ids = np.asarray(self.right + self.tray)
        self.right_names = [paths[i].split("/right/")[1] for i in self.right]
        self.base = self.body_id("_stand_base")
        self.tip_ids = [self.body_id(f"_right_r_{finger}_tip") for finger in RIGHT_TIPS[:2]]
        self.mount = self.body_id("_right_r_mount")
        self.wrist = self.body_id("_right_r_wrist")
        spec = mujoco.MjSpec()
        add_tabletop(spec, cfg)
        standalone = mujoco.MjSpec()
        add_tabletop(standalone, cfg)
        (OUT / "tabletop_box.xml").write_text(standalone.to_xml())
        self.vertices = {}
        for role, native_id in enumerate(self.native_ids):
            if native.geom_type[native_id] != mujoco.mjtGeom.mjGEOM_MESH:
                raise ValueError(f"Expected native mesh for {ref_names[native_id]}")
            mesh = native.geom_dataid[native_id]
            va, nv = native.mesh_vertadr[mesh], native.mesh_vertnum[mesh]
            fa, nf = native.mesh_faceadr[mesh], native.mesh_facenum[mesh]
            vertices = np.asarray(native.mesh_vert[va:va + nv], dtype=float)
            self.vertices[role] = vertices
            shape = spec.add_mesh(name=f"native_mesh_{role}", uservert=vertices.ravel(),
                                  userface=native.mesh_face[fa:fa + nf].ravel())
            body = spec.worldbody.add_body(name=f"carrier_{role}", mocap=True)
            body.add_geom(name=f"geom_{role}", type=mujoco.mjtGeom.mjGEOM_MESH, meshname=shape.name,
                          density=0., pos=(0., 0., 0.))
        self.model = spec.compile()
        self.data = mujoco.MjData(self.model)
        self.table = self.model.geom(cfg["name"]).id
        self.geoms = np.asarray([self.model.geom(f"geom_{i}").id for i in range(len(self.native_ids))])
        self.mocap_ids = np.asarray([self.model.body_mocapid[self.model.body(f"carrier_{i}").id]
                                     for i in range(len(self.native_ids))])
        self.sensor = [self.right_names.index(next(name for name in self.right_names if
                                                  name.startswith(f"r_{finger}_tip_sensor_frame/")))
                       for finger in RIGHT_TIPS[:2]]

    def body_id(self, suffix):
        model = self.geometry.model
        matches = [i for i in range(model.nbody)
                   if mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, i).endswith(suffix)]
        if len(matches) != 1:
            raise ValueError(f"One expected native body ending in {suffix}")
        return matches[0]

    def snapshot(self, row):
        g = self.geometry
        g.on_gpu(row)
        data = g.cpu
        data.qpos[:] = g.data.qpos.numpy()[0]
        data.mocap_pos[:] = g.data.mocap_pos.numpy()[0]
        data.mocap_quat[:] = g.data.mocap_quat.numpy()[0]
        mujoco.mj_kinematics(g.model, data)
        base = data.xpos[self.base].copy()
        rotation = Rotation.from_matrix(data.xmat[self.base].reshape(3, 3))
        ids = self.native_ids
        xyz = rotation.inv().apply(data.geom_xpos[ids] - base)
        r = rotation.inv() * Rotation.from_matrix(data.geom_xmat[ids].reshape(-1,3,3))
        points = rotation.inv().apply(data.xpos[self.tip_ids] - base)
        mount = rotation.inv().apply(data.xpos[self.mount] - base)
        wrist = rotation.inv().apply(data.xpos[self.wrist] - base)
        return xyz, r, points, mount, wrist

    def evaluate(self, xyz, rotation):
        self.data.mocap_pos[self.mocap_ids] = xyz
        self.data.mocap_quat[self.mocap_ids] = rotation.as_quat()[:, [3, 0, 1, 2]]
        mujoco.mj_kinematics(self.model, self.data)
        bound = .25
        table_dist = 1000. * np.array([mujoco.mj_geomDistance(self.model, self.data, self.table, a, bound, None)
                                       for a in self.geoms[:len(self.right)]])
        return table_dist

    def sensor_gap(self):
        geoms = self.geoms
        trays = geoms[len(self.right):]
        return 1000. * np.array([min(mujoco.mj_geomDistance(self.model, self.data, geoms[s], b, .25, None)
                                     for b in trays) for s in self.sensor])

    def native_support(self, xyz, rotation):
        return np.array([xyz[i, 2] + rotation[i].apply(self.vertices[i])[:, 2].min()
                         for i in range(len(self.right))])

    def twist_probe(self, snapshot, base_distance):
        xyz, r, points, _, _ = snapshot
        nright = len(self.right)
        self.evaluate(xyz, r)
        gap0 = self.sensor_gap()
        axis = points[1] - points[0]
        norm = np.linalg.norm(axis)
        if norm < 1e-8:
            raise ValueError("Cannot infer a wrist-only axis from coincident fingertip centers")
        axis /= norm
        midpoint = points.mean(0)

        def at(deg):
            spin = Rotation.from_rotvec(np.deg2rad(deg) * axis)
            moved = xyz.copy()
            moved[:nright] = spin.apply(xyz[:nright] - midpoint) + midpoint
            angles = Rotation.concatenate([spin * r[:nright], r[nright:]])
            dist = self.evaluate(moved, angles)
            tip_error = np.linalg.norm(spin.apply(points - midpoint) + midpoint - points, axis=1)
            return float(dist.min()), float(abs(self.sensor_gap() - gap0).max()), float(tip_error.max() * 1000.)

        grid = np.arange(-TILT_DEG, TILT_DEG + TILT_STEP_DEG, TILT_STEP_DEG)
        samples = [(float(x), *at(x)) for x in grid]
        # Refine local maxima and boundaries of the admissible sensor-gap intervals.
        for k in range(1, len(grid) - 1):
            if samples[k][1] >= samples[k-1][1] and samples[k][1] >= samples[k+1][1]:
                optimum = minimize_scalar(lambda x: -at(x)[0], bounds=(grid[k-1], grid[k+1]),
                                          method="bounded", options={"xatol": .015})
                samples.append((float(optimum.x), *at(optimum.x)))
        for first, last in zip(samples[:len(grid)-1], samples[1:len(grid)]):
            if (first[2] <= TIP_GAP_TOLERANCE_MM) == (last[2] <= TIP_GAP_TOLERANCE_MM):
                continue
            edge = brentq(lambda x: at(x)[1] - TIP_GAP_TOLERANCE_MM, first[0], last[0], xtol=1e-6)
            inside = first[0] if first[2] <= TIP_GAP_TOLERANCE_MM else last[0]
            angle = edge + np.sign(inside - edge) * 1e-5
            samples.append((float(angle), *at(angle)))
        best_any = max(samples, key=lambda x: x[1])
        eligible = [item for item in samples if item[2] <= TIP_GAP_TOLERANCE_MM]
        best = max(eligible, key=lambda x: x[1])
        return {"original_min_signed_mm": float(base_distance.min()),
                "best_wrist_twist_signed_mm": best_any[1], "best_wrist_twist_deg": best_any[0],
                "best_with_pad_gap_constraint_signed_mm": best[1], "best_with_pad_gap_constraint_twist_deg": best[0],
                "max_pad_gap_change_mm": best[2], "max_fingertip_center_displacement_mm": best[3],
                "clears_box_with_pad_gap_constraint": bool(best[1] >= -EPS_MM)}


def describe(frames, signed, top, names, mask):
    collided = (signed < -EPS_MM) & mask[:, None]
    covered = collided.any(axis=1)
    intervals = []
    for first, last in spans(frames[covered]):
        take = (frames >= first) & (frames <= last)
        per_geom = []
        for j, name in enumerate(names):
            frame_ids = np.flatnonzero(take & collided[:, j])
            if frame_ids.size:
                i = frame_ids[signed[frame_ids, j].argmin()]
                group = ("mount_flange" if name.startswith("r_mount/") else
                         "palm_wrist" if name.startswith("r_wrist/") else "finger")
                per_geom.append({"collider": name, "group": group, "frame_ranges": spans(frames[frame_ids]),
                                 "deepest_frame": int(frames[i]), "box_peak_overlap_mm": float(-signed[i, j]),
                                 "max_depth_below_top_mm": float(max(0., -top[frame_ids, j].min()))})
        per_geom.sort(key=lambda row: -row["box_peak_overlap_mm"])
        intervals.append({"frames": [first,last], "peak": per_geom[0], "colliders": per_geom})
    return {"frame_range": [int(frames[mask][0]),int(frames[mask][-1])], "colliding_frames": int(covered.sum()),
            "ranges": intervals, "peak_box_overlap_mm": max((r["peak"]["box_peak_overlap_mm"] for r in intervals), default=0.)}


def audit(geometry, frames, repaired):
    cfg = json.loads((OUT / "tabletop_config.json").read_text())
    desktop = NativeTabletop(geometry, cfg)
    snapshots = [desktop.snapshot(row) for row in repaired]
    signed = np.array([desktop.evaluate(xyz, r) for xyz, r, *_ in snapshots])
    lowest_z = np.asarray([desktop.native_support(xyz, r) for xyz, r, *_ in snapshots]) * 1000.
    overlaps = signed < -EPS_MM
    # The active overlaps sit in the box interior and resolve through the top face.
    max_native_top_difference = float(abs(signed[overlaps] - lowest_z[overlaps]).max()) if overlaps.any() else 0.
    assert max_native_top_difference < .025
    mount = np.array([m[2] for _, _, _, m, _ in snapshots]) * 1000.
    approach = describe(frames, signed, lowest_z, desktop.right_names, frames <= 128)
    grasp = describe(frames, signed, lowest_z, desktop.right_names, frames >= 129)
    crossing = (frames >= 129) & (signed.min(axis=1) < -EPS_MM)
    probe = {}
    for i in np.flatnonzero(crossing):
        sample = desktop.twist_probe(snapshots[i], signed[i])
        sample["required_upward_lift_mm"] = float(max(0., -lowest_z[i].min()))
        probe[str(frames[i])] = sample
    for interval in grasp["ranges"]:
        lo, hi = interval["frames"]
        tested = [probe[str(i)] for i in range(lo, hi + 1)]
        interval["wrist_only_probe"] = {
            "clearable_frames": [i for i in range(lo,hi+1) if probe[str(i)]["clears_box_with_pad_gap_constraint"]],
            "unclearable_frames": [i for i in range(lo,hi+1) if not probe[str(i)]["clears_box_with_pad_gap_constraint"]],
            "max_required_upward_lift_mm": max(x["required_upward_lift_mm"] for x in tested),
            "worst_remaining_overlap_with_pad_gap_constraint_mm": max(0., -min(x["best_with_pad_gap_constraint_signed_mm"] for x in tested)),
        }
    join = {}
    for frame in (126,127,128,129,130):
        i = np.searchsorted(frames,frame)
        join[str(frame)] = {"min_box_signed_mm": float(signed[i].min()), "r_mount_z_mm": float(mount[i])}
    write_json(OUT / "tabletop_audit.json", {
        "source": "reference_ring_only.npz", "geometry": cfg, "collision_method":
        "signed distance from finite MuJoCo box to the exact convex meshes of all 27 real right-hand MJWarp colliders",
        "distance_negative_is_overlap": True, "classification_tolerance_mm": EPS_MM,
        "max_box_overlap_vs_native_mesh_top_support_difference_mm": max_native_top_difference,
        "segments": {"approach": approach, "grasp_and_unfold": grasp},
        "wrist_feasibility": {"geometry_only": True, "axis": "line through the measured reference index and thumb tip centers",
                              "tested_twist_range_deg": [-TILT_DEG, TILT_DEG], "grid_step_deg": TILT_STEP_DEG,
                              "local_extrema_refined": True,
                              "max_allowed_tip_sensor_tray_gap_change_mm": TIP_GAP_TOLERANCE_MM,
                              "vertical_translation_moves_both_contact_points": True,
                              "frames": probe},
        "join_126_130": join,
    })
    np.savez_compressed(OUT / "tabletop_distances.npz", frames=frames, native_right_colliders=np.array(desktop.right_names),
                        signed_box_mm=signed, signed_to_top_mm=lowest_z, r_mount_z_mm=mount)
    print("desk", {label:(item["colliding_frames"],item["peak_box_overlap_mm"]) for label,item in
                  (("approach",approach),("grasp",grasp))}, "join",join,flush=True)
