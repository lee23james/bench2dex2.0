"""Measure normal-force compliance on the original Wuji fingertip and tray collision meshes."""

from dataclasses import dataclass, replace
from itertools import product
import math

import mujoco
import mujoco_warp as mjw
import numpy as np
import torch
import warp as wp

from contact_profile import CONTACT_PROFILES, CONTACT_SOLIMP
from eval_step0_scene import config, scene_args
from eval_suite import launch, overflow_flags, versions, write_json
from isaaclab_newton.physics import NewtonManager
from penetration import HAND_GROUPS, STAND_PARTS, reduce_contact_depth
from policy_v0 import DT, GraspScene, HIGH, LOW

FORCES = np.array([1., 2., 5., 10.], dtype=np.float32)
REFERENCE_FRAME = 137
DT_SOLVER = DT / 2
RAMP_SECONDS = .25
SETTLE_SECONDS = .75
HOLD_SECONDS = 1.
AIR_GAP_M = .0005
TRAY = STAND_PARTS.index("tray")


@dataclass
class Collider:
    label: str
    vertices: np.ndarray
    faces: np.ndarray
    properties: dict
    source_geom_id: int


def native_fixture_sources(scene):
    solver = NewtonManager._solver
    native = solver.mj_model
    newton_model = NewtonManager.get_model()
    indices = (REFERENCE_FRAME - scene.first, REFERENCE_FRAME - scene.first + 1)
    for name, asset in (("left", scene.left), ("right", scene.right), ("stand", scene.stand)):
        q = scene.ref[name][slice(*indices)].contiguous()
        asset.write_joint_state_to_sim_index(position=q, velocity=torch.zeros_like(q))
    scene.sim.forward()
    solver._update_mjc_data(solver.mjw_data, newton_model, NewtonManager.get_state_0())
    cpu = mujoco.MjData(native)
    cpu.qpos[:] = solver.mjw_data.qpos.numpy()[0]
    cpu.mocap_pos[:] = solver.mjw_data.mocap_pos.numpy()[0]
    cpu.mocap_quat[:] = solver.mjw_data.mocap_quat.numpy()[0]
    mujoco.mj_forward(native, cpu)
    shape_map = solver.mjc_geom_to_newton_shape.numpy()[0]
    labels = [newton_model.shape_label[i] if i >= 0 else "" for i in shape_map]
    selected = {
        "tray": [i for i, label in enumerate(labels) if "/stand/tray/" in label],
        **{digit: [i for i, label in enumerate(labels) if f"/right/r_{digit}_tip_sensor_frame/" in label]
           for digit in ("index_finger", "thumb")},
    }
    if not all(selected.values()):
        raise RuntimeError(f"Missing exact tray or tip sensor colliders: {selected}")
    tray_bodies = set(native.geom_bodyid[selected["tray"]])
    if len(tray_bodies) != 1:
        raise RuntimeError(f"Expected one rigid tray body, got {tray_bodies}")
    tray_id = tray_bodies.pop()
    position, rotation = cpu.xpos[tray_id], cpu.xmat[tray_id].reshape(3, 3)
    colliders = {}
    for name, ids in selected.items():
        colliders[name] = []
        for ig in ids:
            if native.geom_type[ig] != mujoco.mjtGeom.mjGEOM_MESH:
                raise RuntimeError(f"Expected a native mesh for {labels[ig]}, type {native.geom_type[ig]}")
            mesh = native.geom_dataid[ig]
            start, n = native.mesh_vertadr[mesh], native.mesh_vertnum[mesh]
            faces0, nf = native.mesh_faceadr[mesh], native.mesh_facenum[mesh]
            world = native.mesh_vert[start:start+n] @ cpu.geom_xmat[ig].reshape(3, 3).T + cpu.geom_xpos[ig]
            vertices_tray = (world - position) @ rotation
            properties = {}
            for attr in ("priority", "solmix", "solref", "solimp", "friction", "margin", "gap", "condim"):
                v = getattr(native, "geom_" + attr)[ig]
                properties[attr] = v.tolist()
            colliders[name].append(Collider(labels[ig], vertices_tray, native.mesh_face[faces0:faces0+nf].copy(),
                                            properties, ig))
    fixture = {}
    for i, name in enumerate(("index_finger", "thumb")):
        normal = np.array([0., 0., -1. if i == 0 else 1.])
        patch_xy = (np.array(LOW)[i, :2] + np.array(HIGH)[i, :2]) / 2.
        surface = tray_surface(colliders["tray"], patch_xy, normal)
        pad = min(colliders[name], key=lambda c: (c.vertices @ normal).min())
        furthest_into_contact = pad.vertices[(pad.vertices @ normal).argmin()]
        world_point = position + rotation @ furthest_into_contact
        mass = np.zeros((native.nv, native.nv))
        jac = np.zeros((3, native.nv))
        mujoco.mj_fullM(native, cpu, mass)
        mujoco.mj_jac(native, cpu, jac, None, world_point, int(native.geom_bodyid[pad.source_geom_id]))
        directional_jac = (rotation @ normal) @ jac
        effective_mass = float(1. / (directional_jac @ np.linalg.solve(mass, directional_jac)))
        if not np.isfinite(effective_mass) or effective_mass <= 0.:
            raise RuntimeError(f"Invalid {name} normal effective inertia")
        fixture[name] = {
            "normal": normal, "surface": surface, "effective_mass_kg": effective_mass,
            "tip": [replace(c, vertices=c.vertices - furthest_into_contact) for c in colliders[name]],
            "tray": colliders["tray"],
        }
    return fixture, native


def tray_surface(colliders, xy, normal):
    """Intersect a line parallel to the slider axis with authored tray triangles."""
    tris = np.concatenate([c.vertices[c.faces] for c in colliders], axis=0)
    xy0 = tris[:, 0, :2]
    a, b = tris[:, 1, :2] - xy0, tris[:, 2, :2] - xy0
    delta = xy[None] - xy0
    det = a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]
    valid = np.abs(det) > 1e-14
    a, b, delta, det, tris = a[valid], b[valid], delta[valid], det[valid], tris[valid]
    u = (delta[:, 0] * b[:, 1] - delta[:, 1] * b[:, 0]) / det
    v = (a[:, 0] * delta[:, 1] - a[:, 1] * delta[:, 0]) / det
    mask = (u >= -1e-8) & (v >= -1e-8) & (u + v <= 1. + 1e-8)
    surfaces = ((1. - u[mask] - v[mask]) * tris[mask, 0, 2]
                + u[mask] * tris[mask, 1, 2] + v[mask] * tris[mask, 2, 2])
    if not surfaces.size:
        raise RuntimeError(f"No authored tray face at {xy}")
    return np.array([*xy, surfaces[(surfaces * normal[2]).argmax()]])


def fixture_model(scene_model, fixture, profile):
    spec = mujoco.MjSpec()
    spec.option.timestep = DT_SOLVER
    spec.option.gravity = (0., 0., 0.)
    for field in ("integrator", "cone", "iterations", "ls_iterations", "ccd_iterations", "tolerance",
                  "ls_tolerance", "ccd_tolerance", "enableflags", "disableflags"):
        setattr(spec.option, field, getattr(scene_model.opt, field))
    stand = spec.worldbody.add_body(name="fixed_stand_tray")
    origin = fixture["surface"] + AIR_GAP_M * fixture["normal"]
    body = spec.worldbody.add_body(name="wuji_fingertip", pos=origin, mass=fixture["effective_mass_kg"],
                                   inertia=[1e-5] * 3, explicitinertial=True)
    body.add_joint(name="normal_slide", type=mujoco.mjtJoint.mjJNT_SLIDE, axis=fixture["normal"],
                   limited=False, damping=1.)
    for role, parent in (("tray", stand), ("tip", body)):
        for index, collider in enumerate(fixture[role]):
            name = f"{role}_{index}"
            mesh = spec.add_mesh(name=name, uservert=collider.vertices.flatten(),
                                 userface=collider.faces.flatten())
            properties = dict(collider.properties)
            if role == "tray" and profile == "stiff":
                priority, mix, solref = CONTACT_PROFILES["stiff"]
                properties.update(priority=priority, solmix=mix, solref=solref, solimp=CONTACT_SOLIMP)
            parent.add_geom(type=mujoco.mjtGeom.mjGEOM_MESH, name=name, meshname=mesh.name, **properties)
    return spec.compile()


def select_flat_patch(template, fixture):
    """Keep a face-normal stroke clear of real tray lips and perpendicular side walls."""
    model = fixture_model(template, fixture, "default")
    data = mujoco.MjData(model)
    tool = model.body("wuji_fingertip").id
    nominal = fixture["surface"][:2]
    normal = fixture["normal"]
    offsets = sorted(product(np.arange(-30, 31, 3), repeat=2), key=lambda p: p[0]**2 + p[1]**2)
    closest = None
    for offset in offsets:
        try:
            surface = tray_surface(fixture["tray"], nominal + .001 * np.asarray(offset), normal)
        except RuntimeError:
            continue
        model.body_pos[tool] = surface + AIR_GAP_M * normal
        aligned = True
        for inward_mm in (0.3, 1., 2., 3., 4., 5.):
            data.qpos[0] = -AIR_GAP_M - inward_mm * .001
            mujoco.mj_fwdPosition(model, data)
            active = [c for c in data.contact if c.dist < -1e-7]
            if not active or any(abs(float(c.frame[:3] @ normal)) < .95 for c in active):
                aligned = False
                break
        if aligned:
            return {**fixture, "surface": surface, "nominal_surface": fixture["surface"]}
        if inward_mm >= 3. and closest is None:
            closest = surface
    if closest is not None:
        return {**fixture, "surface": closest, "nominal_surface": fixture["surface"]}
    raise RuntimeError("No clear normal-load path on the original tray meshes")


@torch.inference_mode()
def measure(device, template, profile, digit, fixture):
    cpu = fixture_model(template, fixture, profile)
    model = mjw.put_model(cpu)
    data = mjw.make_data(cpu, nworld=len(FORCES), nconmax=64, njmax=128)
    names = [mujoco.mj_id2name(cpu, mujoco.mjtObj.mjOBJ_GEOM, i) for i in range(cpu.ngeom)]
    cat = [-1 - TRAY if name.startswith("tray_") else 1 + len(HAND_GROUPS) + HAND_GROUPS.index(digit)
           for name in names]
    category = wp.array(np.broadcast_to(cat, (len(FORCES), len(cat))).copy(), dtype=wp.int32, device=device)
    peak = wp.zeros((len(FORCES), 2, len(STAND_PARTS), len(HAND_GROUPS)), dtype=wp.float32, device=device)
    peak_value = wp.to_torch(peak)[:, 1, TRAY, HAND_GROUPS.index(digit)]
    force = torch.as_tensor(FORCES, device=device)
    imposed = wp.to_torch(data.qfrc_applied)[:, 0]
    velocity = wp.to_torch(data.qvel)[:, 0]
    normal_force = wp.to_torch(data.qfrc_constraint)[:, 0]

    def measure_tick():
        mjw.step(model, data)
        peak.zero_()
        c = data.contact
        wp.launch(reduce_contact_depth, dim=data.naconmax,
                  inputs=[data.nacon, c.worldid, c.geom, c.dist, category, len(HAND_GROUPS), peak], device=device)

    with wp.ScopedCapture(device=device) as graph:
        measure_tick()
    launch_step = graph.graph
    ramp_n = round(RAMP_SECONDS / DT_SOLVER)
    for i in range(ramp_n):
        imposed.copy_(-(i + 1) / ramp_n * force)
        wp.capture_launch(launch_step)
    imposed.copy_(-force)
    for _ in range(round(SETTLE_SECONDS / DT_SOLVER)):
        wp.capture_launch(launch_step)
    rows = []
    for _ in range(round(HOLD_SECONDS / DT_SOLVER)):
        wp.capture_launch(launch_step)
        rows.append(torch.stack((peak_value, normal_force, velocity)))
    series = torch.stack(rows).cpu().numpy()
    if overflow_flags(data) or not np.isfinite(series).all():
        raise RuntimeError(f"Invalid solver fixture result for {digit}/{profile}")
    count = int(data.nacon.numpy()[0])
    contact = data.contact
    distances = contact.dist.numpy()[:count]
    world = contact.worldid.numpy()[:count]
    frames = contact.frame.numpy()[:count]
    solref = contact.solref.numpy()[:count]
    report = []
    for i, target in enumerate(FORCES):
        depth, reaction, speed = series[:, :, i].T
        within = (np.abs(reaction - target) <= max(.05, .05 * target)).mean()
        active = (distances <= 0.) & (world == i)
        if not active.any() or within < .95 or np.abs(speed).max() > .001 or depth.min() <= 0.:
            raise RuntimeError(f"Unstable normal load {digit}/{profile}/{target}: "
                               f"within={within}, maxspeed={np.abs(speed).max()}, active={int(active.sum())}, "
                               f"maxdepth={depth.max()}, reaction={np.median(reaction)}")
        normal_projection = np.abs(frames[active, 0, 2])
        if normal_projection.min() < .95:
            raise RuntimeError(f"Misaligned load {digit}/{profile}/{target}: patch={fixture['surface']}, "
                               f"normals={frames[active, 0]}, depths={distances[active]}, "
                               f"projection={normal_projection}, force={np.median(reaction)}")
        expected = .009 if profile == "stiff" else .020
        np.testing.assert_allclose(solref[active, 0], expected, rtol=0., atol=1e-6)
        report.append({
            "profile": profile, "digit": digit, "target_normal_n": float(target),
            "normal_reaction_n": {"median": float(np.median(reaction)), "max": float(reaction.max()),
                                  "samples_within_tolerance_fraction": float(within)},
            "depth_mm": {"median": float(np.median(depth)), "max": float(depth.max())},
            "max_slide_speed_m_s": float(np.abs(speed).max()), "samples": len(depth),
            "last_loaded_contact_normal_abs_cosine_min": float(normal_projection.min()),
            "measured_contact_solref_s": float(solref[active, 0].mean()),
        })
    return report, series


@torch.inference_mode()
def run_solver(device, output):
    work = output / "normal_load"
    work.mkdir(exist_ok=True)
    args = scene_args(device, 83, 1, 0., work)
    args.stiff_stand = False
    cfg = config(device, cuda_graph=False)
    cases, arrays, fixtures = [], {}, {}
    with launch(cfg, device), wp.ScopedDevice(device):
        scene = GraspScene(cfg, args)
        sources, template = native_fixture_sources(scene)
        for digit, source in sources.items():
            fixture = select_flat_patch(template, source)
            print(digit, "patch", fixture["surface"], "mass", fixture["effective_mass_kg"], flush=True)
            fixtures[digit] = {
                "footprint_tray_local_mm": (fixture["surface"] * 1000.).tolist(),
                "nominal_roi_center_on_tray_mm": (fixture["nominal_surface"] * 1000.).tolist(),
                "normal_tray_local": fixture["normal"].tolist(),
                "effective_normal_mass_kg": fixture["effective_mass_kg"],
                "tray_source_geom_labels": [c.label for c in fixture["tray"]],
                "tip_source_geom_labels": [c.label for c in fixture["tip"]],
            }
            for profile in ("stiff", "default"):
                rows, series = measure(device, template, profile, digit, fixture)
                cases.extend(rows)
                arrays[f"{profile}_{digit}"] = series
                print(profile, digit, [(c["target_normal_n"], c["depth_mm"]["median"]) for c in rows], flush=True)
    worst_median = max(c["depth_mm"]["median"] for c in cases
                       if c["profile"] == "stiff" and c["target_normal_n"] == 10.)
    worst_max = max(c["depth_mm"]["max"] for c in cases
                    if c["profile"] == "stiff" and c["target_normal_n"] == 10.)
    rounded = math.ceil((worst_median + 1.) / .5) * .5
    np.savez_compressed(work / "steady_samples.npz", normal_force_n=FORCES,
                        columns=["depth_mm", "normal_reaction_n", "slide_speed_m_s"], **arrays)
    write_json(output / "solver_floor.json", {
        "fixtures": fixtures, "reference_orientation_frame": REFERENCE_FRAME,
        "method": ("MJWarp fixed tray and original tray/fingertip contact meshes. Use their exact native "
                   "contact properties, constrain fingertip to normal motion with its Jacobian-derived "
                   "normal effective mass, apply known force and verify solved normal reaction."),
        "clearance_before_load_mm": AIR_GAP_M * 1000., "solver_hz": 240, "ramp_s": RAMP_SECONDS,
        "settle_s": SETTLE_SECONDS, "steady_hold_s": HOLD_SECONDS,
        "samples_npz": "normal_load/steady_samples.npz", "sample_axes": ["physics_substep", "column", "target_force"],
        "cases": cases, "runtime": versions(),
        "recommended_threshold": {
            "profile": "stiff", "10n_floor_worst_digit_median_mm": worst_median,
            "10n_worst_observed_max_mm": worst_max, "margin_mm": 1., "rounding_mm": .5,
            "rounding": "up to preserve the 1 mm margin", "rounded_threshold_mm": rounded,
            "recommended_strict_mm": 2. if rounded <= 1. else rounded,
        },
    })
