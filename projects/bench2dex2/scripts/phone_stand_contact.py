"""Shared articulated-object adapter: official Sharpa/Mink, native MuJoCo4 MPC.

This is an experimental articulated adaptation of Do As I Do, NOT its unchanged
rigid-object optimizer. Simulated objects have no actuators or runtime qpos writes.
Only robot position-actuator targets (finite forces) may change during execution.
"""
import argparse
import copy
import hashlib
import json
import os
from pathlib import Path
import sys
import time
import xml.etree.ElementTree as ET

os.environ.setdefault('MUJOCO_GL', 'egl')
import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[1]
SNAP = ROOT / 'runs/phone_stand_task_v1/snapshot'
OUT = ROOT / 'runs/phone_stand_contact_dynamics'
ROBOT = ROOT / 'third_party/do-as-i-do/retargeting/retargeting/assets/robots/sharpa'
SIDES = ['left', 'right']
FINGERS = ['thumb', 'index', 'middle', 'ring', 'pinky']
TIPS = [4, 8, 12, 16, 20]
MCP = [1, 5, 9, 13, 17]


def write(path, obj):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False))


def numbers(x):
    return ' '.join(f'{v:.12g}' for v in np.asarray(x).ravel())


def quat(R):
    return Rotation.from_matrix(R).as_quat()[[3, 0, 1, 2]]


def make_displacement_collision_limit(mink, model, pairs):
    class DisplacementCollisionLimit(mink.CollisionAvoidanceLimit):
        def compute_qp_inequalities(self, configuration, dt):
            # Mink 1.1 builds its QP in delta-q, whereas this version's
            # CollisionAvoidanceLimit divides clearance by dt. Unit dt bounds
            # displacement by clearance, rather than clearance/dt.
            return super().compute_qp_inequalities(configuration, 1.0)
    return DisplacementCollisionLimit(model, pairs, gain=.65,
                                      minimum_distance_from_collisions=.0003,
                                      collision_detection_distance=.008)


def config():
    return json.loads((ROOT / 'configs/phone_stand_contact.json').read_text())


def read_reference():
    h = np.load(SNAP / 'hands.npz')
    o = np.load(SNAP / 'object_track.npz')
    c = np.load(ROOT / 'runs/phone_stand_task_v1/contact_samples.npz')
    g = json.loads((ROOT / 'runs/gravity_audit/report.json').read_text())
    S = np.asarray(g['sim_T_frozen_world'])
    ids = h['frame_indices']
    return dict(ids=ids, time=h['timestamp_s'], joints=c['world_joints_m'] @ S[:3, :3].T,
                candidate=c['contact_candidate'], S=S, object_q=o['object_joint_q_rad'][ids, :2],
                base=o['base_pose_world'][ids], camera_T_sim=o['camera_T_world'][ids] @ np.linalg.inv(S))


def model_contract(model):
    actuated = [mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, int(j)) for j in model.actuator_trnid[:, 0]]
    assert all(n and n.startswith(('left_', 'right_')) for n in actuated), actuated
    assert model.neq == 0 and model.nmocap == 0
    assert np.isclose(np.linalg.norm(model.opt.gravity), 9.81)
    assert np.all(model.actuator_forcelimited)
    assert np.all(np.isfinite(model.actuator_forcerange))
    return {'object_actuators': [], 'equality_constraints': 0, 'mocap_bodies': 0,
            'actuated_joints': actuated, 'actuator_force_ranges': model.actuator_forcerange.tolist(),
            'gravity': model.opt.gravity.tolist(), 'object_qpos_runtime_writes': 0,
            'object_external_forces': 'none; qfrc_applied and xfrc_applied remain zero',
            'wrist_support': 'Finite-force world-mounted Cartesian wrist stages; no robot arms/reachability model.'}


def build_scene(free=False):
    cfg = config()
    ref = read_reference()
    S = ref['S']
    root = ET.parse(ROOT / 'runs/phone_stand_task_v1/simulation/replay.xml').getroot()
    root.set('model', 'phone_stand_sharpa_contact_free' if free else 'phone_stand_sharpa_contact_fixed')
    root.find('compiler').set('meshdir', '/')
    root.find('option').set('timestep', str(cfg['sim_dt']))
    root.find('option').set('iterations', '40')
    root.find('option').set('solver', 'Newton')
    flag = root.find('option/flag')
    flag.set('filterparent', 'enable')
    root.remove(root.find('actuator'))
    for mesh in root.findall('asset/mesh'):
        mesh.set('file', str(SNAP / 'asset/generated/meshes' / mesh.get('file')))
    asset = root.find('asset')
    world = root.find('worldbody')
    base = world.find("body[@name='base']")
    B = np.eye(4)
    B[:3, :3] = Rotation.from_quat(ref['base'][0, 3:]).as_matrix()
    B[:3, 3] = ref['base'][0, :3]
    B = S @ B
    base.set('pos', numbers(B[:3, 3]))
    base.set('quat', numbers(quat(B[:3, :3])))
    if free:
        ET.SubElement(base, 'freejoint', name='stand_free_base')
    floor = world.find("geom[@name='floor']")
    floor.set('quat', numbers(quat(S[:3, :3])))
    floor.set('contype', '1')
    floor.set('conaffinity', '14')
    floor.set('friction', numbers([cfg['contact_friction'], .005, .0001]))
    for k, name in enumerate(['lower_hinge', 'upper_hinge']):
        j = root.find(f".//joint[@name='{name}']")
        j.set('frictionloss', str(cfg['joint_friction_nm'][k] * cfg['friction_scale']))
    for geom in base.findall('.//geom'):
        if geom.get('contype', '1') == '0':
            continue
        geom.set('contype', '2')
        geom.set('conaffinity', '15')
        geom.set('friction', numbers([cfg['contact_friction'], .005, .0001]))
        geom.set('margin', '0')
    act = ET.SubElement(root, 'actuator')
    for side in SIDES:
        src = ET.parse(ROBOT / f'{side}.xml').getroot()
        for mesh in src.findall('asset/mesh'):
            mesh.set('file', str(ROBOT / 'meshes' / mesh.get('file')))
            asset.append(mesh)
        body = copy.deepcopy(src.find('worldbody/body'))
        for j in body.findall('.//joint'):
            name = j.get('name')
            setting = cfg['wrist_translation' if '_pos_' in name else 'wrist_rotation' if '_rot_' in name else 'finger']
            j.set('damping', '0.01' if '_pos_' in name or '_rot_' in name else '0.005')
            j.set('armature', '0.001' if '_pos_' in name or '_rot_' in name else '0.00003')
            j.set('frictionloss', '0.0')
            j.set('solreflimit', numbers(cfg['robot_joint_limit_solref']))
            j.set('solimplimit', '.99 .999 .001')
            j.set('margin', str(cfg['robot_joint_limit_margin_rad']))
            lim = setting['force_limit']
            ET.SubElement(act, 'position', name=f'{name}_finite_position', joint=name,
                          kp=str(setting['kp']), kv=str(setting['kv']),
                          ctrllimited='true', ctrlrange=j.get('range'),
                          forcelimited='true', forcerange=numbers([-lim, lim]))
        for geom in body.findall('.//geom'):
            if geom.get('name', '').startswith('collision_hand_'):
                geom.set('contype', '4' if side == 'right' else '8')
                geom.set('conaffinity', '15')
                geom.set('density', '0')
                geom.set('condim', '3')
                geom.set('friction', numbers([cfg['contact_friction'], .005, .0001]))
                geom.set('rgba', '.35 .55 .85 .30' if side == 'right' else '.9 .6 .2 .30')
            else:
                geom.set('contype', '0')
                geom.set('conaffinity', '0')
        palm_body = body.find(f".//body[@name='{side}_hand_C_MC']")
        ET.SubElement(palm_body, 'site', name=f'{side}_wrist', pos='0 0 0', size='.002', rgba='1 0 0 1', group='3')
        # A touch sensor measures forces through a small fingertip volume. Exact
        # per-pair solver forces are independently logged by mj_contactForce.
        for site in body.findall('.//site'):
            if site.get('name') in [f'{side}_{f}_tip' for f in FINGERS]:
                site.set('type', 'sphere')
                site.set('size', '.014')
                site.set('group', '3')
        world.append(body)
    # Explicit exclusions only for connected stand parts; no object weld/support.
    contact = ET.SubElement(root, 'contact')
    for a, b in [('base', 'arm'), ('arm', 'tray'), ('tray', 'hook_left'), ('tray', 'hook_right')]:
        ET.SubElement(contact, 'exclude', body1=a, body2=b)
    # Collision capsules overlap at anatomical joints by construction. With the
    # two-DoF intermediary bodies in Sharpa, MuJoCo's immediate-parent filter
    # alone does not remove these connected-link overlaps.
    geom_parent = {g.get('name'): b.get('name') for b in world.findall('.//body') for g in b.findall('geom')}
    excluded = set()
    for side in SIDES:
        for f in FINGERS:
            chain = [f'collision_hand_{side}_{f}_{i}' for i in range(3)]
            for a, b in [(chain[0], chain[1]), (chain[1], chain[2]), (chain[2], f'collision_hand_{side}_palm_0')]:
                pair = tuple(sorted([geom_parent[a], geom_parent[b]]))
                if pair[0] != pair[1] and pair not in excluded:
                    ET.SubElement(contact, 'exclude', body1=pair[0], body2=pair[1])
                    excluded.add(pair)
    sensors = ET.SubElement(root, 'sensor')
    for name in ['lower_hinge', 'upper_hinge']:
        ET.SubElement(sensors, 'jointpos', name=name, joint=name)
    for name in ['base', 'arm', 'tray']:
        ET.SubElement(sensors, 'framepos', name=f'{name}_pos', objtype='body', objname=name)
        ET.SubElement(sensors, 'framequat', name=f'{name}_quat', objtype='body', objname=name)
    for side in SIDES:
        for label in ['wrist', 'palm'] + [f'{f}_tip' for f in FINGERS]:
            name = f'{side}_{label}'
            ET.SubElement(sensors, 'framepos', name=name, objtype='site', objname=name)
        for f in FINGERS:
            ET.SubElement(sensors, 'touch', name=f'{side}_{f}_touch', site=f'{side}_{f}_tip')
    path = OUT / ('free.xml' if free else 'fixed.xml')
    ET.indent(root)
    ET.ElementTree(root).write(path, encoding='unicode')
    model = mujoco.MjModel.from_xml_path(str(path))
    write(path.with_suffix('.contract.json'), model_contract(model))
    return model


def joints_for_actuators(model):
    joints = model.actuator_trnid[:, 0]
    return model.jnt_qposadr[joints], model.jnt_dofadr[joints]


def seed_wrist(model, data, ref, k, side):
    s = SIDES.index(side)
    local = []
    # Neutral robot MCP positions are in the wrist frame when its stage is zero.
    for label in ['wrist'] + [f'{f}_mcp' for f in FINGERS]:
        local.append(data.site(f'{side}_{label}').xpos.copy())
    local = np.asarray(local)
    target = ref['joints'][k, s, [0] + MCP]
    R, _ = Rotation.align_vectors(local[1:] - local[0], target[1:] - target[0])
    R = R.inv()
    xyz = target[0]
    angles = R.as_euler('XYZ')
    for label, v in zip(['pos_x', 'pos_y', 'pos_z', 'rot_x', 'rot_y', 'rot_z'], np.r_[xyz, angles]):
        data.qpos[model.joint(f'{side}_{label}').qposadr[0]] = v
    return R.as_matrix()


def surface_targets(model, ref, cfg):
    """Project active contact candidates onto their CAD part, offset for robot pad.

    This is an embodiment/contact adjustment, not an edit to the frozen human fit.
    Nearest-triangle normals only come from CAD, not unobserved physical contact.
    """
    import trimesh
    xml = ET.parse(SNAP / 'asset/generated/phone_stand.xml').getroot()
    mesh_files = {x.get('name'): SNAP / 'asset/generated/meshes' / x.get('file') for x in xml.findall('asset/mesh')}
    parts = []
    for body in xml.findall('.//body'):
        for geom in body.findall('geom'):
            if geom.get('type') != 'mesh' or geom.get('group', '0') == '3':
                continue
            mesh = trimesh.load(mesh_files[geom.get('mesh')], force='mesh', process=False)
            if geom.get('pos'):
                mesh.apply_translation(np.fromstring(geom.get('pos'), sep=' '))
            parts.append({'body': body.get('name'), 'mesh': mesh})
    meshes = {n: trimesh.util.concatenate([p['mesh'] for p in parts if p['body'] == n]) for n in ['base', 'arm', 'tray']}
    targets = ref['joints'][:, :, TIPS].copy()
    anchors = np.zeros((len(targets), 2, 5, 3))
    body_ids = np.full((len(targets), 2, 5), -1, int)
    data = mujoco.MjData(model)
    qa = [model.joint(n).qposadr[0] for n in ['lower_hinge', 'upper_hinge']]
    for k in range(len(targets)):
        data.qpos[qa] = ref['object_q'][k]
        mujoco.mj_forward(model, data)
        for s in range(2):
            for finger in range(5):
                active = np.flatnonzero(ref['candidate'][k, s, finger])
                if not len(active):
                    continue
                b = int(active[0])
                name = ['base', 'arm', 'tray'][b]
                bd = data.body(name)
                R = bd.xmat.reshape(3, 3)
                x = R.T @ (targets[k, s, finger] - bd.xpos)
                closest, dist, tri = trimesh.proximity.closest_point(meshes[name], x[None])
                normal = meshes[name].face_normals[tri[0]]
                # Use the outward CAD normal, never point toward an interior fit.
                local = closest[0] + cfg['fingertip_surface_offset_m'] * normal
                targets[k, s, finger] = R @ local + bd.xpos
                anchors[k, s, finger] = local
                body_ids[k, s, finger] = b
    # Ramp contact changes; binary candidate boundaries otherwise cause IK jumps.
    from scipy.ndimage import gaussian_filter1d
    delta = targets - ref['joints'][:, :, TIPS]
    targets = ref['joints'][:, :, TIPS] + gaussian_filter1d(delta, 1.5, axis=0)
    return targets, anchors, body_ids


def ik(mode='collision'):
    import mink
    cfg = config()
    if mode == 'balanced':
        cfg['ik_wrist_position_cost'] = 12
        cfg['ik_wrist_rotation_cost'] = 1.5
    ref = read_reference()
    m = build_scene(False)
    build_scene(True)
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    orientations = {side: seed_wrist(m, d, ref, 0, side) for side in SIDES}
    for s in SIDES:
        d.qpos[m.joint(f'{s}_pos_z').qposadr[0]] += .20
    for s in SIDES:
        for j in range(m.njnt):
            n = m.joint(j).name
            if n.startswith(s) and any(x in n for x in ['_PIP', '_DIP', '_MCP_FE']):
                d.qpos[m.jnt_qposadr[j]] = .1
    c = mink.Configuration(m, q=d.qpos)
    tips, anchors, body_ids = surface_targets(m, ref, cfg)
    wrist = [mink.FrameTask(f'{s}_wrist', 'site', cfg['ik_wrist_position_cost'], cfg['ik_wrist_rotation_cost'], lm_damping=.01) for s in SIDES]
    fingers = [mink.FrameTask(f'{s}_{f}_tip', 'site', cfg['ik_tip_cost'], 0, lm_damping=.01) for s in SIDES for f in FINGERS]
    posture = mink.PostureTask(m, cost=.005)
    posture.set_target(c.q)
    qa, va = joints_for_actuators(m)
    speeds = {}
    for j in m.actuator_trnid[:, 0]:
        name = m.joint(int(j)).name
        speeds[name] = cfg['wrist_translation' if '_pos_' in name else 'wrist_rotation' if '_rot_' in name else 'finger']['speed_limit']
    # Zero object velocity constraint in IK: the one shared stand is a fixed
    # reference during IK only. No analogous overwrite exists in simulate().
    for name in ['lower_hinge', 'upper_hinge']:
        speeds[name] = 1e-12
    limits = [mink.ConfigurationLimit(m), mink.VelocityLimit(m, speeds)]
    geom_by_side = {s: [g for g in range(m.ngeom) if (m.geom(g).name or '').startswith(f'collision_hand_{s}_')] for s in SIDES}
    objects = [g for g in range(m.ngeom) if m.geom_contype[g] in [1, 2]]
    pairs = [(geom_by_side[s], objects) for s in SIDES] + [(geom_by_side['left'], geom_by_side['right'])]
    for side in SIDES:
        for a in geom_by_side[side]:
            for b in geom_by_side[side]:
                if a >= b:
                    continue
                na, nb = m.geom(a).name, m.geom(b).name
                fa, fb = na.split('_')[-2], nb.split('_')[-2]
                ia, ib = int(na.split('_')[-1]), int(nb.split('_')[-1])
                connected = (fa == fb and abs(ia - ib) <= 1) or ('palm' in [fa, fb] and (ib if fa == 'palm' else ia) == 2)
                if not connected:
                    pairs.append(([a], [b]))
    if mode == 'native_comparison':
        # Retain the installed Mink 1.1 clearance convention as an explicit
        # comparison pose generator, never claim it is collision-free IK.
        limits.append(mink.CollisionAvoidanceLimit(m, pairs, gain=.65, minimum_distance_from_collisions=.0003, collision_detection_distance=.008))
    elif mode != 'fingertip':
        limits.append(make_displacement_collision_limit(mink, m, pairs))
    object_qa = [m.joint(n).qposadr[0] for n in ['lower_hinge', 'upper_hinge']]
    qlist, errors, wrist_errors, collision_mm = [], [], [], []
    # Reference palm orientation from a rigid fit of wrist/MCP landmarks.
    neutral = mujoco.MjData(m)
    mujoco.mj_forward(m, neutral)
    robot_mcp = {s: np.array([neutral.site(f'{s}_{f}_mcp').xpos for f in FINGERS]) for s in SIDES}
    start = time.monotonic()
    for k in range(len(ref['ids'])):
        c.data.qpos[object_qa] = ref['object_q'][k]
        c.update()
        for s, side in enumerate(SIDES):
            human = ref['joints'][k, s]
            R, _ = Rotation.align_vectors(human[MCP] - human[0], robot_mcp[side])
            wrist[s].set_target(mink.SE3.from_rotation_and_translation(mink.SO3.from_matrix(R.as_matrix()), human[0]))
        for task, xyz in zip(fingers, tips[k].reshape(-1, 3)):
            task.set_target(mink.SE3.from_translation(xyz))
        posture.set_target(c.q.copy())
        steps = 220 if k == 0 else cfg['ik_substeps']
        dt = .02 if k == 0 else cfg['reference_dt'] / steps
        for _ in range(steps):
            v = mink.solve_ik(c, [*wrist, *fingers, posture], dt, 'daqp', damping=1e-4, limits=limits)
            c.integrate_inplace(v, dt)
            c.data.qpos[object_qa] = ref['object_q'][k]
            c.update()
        mujoco.mj_forward(m, c.data)
        qlist.append(c.q.copy())
        actual = np.array([c.data.site(f'{s}_{f}_tip').xpos for s in SIDES for f in FINGERS]).reshape(2, 5, 3)
        errors.append(np.linalg.norm(actual - tips[k], axis=-1))
        wrist_errors.append([np.linalg.norm(c.data.site(f'{s}_wrist').xpos - ref['joints'][k, z, 0]) for z, s in enumerate(SIDES)])
        collision_mm.append(max([0.] + [-x.dist * 1000 for x in c.data.contact]))
        if k % 40 == 0:
            print('IK', int(ref['ids'][k]), 'tip mm', np.mean(errors[-1], axis=1) * 1000, flush=True)
    q = np.array(qlist)
    steps = np.abs(np.diff(q[:, qa], axis=0)) / cfg['reference_dt']
    errors = np.asarray(errors)
    report = {'mujoco_version': mujoco.__version__, 'robot': cfg['robot'], 'frames': len(q),
              'tip_error_mm_median_p95_by_hand': np.percentile(errors * 1000, [50, 95], axis=(0, 2)).tolist(),
              'wrist_error_mm_median_p95_by_hand': np.percentile(np.array(wrist_errors) * 1000, [50, 95], axis=0).tolist(),
              'max_kinematic_proxy_penetration_mm': float(max(collision_mm)),
              'max_translation_speed_m_s': float(steps[:, [('_pos_' in m.joint(int(j)).name) for j in m.actuator_trnid[:, 0]]].max()),
              'max_angular_speed_rad_s': float(steps[:, [('_pos_' not in m.joint(int(j)).name) for j in m.actuator_trnid[:, 0]]].max()),
              'finite': bool(np.isfinite(q).all()), 'runtime_s': time.monotonic() - start,
              'status': 'collision_aware_kinematic_reference_physics_validation_required' if mode in ['collision', 'balanced'] else 'comparison_pose_candidate_kinematic_collisions_unresolved',
              'ik_mode': mode,
              'ik_wrist_position_cost': cfg['ik_wrist_position_cost'],
              'ik_wrist_rotation_cost': cfg['ik_wrist_rotation_cost'],
              'contact_target_source': 'frozen candidate + nearest CAD surface + 8mm robot pad offset; not measured contacts',
              'contract': model_contract(m)}
    prefix = 'ik' if mode == 'collision' else f'ik_{mode}'
    np.savez_compressed(OUT / f'{prefix}_reference.npz', frame_indices=ref['ids'], timestamp_s=ref['time'],
                        qpos=q, controls=q[:, qa], tip_targets=tips, contact_anchors_local=anchors,
                        contact_body_ids=body_ids, tip_error_m=errors, object_q=ref['object_q'])
    write(OUT / f'{prefix}_report.json', report)
    print(json.dumps({k: v for k, v in report.items() if k != 'contract'}, indent=2))


def sensor_layout(m):
    return {m.sensor(i).name: slice(int(m.sensor_adr[i]), int(m.sensor_adr[i] + m.sensor_dim[i])) for i in range(m.nsensor)}


def quat_rotate(q, v):
    """Broadcast wxyz quaternions rotating 3D vectors."""
    t = 2 * np.cross(q[..., 1:], v)
    return v + q[..., :1] * t + np.cross(q[..., 1:], t)


def contact_metrics(m, d):
    rows = []
    max_pen = 0.
    for i, c in enumerate(d.contact):
        a, b = m.geom(c.geom1).name or '', m.geom(c.geom2).name or ''
        kind_a = 'right' if a.startswith('collision_hand_right') else 'left' if a.startswith('collision_hand_left') else 'table' if a == 'floor' else 'stand'
        kind_b = 'right' if b.startswith('collision_hand_right') else 'left' if b.startswith('collision_hand_left') else 'table' if b == 'floor' else 'stand'
        force = np.zeros(6)
        mujoco.mj_contactForce(m, d, i, force)
        max_pen = max(max_pen, -float(c.dist))
        rows.append({'geom1': a, 'geom2': b, 'kind1': kind_a, 'kind2': kind_b,
                     'normal_force_n': float(force[0]), 'tangent_force_n': float(np.linalg.norm(force[1:3])),
                     'contact_basis_world_rows': c.frame.reshape(3, 3).tolist(),
                     'wrench_in_contact_frame': force.tolist(),
                     'distance_m': float(c.dist), 'position_m': c.pos.tolist()})
    return rows, max_pen


class Planner:
    """Native MuJoCo C++ batched rollout CEM with shared articulated sensors.

    Keeps nominal IK candidate in every iteration. Optimizes smooth bounded
    wrist/finger offsets, not object forces. The final physical simulation uses
    exactly the same bounded position actuators, gravity and contact model.
    """
    def __init__(self, model, ik, cfg, right_only):
        self.m, self.ik, self.cfg = model, ik, cfg
        self.opt = cfg['mpc']
        self.rng = np.random.default_rng(self.opt['seed'])
        self.layout = sensor_layout(model)
        self.pool = [mujoco.MjData(model) for _ in range(self.opt['threads'])]
        self.qa, _ = joints_for_actuators(model)
        self.mapping = np.zeros((14, model.nu))
        self.sigma = []
        for s, side in enumerate(SIDES):
            for k, label in enumerate(['pos_x', 'pos_y', 'pos_z', 'rot_x', 'rot_y', 'rot_z']):
                j = model.joint(f'{side}_{label}').id
                self.mapping[7 * s + k, np.flatnonzero(model.actuator_trnid[:, 0] == j)] = 1
            for a, j in enumerate(model.actuator_trnid[:, 0]):
                n = model.joint(int(j)).name
                if n.startswith(side) and any(v in n for v in ['_PIP', '_DIP', '_MCP_FE', '_thumb_IP']):
                    self.mapping[7 * s + 6, a] = 1
            self.sigma += [self.opt['translation_noise_m']] * 3 + [self.opt['rotation_noise_rad']] * 3 + [self.opt['finger_noise_rad']]
        self.sigma = np.array(self.sigma)
        if right_only:
            self.mapping[:7] = 0
        self.normal = read_reference()['S'][:3, 2]
        self.previous = np.zeros((2, 14))
        self.last_control = None

    def plan(self, data, k, nominal):
        from mujoco import rollout
        m, opt, ik = self.m, self.opt, self.ik
        horizon, substeps = opt['horizon_frames'], int(round(self.cfg['reference_dt'] / self.cfg['sim_dt']))
        # Two offset knots interpolated through the horizon prevent white-noise
        # actuator commands and keep the sampled action dimension manageable.
        n = opt['samples']
        index = np.minimum(k + np.arange(horizon), len(ik['controls']) - 1)
        target = ik['controls'][index].copy()
        if nominal is not None:
            left = [m.joint(int(j)).name.startswith('left_') for j in m.actuator_trnid[:, 0]]
            target[:, left] = nominal[left]
        base0 = data.body('base').xpos.copy()
        state = np.empty(mujoco.mj_stateSize(m, mujoco.mjtState.mjSTATE_FULLPHYSICS))
        mujoco.mj_getState(m, data, state, mujoco.mjtState.mjSTATE_FULLPHYSICS)
        mean, std = self.previous.copy(), np.broadcast_to(self.sigma, (2, 14)).copy()
        best_cost, best_offset, baseline_cost = np.inf, np.zeros_like(mean), None
        for iteration in range(opt['iterations']):
            noise = self.rng.normal(size=(n, 2, 14))
            samples = np.clip(mean + noise * std, -3 * self.sigma, 3 * self.sigma)
            samples[0] = 0
            samples[1] = mean
            blend = np.linspace(0, 1, horizon)[None, :, None]
            offsets = samples[:, 0, None] * (1 - blend) + samples[:, 1, None] * blend
            controls = target[None] + offsets @ self.mapping
            controls = np.clip(controls, m.actuator_ctrlrange[:, 0], m.actuator_ctrlrange[:, 1])
            # Per-joint velocity bounds also apply at the first executed knot.
            prev = data.ctrl.copy() if self.last_control is None else self.last_control
            speeds = actuator_speeds(m, self.cfg) * self.cfg['reference_dt']
            for t in range(horizon):
                controls[:, t] = np.clip(controls[:, t], prev - speeds, prev + speeds)
                prev = controls[:, t]
            dense = np.repeat(controls, substeps, axis=1)
            states, sensors = rollout.rollout(m, self.pool, np.broadcast_to(state, (n, len(state))), dense, persistent_pool=True)
            # Include actual substep maxima in collision/force costs; matching
            # only endpoints could hide explosive intermediate contacts.
            costs = self.cost(sensors, states, index, substeps, base0, controls, samples)
            if iteration == 0:
                baseline_cost = float(costs[0])
            b = int(np.argmin(costs))
            if costs[b] < best_cost:
                best_cost, best_offset, best_controls = float(costs[b]), samples[b].copy(), controls[b].copy()
            elite = samples[np.argsort(costs)[:max(2, n // 5)]]
            mean = elite.mean(0)
            std = np.maximum(elite.std(0, ddof=0), self.sigma * .15)
        self.previous = np.array([best_offset[0] * .5 + best_offset[1] * .5, best_offset[1]])
        self.last_control = best_controls[0].copy()
        return best_controls[0], {'nominal_cost': baseline_cost, 'selected_cost': best_cost, 'offset_first': best_offset[0].tolist()}

    def cost(self, sensors, states, index, substeps, base0, controls, samples):
        L = self.layout
        end = sensors[:, substeps - 1::substeps]
        q = np.concatenate([end[..., L[n]] for n in ['lower_hinge', 'upper_hinge']], axis=-1)
        error = q - self.ik['object_q'][index][None]
        cost = 150 * np.mean(error ** 2, axis=(1, 2)) + 80 * np.mean(error[:, -1] ** 2, axis=1)
        base = end[..., L['base_pos']]
        # Fixed origin reference, not a horizon-relative baseline: cumulative
        # base drift cannot be hidden by resetting the target every MPC update.
        initial_base = read_reference_cached()['base_sim']
        cost += self.opt.get('base_weight', 3e4) * np.mean(np.sum((base - initial_base) ** 2, axis=-1), axis=1)
        bq = end[..., L['base_quat']]
        desired = read_reference_cached()['base_quat']
        cost += 30 * np.mean(1 - np.sum(bq * desired, axis=-1) ** 2, axis=1)
        positions = []
        for s, side in enumerate(SIDES):
            for f, finger in enumerate(FINGERS):
                pos = end[..., L[f'{side}_{finger}_tip']]
                positions.append(pos)
                goal = self.ik['tip_targets'][index, s, f]
                cost += 100 * np.mean(np.sum((pos - goal) ** 2, axis=-1), axis=1)
                mask = self.ik['contact_body_ids'][index, s, f]
                local = self.ik['contact_anchors_local'][index, s, f]
                for b, body in enumerate(['base', 'arm', 'tray']):
                    active = mask == b
                    if not active.any():
                        continue
                    anchor = quat_rotate(end[..., L[f'{body}_quat']], local[None]) + end[..., L[f'{body}_pos']]
                    dist = np.sum((pos - anchor) ** 2, axis=-1)
                    cost += 1500 * np.mean(dist * active[None], axis=1)
                touch = sensors[..., L[f'{side}_{finger}_touch']][..., 0]
                cost += .02 * np.max(np.maximum(touch - 25, 0) ** 2, axis=1)
        positions = np.stack(positions, axis=2)
        depth = np.maximum(.007 - positions @ self.normal, 0)
        cost += 5e4 * np.mean(depth ** 2, axis=(1, 2))
        cross_dist = np.linalg.norm(positions[:, :, :5, None] - positions[:, :, None, 5:], axis=-1)
        cost += 5e3 * np.mean(np.maximum(.014 - cross_dist, 0) ** 2, axis=(1, 2, 3))
        cost += .5 * np.mean((np.diff(controls, axis=1)) ** 2, axis=(1, 2))
        cost += .05 * np.mean((samples / np.maximum(self.sigma, 1e-8)) ** 2, axis=(1, 2))
        # Diverged rollouts are disqualified, including finite stopped-time states.
        expected_end = states[:, 0, 0] + (states.shape[1] - 1) * self.cfg['sim_dt']
        invalid = ~np.isfinite(states).all(axis=(1, 2)) | (np.abs(states[:, -1, 0] - expected_end) > 1e-6)
        return np.where(invalid | ~np.isfinite(cost), 1e15, cost)


_ref_cache = None
def read_reference_cached():
    global _ref_cache
    if _ref_cache is None:
        r = read_reference()
        R = r['S'][:3, :3] @ Rotation.from_quat(r['base'][0, 3:]).as_matrix()
        _ref_cache = {'base_sim': r['S'][:3, :3] @ r['base'][0, :3], 'base_quat': quat(R)}
    return _ref_cache


def actuator_speeds(m, cfg):
    return np.array([cfg['wrist_translation' if '_pos_' in m.joint(int(j)).name else 'wrist_rotation' if '_rot_' in m.joint(int(j)).name else 'finger']['speed_limit'] for j in m.actuator_trnid[:, 0]])


def hybrid_reference():
    """Explicit exploratory phase blend of two archived IK pose candidates."""
    a = OUT / 'ik_native_comparison_reference.npz'
    b = OUT / 'ik_balanced_reference.npz'
    old, new = dict(np.load(a)), dict(np.load(b))
    w = np.clip((new['frame_indices'] - 180) / 20, 0, 1).astype(float)
    w = w * w * (3 - 2 * w)
    control = old['controls'] * (1 - w[:, None]) + new['controls'] * w[:, None]
    m = mujoco.MjModel.from_xml_path(str(OUT / 'fixed.xml'))
    qa, _ = joints_for_actuators(m)
    speed = actuator_speeds(m, config()) / 30
    for k in range(1, len(control)):
        control[k] = np.clip(control[k], control[k - 1] - speed, control[k - 1] + speed)
    new['controls'] = control
    new['qpos'] = new['qpos'].copy()
    new['qpos'][:, qa] = control
    np.savez_compressed(OUT / 'ik_hybrid_reference.npz', **new)
    write(OUT / 'ik_hybrid_provenance.json', {
        'status': 'exploratory phase reference; not an accepted new baseline',
        'sources': [{'path': str(p), 'sha256': hashlib.sha256(p.read_bytes()).hexdigest()} for p in [a, b]],
        'blend_source_frames': [180, 200],
        'method': 'smoothstep between archived pose candidates + robot control velocity projection',
        'legacy_limit': 'First source uses installed Mink1.1 native clearance convention. Physical collision response and safety checks remain enabled; this is not collision-free IK.'})


def simulate(args):
    cfg = config()
    cfg['reference_dt'] *= args.time_scale
    cfg['mpc']['seed'] = args.seed
    cfg['mpc']['samples'] = args.samples
    cfg['mpc']['iterations'] = args.iterations
    cfg['mpc']['horizon_frames'] = args.horizon
    cfg['mpc']['base_weight'] = args.base_weight
    ref = read_reference()
    reference_path = ROOT / args.ik_reference
    ik = dict(np.load(reference_path))
    m = mujoco.MjModel.from_xml_path(str(OUT / ('free.xml' if args.free else 'fixed.xml')))
    # Reproducible ablations only modify declared parameters, never object control.
    for name in ['lower_hinge', 'upper_hinge']:
        m.dof_frictionloss[m.joint(name).dofadr] *= args.friction_scale
    for g in range(m.ngeom):
        name = m.geom(g).name or ''
        if args.no_hand_contact and name.startswith('collision_hand_'):
            m.geom_contype[g] = m.geom_conaffinity[g] = 0
        if args.right_only and name.startswith('collision_hand_left'):
            m.geom_contype[g] = m.geom_conaffinity[g] = 0
    contract = model_contract(m)
    d = mujoco.MjData(m)
    qa, va = joints_for_actuators(m)
    objectqa = [m.joint(n).qposadr[0] for n in ['lower_hinge', 'upper_hinge']]
    if args.left_preload:
        direction = -ref['S'][:3, 2] * args.left_preload
        ik['controls'] = ik['controls'].copy()
        for axis, value in zip(['x', 'y', 'z'], direction):
            j = m.joint(f'left_pos_{axis}').id
            ik['controls'][:, np.flatnonzero(m.actuator_trnid[:, 0] == j)] += value
    if args.gravity_ff:
        auxiliary = mujoco.MjData(m)
        offsets = []
        for k in range(len(ik['controls'])):
            auxiliary.qpos[qa] = ik['controls'][k]
            auxiliary.qpos[objectqa] = ref['object_q'][k]
            mujoco.mj_forward(m, auxiliary)
            ff = np.clip(auxiliary.qfrc_bias[va], -.8 * m.actuator_forcerange[:, 1], .8 * m.actuator_forcerange[:, 1])
            offsets.append(ff / m.actuator_gainprm[:, 0])
        ik['controls'] = ik['controls'] + np.array(offsets)
    start, stop = args.start, min(len(ik['controls']), args.start + args.frames)
    replay = np.load(ROOT / args.control_replay) if args.control_replay else None
    if replay is not None:
        np.testing.assert_array_equal(replay['frame_indices'], ref['ids'][start:stop])
        if args.mpc:
            raise ValueError('Choose either recorded control replay or new MPC optimization')
    # ALL object state assignments are confined to initialization before stepping.
    # Feedforward changes equilibrium targets, never initial robot geometry.
    d.qpos[qa] = np.load(reference_path)['controls'][start]
    d.qpos[objectqa] = ref['object_q'][start]
    if args.free:
        j = m.joint('stand_free_base').qposadr[0]
        cache = read_reference_cached()
        d.qpos[j:j + 3] = cache['base_sim']
        d.qpos[j + 3:j + 7] = cache['base_quat']
    d.ctrl[:] = ik['controls'][start]
    mujoco.mj_forward(m, d)
    base0 = d.body('base').xpos.copy()
    quat0 = d.body('base').xquat.copy()
    planner = Planner(m, ik, cfg, args.right_only) if args.mpc else None
    records, qhistory, chistory, all_contacts, planrows = [], [], [], [], []
    substeps = round(cfg['reference_dt'] / cfg['sim_dt'])
    held_left = d.ctrl.copy() if args.right_only else None
    t0 = time.monotonic()
    last_control = d.ctrl.copy()
    for k in range(start, stop):
        target = ik['controls'][k].copy()
        if args.right_only:
            left = [m.joint(int(j)).name.startswith('left_') for j in m.actuator_trnid[:, 0]]
            target[left] = held_left[left]
        if replay is not None:
            control = replay['ctrl'][k - start].copy()
            if (control < m.actuator_ctrlrange[:, 0] - 1e-9).any() or (control > m.actuator_ctrlrange[:, 1] + 1e-9).any():
                raise ValueError('Recorded robot control is outside actuator ranges')
        elif planner and k - start >= args.mpc_start:
            control, prow = planner.plan(d, k, held_left)
            planrows.append({'source_frame': int(ref['ids'][k]), **prow})
        else:
            speed = actuator_speeds(m, cfg) * cfg['reference_dt']
            control = np.clip(target, last_control - speed, last_control + speed)
            control = np.clip(control, m.actuator_ctrlrange[:, 0], m.actuator_ctrlrange[:, 1])
        last_control = control.copy()
        d.ctrl[:] = control
        peak_force, pen, contact_n, sat = 0., 0., 0, 0
        limit_error, force_excess = 0., 0.
        hand_impulse = {'left': 0., 'right': 0.}
        for step in range(substeps):
            mujoco.mj_step(m, d)
            assert np.all(d.qfrc_applied == 0) and np.all(d.xfrc_applied == 0)
            pairs, penetration = contact_metrics(m, d)
            pen = max(pen, penetration)
            contact_n += len(pairs)
            for pair in pairs:
                kinds = [pair['kind1'], pair['kind2']]
                if 'stand' in kinds and any(s in kinds for s in SIDES):
                    side = next(s for s in SIDES if s in kinds)
                    hand_impulse[side] += pair['normal_force_n'] * cfg['sim_dt']
                    peak_force = max(peak_force, pair['normal_force_n'])
            sat += int(np.sum(np.abs(d.actuator_force) >= .99 * m.actuator_forcerange[:, 1]))
            ranges = m.jnt_range[m.actuator_trnid[:, 0]]
            limit_error = max(limit_error, float(np.maximum(ranges[:, 0] - d.qpos[qa], d.qpos[qa] - ranges[:, 1]).max()))
            force_excess = max(force_excess, float(np.maximum(np.abs(d.actuator_force) - m.actuator_forcerange[:, 1], 0).max()))
            if step == substeps - 1:
                all_contacts.append({'source_frame': int(ref['ids'][k]), 'pairs': pairs})
        if not np.isfinite(d.qpos).all() or abs(d.time - (k - start + 1) * cfg['reference_dt']) > 1e-6:
            raise RuntimeError('Nonfinite or reset simulation; no physical success may be claimed')
        actualq = d.qpos[objectqa].copy()
        base = d.body('base').xpos.copy()
        bq = d.body('base').xquat.copy()
        tilt = np.rad2deg(2 * np.arccos(np.clip(abs(bq @ quat0), -1, 1)))
        object_torque = d.qfrc_actuator[[m.joint(n).dofadr[0] for n in ['lower_hinge', 'upper_hinge']]]
        assert np.all(object_torque == 0), object_torque
        records.append({'source_frame': int(ref['ids'][k]), 'sim_time_s': float(d.time),
                        'source_video_time_s': float(ref['time'][k]),
                        'target_q_rad': ref['object_q'][k].tolist(), 'actual_q_rad': actualq.tolist(),
                        'error_deg': np.rad2deg(actualq - ref['object_q'][k]).tolist(),
                        'base_translation_m': float(np.linalg.norm(base - base0)), 'base_rotation_deg': float(tilt),
                        'peak_hand_object_contact_n': peak_force, 'max_penetration_mm': pen * 1000,
                        'hand_normal_impulse_ns': hand_impulse,
                        'actuator_saturation_fraction': sat / (substeps * m.nu),
                        'object_actuator_torque_nm': object_torque.tolist(),
                        'contact_pairs_per_substep_mean': contact_n / substeps,
                        'max_robot_joint_limit_error_rad': limit_error,
                        'max_actuator_limit_excess': force_excess})
        qhistory.append(d.qpos.copy())
        chistory.append(d.ctrl.copy())
        if (k - start) % 30 == 0:
            print(args.name, int(ref['ids'][k]), 'q deg', np.rad2deg(actualq), 'force', round(peak_force, 2), 'elapsed', round(time.monotonic() - t0, 1), flush=True)
    run = OUT / args.name
    run.mkdir(parents=True, exist_ok=True)
    # Record the effective ablation model, including collision/friction switches.
    mujoco.mj_saveLastXML(str(run / 'scene.xml'), m)
    qactual = np.array([r['actual_q_rad'] for r in records])
    error = np.array([r['error_deg'] for r in records])
    tolerances = cfg['acceptance']
    good = np.max(np.abs(error), axis=1) <= tolerances['joint_error_deg']
    good &= np.array([r['base_translation_m'] < tolerances['base_translation_m'] and r['base_rotation_deg'] < tolerances['base_tilt_deg'] for r in records])
    # Success must reach the actual task target, not a motionless early reference.
    task_goal = np.array(json.loads((ROOT / 'runs/phone_stand_task_v1/task_package.json').read_text())['target_q_rad'])
    goal_good = good & (np.max(np.abs(np.rad2deg(qactual - task_goal)), axis=1) <= tolerances['joint_error_deg'])
    longest, current = 0, 0
    for valid in goal_good:
        current = current + 1 if valid else 0
        longest = max(longest, current)
    safety_pass = (max(r['max_penetration_mm'] for r in records) <= 1000 * tolerances['max_penetration_m']
                   and max(r['peak_hand_object_contact_n'] for r in records) <= tolerances['max_hand_object_contact_n']
                   and max(r['max_robot_joint_limit_error_rad'] for r in records) <= tolerances['max_robot_joint_limit_error_rad']
                   and max(r['max_actuator_limit_excess'] for r in records) < 1e-8)
    report = {'schema': 'bench2dex.contact_dynamics.v1', 'mujoco_version': mujoco.__version__,
              'name': args.name, 'source_frames': [int(ref['ids'][start]), int(ref['ids'][stop - 1])],
              'initial_object_q_rad': ref['object_q'][start].tolist(), 'initialization_only': True,
              'free_base': args.free, 'right_only': args.right_only, 'hand_contacts_disabled': args.no_hand_contact,
              'time_scale': args.time_scale,
              'control_replay': args.control_replay,
              'mpc': bool(planner), 'mpc_start_index': args.mpc_start, 'seed': args.seed, 'friction_scale': args.friction_scale,
              'robot_gravity_feedforward': 'bias-torque offset inside bounded robot position actuators' if args.gravity_ff else 'disabled',
              'left_preload_m': args.left_preload,
              'ik_reference': str(reference_path), 'ik_reference_sha256': hashlib.sha256(reference_path.read_bytes()).hexdigest(),
              'effective_scene_sha256': hashlib.sha256((run / 'scene.xml').read_bytes()).hexdigest(),
              'joint_tracking_rmse_deg': np.sqrt(np.mean(error ** 2, axis=0)).tolist(),
              'final_q_deg': np.rad2deg(qactual[-1]).tolist(),
              'max_base_translation_mm': max(r['base_translation_m'] for r in records) * 1000,
              'max_base_rotation_deg': max(r['base_rotation_deg'] for r in records),
              'peak_hand_object_contact_n': max(r['peak_hand_object_contact_n'] for r in records),
              'max_penetration_mm': max(r['max_penetration_mm'] for r in records),
              'max_robot_joint_limit_error_rad': max(r['max_robot_joint_limit_error_rad'] for r in records),
              'max_actuator_limit_excess': max(r['max_actuator_limit_excess'] for r in records),
              'total_hand_normal_impulse_ns': {s: sum(r['hand_normal_impulse_ns'][s] for r in records) for s in SIDES},
              'actuator_saturation_fraction_mean': float(np.mean([r['actuator_saturation_fraction'] for r in records])),
              'goal_hold_s': longest * cfg['reference_dt'], 'safety_pass': bool(safety_pass),
              'task_success': bool(longest * cfg['reference_dt'] >= tolerances['hold_s'] and safety_pass),
              'runtime_s': time.monotonic() - t0, 'contract': contract,
              'modeling_limits': [cfg['parameter_status'], 'Floating wrist stages, not arm motion planning.', 'No physical contact ground truth.', 'Short segments do not demonstrate the entire task.'],
              'config': cfg}
    np.savez_compressed(run / 'trajectory.npz', qpos=np.asarray(qhistory), ctrl=np.asarray(chistory), frame_indices=ref['ids'][start:stop], object_q_actual=qactual, object_q_target=ref['object_q'][start:stop])
    write(run / 'report.json', report)
    write(run / 'records.json', records)
    write(run / 'contact_pairs.json', all_contacts)
    if planner:
        write(run / 'mpc_iterations.json', planrows)
    print(json.dumps({k: v for k, v in report.items() if k not in ['config', 'contract']}, indent=2))


def render(args):
    import cv2
    run = OUT / args.name
    m = mujoco.MjModel.from_xml_path(str(run / 'scene.xml'))
    d = mujoco.MjData(m)
    trajectory = np.load(run / 'trajectory.npz')
    records = json.loads((run / 'records.json').read_text())
    m.vis.global_.offwidth, m.vis.global_.offheight = 960, 540
    renderer = mujoco.Renderer(m, 540, 960)
    cam = mujoco.MjvCamera()
    cam.lookat[:] = [.055, 0, .085]
    cam.distance, cam.azimuth, cam.elevation = .58, 125, -25
    option = mujoco.MjvOption()
    option.geomgroup[3] = 0
    report = json.loads((run / 'report.json').read_text())
    output = cv2.VideoWriter(str(run / 'replay.mp4'), cv2.VideoWriter_fourcc(*'mp4v'), 30 / report.get('time_scale', 1), (1920, 540))
    source = cv2.VideoCapture(str(SNAP / 'source.mov'))
    for k, f in enumerate(trajectory['frame_indices']):
        source.set(cv2.CAP_PROP_POS_FRAMES, int(f))
        ok, left = source.read()
        if not ok:
            raise RuntimeError(f'Missing source frame {f}')
        d.qpos[:] = trajectory['qpos'][k]
        mujoco.mj_forward(m, d)
        renderer.update_scene(d, camera=cam, scene_option=option)
        image = renderer.render()[..., ::-1].copy()
        r = records[k]
        text = [f'{args.name} | source {f}', 'PASSIVE stand: robot contacts only',
                ('FREE base' if report['free_base'] else 'FIXED base') + (' | left collisions OFF' if report['right_only'] else ' | both hands collide'),
                f"Physics time {r['sim_time_s']:.2f}s | duration scale {report.get('time_scale', 1):g}",
                'q deg: ' + ', '.join(f'{x:.1f}' for x in np.rad2deg(r['actual_q_rad'])),
                f"Force {r['peak_hand_object_contact_n']:.1f} N | overlap {r['max_penetration_mm']:.1f} mm",
                f"Base drift {r['base_translation_m']*1000:.1f} mm"]
        cv2.rectangle(image, (0, 0), (959, 186), (245, 245, 245), -1)
        for i, t in enumerate(text):
            cv2.putText(image, t, (12, 25 + 23 * i), 0, .55, (30, 30, 30), 1, cv2.LINE_AA)
        frame = np.hstack([cv2.resize(left, (960, 540)), image])
        output.write(frame)
        if k == max(0, len(records) - 20):
            cv2.imwrite(str(run / 'preview.jpg'), frame)
        if k == min(60, len(records) - 1):
            cv2.imwrite(str(run / 'preview_early.jpg'), frame)
    output.release()
    source.release()
    renderer.close()
    # Browser-friendly H.264 rather than relying on mp4v decoding support.
    import subprocess
    import imageio_ffmpeg
    converted = run / 'comparison.mp4'
    subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), '-y', '-loglevel', 'error', '-i', str(run / 'replay.mp4'), '-c:v', 'libx264', '-pix_fmt', 'yuv420p', '-movflags', '+faststart', str(converted)], check=True)
    print(converted)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('stage', choices=['ik', 'hybrid', 'simulate', 'render'])
    p.add_argument('--name', default='fixed_right_nominal')
    p.add_argument('--frames', type=int, default=245)
    p.add_argument('--start', type=int, default=0, help='Index in frozen 245-frame reference, not source frame')
    p.add_argument('--free', action='store_true')
    p.add_argument('--right-only', action='store_true')
    p.add_argument('--no-hand-contact', action='store_true')
    p.add_argument('--mpc', action='store_true')
    p.add_argument('--samples', type=int, default=24)
    p.add_argument('--iterations', type=int, default=2)
    p.add_argument('--horizon', type=int, default=6)
    p.add_argument('--ik-reference', default='runs/phone_stand_contact_dynamics/ik_reference.npz')
    p.add_argument('--ik-mode', choices=['collision', 'fingertip', 'balanced', 'native_comparison'], default='collision')
    p.add_argument('--gravity-ff', action='store_true')
    p.add_argument('--mpc-start', type=int, default=0)
    p.add_argument('--base-weight', type=float, default=3e4)
    p.add_argument('--left-preload', type=float, default=0, help='Bounded robot stage equilibrium offset along table normal, not an object force')
    p.add_argument('--time-scale', type=float, default=1, help='Physical seconds per source-video second; reference geometry unchanged')
    p.add_argument('--control-replay', help='Replay recorded bounded robot ctrl through dynamics, never qpos')
    p.add_argument('--seed', type=int, default=7)
    p.add_argument('--friction-scale', type=float, default=1)
    args = p.parse_args()
    if args.frames < 1 or args.start < 0 or args.start >= 245 or args.time_scale <= 0:
        p.error('Require positive frames/time-scale and start in [0,244].')
    if args.samples < 2 or args.iterations < 1 or args.horizon < 2:
        p.error('MPC requires at least 2 samples, 1 iteration and 2 horizon frames.')
    ratio = config()['reference_dt'] * args.time_scale / config()['sim_dt']
    if not np.isclose(ratio, round(ratio), atol=1e-9):
        p.error('time-scale must give an integer number of physics steps per source frame.')
    OUT.mkdir(parents=True, exist_ok=True)
    if args.stage == 'ik':
        ik(args.ik_mode)
    elif args.stage == 'hybrid':
        hybrid_reference()
    elif args.stage == 'simulate':
        simulate(args)
    else:
        render(args)


if __name__ == '__main__':
    main()
