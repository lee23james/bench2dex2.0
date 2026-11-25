"""Isaac Lab 3.0 / Newton MJWarp two-fingertip phone-stand lift."""
from pathlib import Path
import json
import math

import isaaclab.sim as sim_utils
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets import ArticulationCfg, AssetBaseCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sensors import ContactSensorCfg
from isaaclab.utils import configclass, instantiate
from isaaclab.utils.math import quat_apply, quat_apply_inverse
from isaaclab_newton.physics import MJWarpSolverCfg, NewtonCfg
from isaaclab_newton.sim.schemas import MujocoCollisionCfg
from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade
import torch

HERE = Path(__file__).resolve().parent
TAKE = HERE.parent
ASSET = TAKE / "snapshots/ego_take_02_reconstruction_v1/asset"
STAND = TAKE / "isaac_supermimic_s0/full_open_v1/results/left_landing_confirm15/stand_two_hinge.usda"
HINGES = ("lower_hinge", "upper_hinge")
AXES = ("X", "Y", "Z")
DT = 1 / 120
DECIMATION = 4
RADIUS = .004
GOAL = math.radians(45)
HOLD_STEPS = 60
STAND_HEIGHT = .0005
GOAL_UPPER_MAX = math.radians(15)
BASE_SLIP_MAX = .010
PIVOT = (.012, 0., .020 + STAND_HEIGHT)
RIM_LOCAL = (-.015, 0., .0088)


def sim_config(device):
    return sim_utils.SimulationCfg(
        dt=DT, device=device, create_stage_in_memory=True,
        physics=NewtonCfg(num_substeps=2, solver_cfg=MJWarpSolverCfg(
            integrator="implicitfast", cone="elliptic", njmax=384, nconmax=128,
            enable_multiccd=True, ccd_iterations=50,
        )),
    )


def stand_asset(out, lower_friction, upper_friction, damping):
    stage = Usd.Stage.Open(str(STAND))
    for name, friction in zip(HINGES, (lower_friction, upper_friction)):
        joint = stage.GetDefaultPrim().GetChild(name)
        joint.CreateAttribute("newton:friction", Sdf.ValueTypeNames.Float).Set(friction)
        # MJCF damping is SI per radian. The source PhysX USD value is per degree.
        joint.CreateAttribute("mjc:damping", Sdf.ValueTypeNames.Float).Set(damping)
        # Keep the solver’s static-friction regularization close to a hard constraint.
        joint.CreateAttribute("mjc:solimpfriction", Sdf.ValueTypeNames.FloatArray).Set(
            [.9999, .9999, .001, .5, 2.]
        )
        if joint.HasAPI(UsdPhysics.DriveAPI, "angular"):
            raise ValueError(f"Stand joint {name} must remain passive")
    path = out / "stand_newton.usda"
    if not stage.Export(str(path)):
        raise RuntimeError(f"Could not export {path}")
    return path


def fingertip_asset(out):
    path = out / "fingertip.usda"
    stage = Usd.Stage.CreateInMemory()
    UsdGeom.SetStageMetersPerUnit(stage, 1.)
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    root = UsdGeom.Xform.Define(stage, "/Finger").GetPrim()
    stage.SetDefaultPrim(root)
    parent = UsdGeom.Xform.Define(stage, "/Finger/anchor").GetPrim()
    UsdPhysics.RigidBodyAPI.Apply(parent)
    UsdPhysics.ArticulationRootAPI.Apply(parent)
    for axis, name in zip(AXES, ("slider_x", "slider_y", "pad")):
        child = UsdGeom.Xform.Define(stage, f"/Finger/{name}").GetPrim()
        UsdPhysics.RigidBodyAPI.Apply(child)
        mass = UsdPhysics.MassAPI.Apply(child)
        mass.CreateMassAttr(.025)
        mass.CreateDiagonalInertiaAttr(Gf.Vec3f(4e-7))
        mass.CreatePrincipalAxesAttr(Gf.Quatf(1.))
        mass.CreateCenterOfMassAttr(Gf.Vec3f(0.))
        joint = UsdPhysics.PrismaticJoint.Define(stage, f"/Finger/move_{axis}")
        joint.CreateBody0Rel().SetTargets([parent.GetPath()])
        joint.CreateBody1Rel().SetTargets([child.GetPath()])
        joint.CreateAxisAttr(axis)
        joint.CreateLowerLimitAttr(-.38)
        joint.CreateUpperLimitAttr(.38)
        parent = child
    skin = UsdGeom.Sphere.Define(stage, "/Finger/pad/skin")
    skin.CreateRadiusAttr(RADIUS)
    UsdPhysics.CollisionAPI.Apply(skin.GetPrim())
    mat = UsdShade.Material.Define(stage, "/Finger/material")
    props = UsdPhysics.MaterialAPI.Apply(mat.GetPrim())
    props.CreateStaticFrictionAttr(1.)
    props.CreateDynamicFrictionAttr(1.)
    props.CreateRestitutionAttr(0.)
    UsdShade.MaterialBindingAPI.Apply(skin.GetPrim()).Bind(mat, materialPurpose="physics")
    if not stage.Export(str(path)):
        raise RuntimeError(f"Could not export {path}")
    return path


def finger_cfg(name, path):
    return ArticulationCfg(
        prim_path=f"{{ENV_REGEX_NS}}/{name}",
        spawn=sim_utils.UsdFileCfg(usd_path=str(path), fix_root_link=True),
        actuators={"cartesian": ImplicitActuatorCfg(
            joint_names_expr=["move_.*"], stiffness=2800., damping=22.,
            effort_limit_sim=24.,
        )},
    )


class LiftScene:
    num_actions = 3
    approach_steps = 8
    close_steps = 10
    episode_steps = 116

    def __init__(self, cfg, args):
        self.n = args.num_envs
        self.device = args.device
        self.free_base = args.free_base
        self.braced = args.brace
        self.action_slew = args.action_slew
        self.residual = args.residual
        self.initial_angle = math.radians(args.initial_deg)
        self.jitter = math.radians(args.reset_jitter_deg)
        self.rng = torch.Generator(device=self.device).manual_seed(args.seed)
        self.sim = sim_utils.SimulationContext(cfg)
        design = json.loads((ASSET / "design.json").read_text())["joint_physics"]
        lower_range = args.lower_friction_range or [design["lower_friction_nm"]] * 2
        upper = design["upper_friction_nm"]
        damping = design["damping_nm_s"]
        stand_path = stand_asset(args.output, lower_range[0], upper, damping)
        finger_path = fingertip_asset(args.output)
        probe_actuators = {"effort": ImplicitActuatorCfg(
            joint_names_expr=[".*_hinge"], stiffness=0., damping=0., effort_limit_sim=3.,
        )} if args.mode == "probe" else {}
        free_base = self.free_base
        table_collision = [sim_utils.UsdPhysicsCollisionCfg()]
        if free_base:
            table_collision.append(MujocoCollisionCfg(
                priority=1, solref=(.009, 1.), solimp=(.995, .999, .0005, .5, 2.),
            ))

        @configclass
        class SceneCfg(InteractiveSceneCfg):
            table = AssetBaseCfg(
                prim_path="{ENV_REGEX_NS}/Table",
                spawn=sim_utils.CuboidCfg(
                    size=(.60, .55, .04), collision_props=table_collision,
                    physics_material=sim_utils.RigidBodyMaterialCfg(
                        static_friction=.8, dynamic_friction=.65, restitution=0.,
                    ),
                ),
                init_state=AssetBaseCfg.InitialStateCfg(pos=(.05, 0., -.02)),
            )
            stand = ArticulationCfg(
                prim_path="{ENV_REGEX_NS}/Stand",
                spawn=sim_utils.UsdFileCfg(usd_path=str(stand_path), fix_root_link=not free_base),
                init_state=ArticulationCfg.InitialStateCfg(pos=(0., 0., STAND_HEIGHT)),
                actuators=probe_actuators,
            )
            finger0 = finger_cfg("Finger0", finger_path)
            finger1 = finger_cfg("Finger1", finger_path)
            touch0 = ContactSensorCfg(
                prim_path="{ENV_REGEX_NS}/Finger0/pad",
                filter_prim_paths_expr=["{ENV_REGEX_NS}/Stand/tray"], track_contact_points=True,
            )
            touch1 = ContactSensorCfg(
                prim_path="{ENV_REGEX_NS}/Finger1/pad",
                filter_prim_paths_expr=["{ENV_REGEX_NS}/Stand/tray"], track_contact_points=True,
            )

        scene_cfg = SceneCfg(num_envs=self.n, env_spacing=.75, replicate_physics=True)
        if self.braced:
            scene_cfg.brace = finger_cfg("Brace", finger_path)
            scene_cfg.brace_contact = ContactSensorCfg(
                prim_path="{ENV_REGEX_NS}/Brace/pad",
                filter_prim_paths_expr=["{ENV_REGEX_NS}/Stand/base"],
            )
        self.scene = instantiate(scene_cfg)
        self.sim.reset()
        self.stand = self.scene["stand"]
        if self.stand.is_fixed_base == self.free_base:
            raise RuntimeError("Stand base constraint disagrees with the requested mode")
        self.hinge_ids = [self.stand.joint_names.index(name) for name in HINGES]
        self.tray_id = self.stand.body_names.index("tray")
        self.fingers = [self.scene["finger0"], self.scene["finger1"]]
        self.sensors = [self.scene["touch0"], self.scene["touch1"]]
        self.finger_ids = [[f.joint_names.index(f"move_{axis}") for axis in AXES] for f in self.fingers]
        self.pad_ids = [f.body_names.index("pad") for f in self.fingers]
        if self.braced:
            self.brace = self.scene["brace"]
            self.brace_sensor = self.scene["brace_contact"]
            self.brace_ids = [self.brace.joint_names.index(f"move_{axis}") for axis in AXES]
            self.brace_pad_id = self.brace.body_names.index("pad")
        self.pivot = self.tensor(PIVOT)
        self.edge = self.tensor(RIM_LOCAL)
        self.signs = self.tensor([1., -1.])
        self.zero = torch.zeros((self.n, self.num_actions), device=self.device)
        self.base_start = self.stand.data.default_root_state.torch[:, :3] + self.scene.env_origins
        friction = self.stand.data.joint_friction_coeff.torch[:, self.hinge_ids].clone()
        expected = self.tensor([lower_range[0], upper]).expand_as(friction)
        torch.testing.assert_close(friction, expected)
        if lower_range[0] != lower_range[1]:
            friction[:, 0] = torch.linspace(*lower_range, self.n, device=self.device)
            self.stand.write_joint_friction_coefficient_to_sim_index(
                joint_friction_coeff=friction, joint_ids=self.hinge_ids,
            )
            torch.testing.assert_close(self.stand.data.joint_friction_coeff.torch[:, self.hinge_ids], friction)
        self.hinge_friction = friction
        # Read passive damping from the engine model, not the actuator-gain API.
        from isaaclab_newton.physics import NewtonManager
        model = NewtonManager.get_model()
        passive = torch.tensor(model.joint_damping.numpy())
        friction_impedance = model.mujoco.solimpfriction.numpy()[:, 0]
        if int((friction_impedance > .999).sum()) != 2 * self.n:
            raise RuntimeError("Newton did not import the requested hinge friction impedance")
        positive = passive[passive > 0.]
        torch.testing.assert_close(positive, torch.full((2 * self.n,), damping))
        self.params = {
            "engine": "Isaac Lab 3.0 / Newton MJWarp",
            "base_fixed": not free_base, "support_pad": self.braced,
            "table_contact_tuned": free_base,
            "action_slew": self.action_slew, "residual_controller": self.residual,
            "init_lower_deg": args.initial_deg,
            "init_jitter_deg": args.reset_jitter_deg,
            "lower_friction_nm": lower_range, "upper_friction_nm": upper,
            "passive_damping_nm_s_per_rad": float(positive[0]),
            "mjwarp_friction_solimp": [.9999, .9999, .001, .5, 2.],
            "finger_radius_m": RADIUS, "finger_actuation": "three prismatic PD joints per fingertip",
            "physics_record_hz": round(1 / DT), "mjwarp_substeps": cfg.physics.num_substeps,
        }
        print(self.params, flush=True)

    def tensor(self, value):
        return torch.as_tensor(value, device=self.device, dtype=torch.float32)

    def phi(self):
        return self.stand.data.joint_pos.torch[:, self.hinge_ids]

    def pads(self):
        return torch.stack([f.data.body_link_pos_w.torch[:, i] for f, i in
                            zip(self.fingers, self.pad_ids)], dim=1)

    def tray_pose(self):
        return self.stand.data.body_link_pose_w.torch[:, self.tray_id]

    def target(self, lead, gap, outward):
        tray = self.tray_pose()
        local = self.edge.expand(self.n, 2, 3).clone()
        local[:, :, 0] -= outward[:, None]
        local[:, :, 2] += self.signs * gap[:, None]
        world = quat_apply(tray[:, None, 3:].expand(-1, 2, -1), local) + tray[:, None, :3]
        if self.free_base:
            base = self.stand.data.root_link_pose_w.torch
            base_quat = base[:, None, 3:].expand(-1, 2, -1)
            pivot_local = self.pivot - self.tensor([0., 0., STAND_HEIGHT])
            relative = quat_apply_inverse(base_quat, world - base[:, None, :3]) - pivot_local
        else:
            pivot = self.pivot + self.scene.env_origins
            relative = world - pivot[:, None, :]
        co, si = lead.cos()[:, None], lead.sin()[:, None]
        x, y, z = relative.unbind(-1)
        aim = torch.stack((co * x - si * z, y, si * x + co * z), dim=-1)
        if self.free_base:
            return (quat_apply(base_quat, aim + pivot_local) + base[:, None, :3]
                    - self.scene.env_origins[:, None, :])
        return aim + self.pivot

    def apply(self, targets):
        for i, (finger, joints) in enumerate(zip(self.fingers, self.finger_ids)):
            finger.set_joint_position_target(targets[:, i].contiguous(), joint_ids=joints)

    def tick(self):
        self.scene.write_data_to_sim()
        self.sim.step(render=False)
        self.scene.update(DT)

    def reset(self, parking=False):
        self.scene.reset()
        if self.free_base:
            root = self.stand.data.default_root_state.torch.clone()
            root[:, :3] += self.scene.env_origins
            self.stand.write_root_pose_to_sim(root[:, :7])
            self.stand.write_root_velocity_to_sim(root[:, 7:])
        init = (self.initial_angle + self.jitter * (2 * torch.rand(
            self.n, generator=self.rng, device=self.device) - 1.)).clamp_min(0.)
        self.stand.set_joint_effort_target(torch.zeros_like(self.phi()), joint_ids=self.hinge_ids)
        q = self.stand.data.default_joint_pos.torch.clone()
        q[:, self.hinge_ids[0]] = init
        self.stand.write_joint_state_to_sim(q, torch.zeros_like(q))

        # Compute the exact folded/open reset transform from the known CAD geometry.
        world = self.pivot + self.tensor([.125, 0., -.0088])
        pos = world.expand(self.n, 2, 3).clone()
        pos[:, :, 0] += .010
        pos[:, :, 2] -= self.signs * .007
        rel = pos - self.pivot
        x, z = rel[..., 0], rel[..., 2]
        co, si = init.cos()[:, None], init.sin()[:, None]
        pos[..., 0] = self.pivot[0] + co * x - si * z
        pos[..., 2] = self.pivot[2] + si * x + co * z
        if parking:
            pos[..., 1] = .17
        for i, (finger, joints) in enumerate(zip(self.fingers, self.finger_ids)):
            q = finger.data.default_joint_pos.torch.clone()
            q[:, joints] = pos[:, i]
            finger.write_joint_state_to_sim(q, torch.zeros_like(q))
        self.apply(pos)
        if self.braced:
            support = self.tensor([.060, -.027, .015]).expand(self.n, -1)
            q = self.brace.data.default_joint_pos.torch.clone()
            q[:, self.brace_ids] = support
            self.brace.write_joint_state_to_sim(q, torch.zeros_like(q))
            target = self.tensor([.060, -.027, .0095]).expand(self.n, -1).contiguous()
            self.brace.set_joint_position_target(target, joint_ids=self.brace_ids)
        self.tick()
        self.step_id = 0
        self.reset_angle = self.phi().clone()
        self.last_action = self.zero
        self.consecutive = torch.zeros(self.n, dtype=torch.int32, device=self.device)
        self.longest = self.consecutive.clone()
        self.max_angle = self.phi()[:, 0].clone()
        self.max_slip = self.max_angle * 0.
        self.success = self.consecutive.bool()
        self.hold_phase = self.consecutive.bool()
        self.sample = self.measure()
        return self.observations()

    def measure(self):
        tray = self.tray_pose()
        quat = tray[:, None, 3:].expand(-1, 2, -1)
        forces = torch.stack([s.data.normal_force_matrix_w.torch[:, 0, 0] for s in self.sensors], 1)
        points = torch.stack([s.data.contact_pos_w.torch[:, 0, 0] for s in self.sensors], 1)
        local_force = quat_apply_inverse(quat, forces)
        local_points = quat_apply_inverse(quat, points - tray[:, None, :3])
        normal = local_force[..., 2] * self.signs
        straddle = (local_points[..., 2] - self.edge[2]) * self.signs > .00025
        at_rim = (local_points[..., 0] < -.008) & (local_points[..., 0] > -.023)
        pinch = ((normal >= .25) & straddle & at_rim).all(-1)
        base_delta = self.stand.data.root_link_pos_w.torch - self.base_start
        slip_xy = base_delta[:, :2].norm(dim=-1)
        measure = {
            "hinges": self.phi().clone(), "normal": normal, "pinch": pinch,
            "points": local_points, "slip": slip_xy, "base_z": base_delta[:, 2].clone(),
        }
        if self.braced:
            measure["brace_force"] = self.brace_sensor.data.normal_force_matrix_w.torch[:, 0, 0].norm(dim=-1)
            measure["brace_pad"] = (self.brace.data.body_link_pos_w.torch[:, self.brace_pad_id]
                                    - self.scene.env_origins)
        return measure

    def observations(self):
        tray = self.tray_pose()
        fingers_local = quat_apply_inverse(
            tray[:, None, 3:].expand(-1, 2, -1), self.pads() - tray[:, None, :3],
        )
        velocity = self.stand.data.joint_vel.torch[:, self.hinge_ids]
        return torch.cat((
            self.phi(), velocity.clamp(-4., 4.) / 4.,
            ((fingers_local - self.edge) * 100.).reshape(self.n, -1),
            self.sample["normal"].clamp(0., 20.) / 20., self.sample["pinch"][:, None].float(),
            self.last_action, self.hold_phase[:, None].float(),
            self.tensor([min(1., self.step_id / (self.approach_steps + self.close_steps))]).expand(self.n, 1),
        ), dim=-1).nan_to_num()

    def step(self, actions, record=False):
        before = self.phi()[:, 0].clone()
        actions = self.last_action.lerp(actions.clamp(-1., 1.), self.action_slew)
        lead, squeeze, depth = actions.unbind(-1)
        if self.residual:
            lead = .80 + .14 * lead
            squeeze = .35 + .40 * squeeze
            depth = .35 * depth
        lead = lead * .045
        gap = .0034 - .0011 * squeeze
        outward = -.003 * depth
        close_at = self.approach_steps + self.close_steps
        if self.step_id < close_at:
            progress = min(1., (self.step_id + 1) / self.approach_steps)
            outward = torch.full_like(outward, .010 * (1. - progress))
            closure = max(0., (self.step_id + 1 - self.approach_steps) / self.close_steps)
            gap = torch.full_like(gap, .007 * (1. - closure) + .0034 * closure)
            lead = torch.zeros_like(lead)
        # Once the stand reaches the hold band, stop advancing the lift target.
        # The policy still controls contact pressure and insertion.
        self.hold_phase |= before >= GOAL + math.radians(1.)
        lead = torch.where(self.hold_phase, 0., lead)
        self.apply(self.target(lead, gap, outward))
        rows = []
        for _ in range(DECIMATION):
            self.tick()
            m = self.measure()
            angle_ok = (m["hinges"][:, 0] >= GOAL) & (m["hinges"][:, 1].abs() <= GOAL_UPPER_MAX)
            valid_support = (m["slip"] <= BASE_SLIP_MAX) & (m["base_z"].abs() <= .004)
            held = angle_ok & valid_support & m["pinch"]
            self.consecutive = torch.where(held, self.consecutive + 1, 0)
            self.longest = torch.maximum(self.longest, self.consecutive)
            self.max_angle = torch.maximum(self.max_angle, m["hinges"][:, 0])
            self.max_slip = torch.maximum(self.max_slip, m["slip"])
            self.success |= self.longest >= HOLD_STEPS
            if record:
                rows.append(dict(**m, pads=(self.pads() - self.scene.env_origins[:, None]).clone(),
                                 root=self.stand.data.root_link_pose_w.torch.clone()))
        self.sample = m
        angle, upper = m["hinges"].unbind(-1)
        grip = (m["normal"] / 1.5).clamp(0., 1.).prod(dim=-1)
        lifted = (angle / GOAL).clamp(0., 1.)
        reward = (
            .35 * grip + .9 * lifted * grip + 2.0 * held.float()
            + 12. * (angle - before).clamp(-.035, .035) * grip
            - .5 * upper.abs() - 6. * (upper.abs() - math.radians(8.)).clamp_min(0.)
            - 12. * m["slip"] - 20. * m["base_z"].abs()
            - .006 * m["normal"].clamp(min=8.).sub(8.).sum(-1)
            - .02 * (actions - self.last_action).square().mean(-1)
        )
        self.last_action = actions
        self.step_id += 1
        return self.observations(), reward, rows
