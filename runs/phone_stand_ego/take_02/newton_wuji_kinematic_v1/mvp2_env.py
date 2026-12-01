"""Fixed-base Wuji Teacher scene, observations, reward and per-world resets."""

import json
from unittest.mock import patch

import mujoco
import numpy as np
import torch
from tensordict import TensorDict
import warp as wp

from isaaclab.utils.math import quat_apply_inverse
from isaaclab_newton.assets import Articulation
from isaaclab_newton.physics import NewtonManager
from newton import ModelFlags
from rsl_rl.env import VecEnv

from eval_step0_scene import EvaluationScene, scene_args, substream
from penetration import HAND_GROUPS, STAND_PARTS
import policy_v0
from policy_v0 import DECIMATION, DT, GraspScene, RIGHT_TIPS
from reference_v2 import OUT as REFERENCE_OUT, read_v2
from replay import sha256
from step05_reference import configure_diagnostic_mode, stand_with_diagnostic_command

OUT = REFERENCE_OUT.parent / "mvp2_teacher"
REF_PATH = REFERENCE_OUT / "reference.npz"
MASK_PATH = REFERENCE_OUT / "contact_masks.json"
D2_PATH = REFERENCE_OUT / "d2_validation.json"
NCONMAX = 512
NUM_ENVS = 1024
TRAIN_SEED = 83
LOOKAHEAD = (0, 1, 3, 5)
REWARD_NAMES = ("r_task", "r_imi", "r_bc", "r_con", "r_smooth", "penetration_penalty", "total")
TERM_NAMES = ("hinge_error", "fingertip_error", "penetration")
PARAMETERS = ("sliding_friction_scale", "finger_stiffness_scale", "finger_damping_scale",
              "lower_hinge_viscous_damping_scale", "upper_hinge_viscous_damping_scale",
              "lower_hinge_dry_friction_nm", "upper_hinge_dry_friction_nm")
OBS_GROUPS = {"policy": ["deploy_obs", "privileged_obs"], "critic": ["deploy_obs", "privileged_obs"]}
TRAY = STAND_PARTS.index("tray")


def field_schema(fields):
    schema, start = [], 0
    for name, value in fields.items():
        stop = start + value[0].numel()
        schema.append({"name": name, "offset": [start, stop], "shape": list(value.shape[1:])})
        start = stop
    return schema


def reference_metadata():
    return {"reference_sha256": sha256(REF_PATH), "contact_masks_sha256": sha256(MASK_PATH),
            "reference_path": str(REF_PATH.relative_to(OUT.parent.parent)), "contact_mask_threshold_mm": 8.}


class TeacherScene(GraspScene):
    def __init__(self, cfg, device, seed, worlds, output, scenario, render=False, penalty=.08):
        args = scene_args(device, seed, worlds, 0., output)
        args.pace_grasp = False
        args.render = render
        bundle = read_v2()
        original = Articulation._configure_joint_target_modes
        with patch.object(policy_v0, "load_reference", lambda _: bundle), patch.object(
            policy_v0, "articulation", stand_with_diagnostic_command
        ), patch.object(Articulation, "_configure_joint_target_modes", configure_diagnostic_mode(original)):
            super().__init__(cfg, args)
        del self.step_id
        self.scenario = scenario
        self.penalty_weight = penalty
        self.world_ids = torch.arange(worlds, device=device)
        self.window = self.tensor(LOOKAHEAD).long()
        self.joint_ids = {}
        for side in ("left", "right"):
            names = self.scene[side].joint_names
            self.joint_ids[side] = {
                "finger": [i for i, name in enumerate(names) if not name.startswith("virtual_")],
                "prismatic": [names.index(f"virtual_t{axis}") for axis in "xyz"],
            }
        self.palm_and_tips = [self.right.body_names.index("r_wrist"), *self.right_tips]
        self.right_mount = self.right.body_names.index("r_mount")
        self.mask = self.contact_masks()
        self.goal_local, self.goal_tip_world = self.build_geometry_reference()
        self.encoder_bias = None
        self.perturbations = {}
        self.physics_parameters = self.randomize(seed)
        self.contact_force = self.zero.new_zeros((worlds, len(RIGHT_TIPS), 3))
        self.brace_force = self.zero.new_zeros(worlds)
        self.phase = torch.zeros(worlds, dtype=torch.long, device=device)
        self.episode_length_buf = self.phase.clone()
        self.time_started = self.phase.clone()
        self.brace_offset = self.zero.new_zeros(worlds)
        self.prev = self.zero.clone()
        self.right_command = self.zero.new_zeros((worlds, self.right.num_joints))
        self.episode_terms = self.zero.new_zeros((worlds, 4))
        self.episode_contact_steps = self.phase.clone()
        self.rsi_histogram = torch.zeros(304, dtype=torch.float32, device=device)
        self.initial_wrist_jitter = self.zero.new_zeros((worlds, 3))
        self.servo_scale = 1. if scenario == "train" else 0.
        self.kp = self.tensor([30., 10.])
        diag = np.median(np.asarray(json.loads(D2_PATH.read_text())["trial"][
            "nominal_diagonal_inertia_kg_m2_by_reference_pose"]), axis=0)
        passive = self.stand.data.joint_viscous_friction_coeff.torch[:, self.hinges].clone()
        self.kv = (2. * (self.kp * self.tensor(diag)).sqrt() - passive).clamp_min(0.)
        self.initialize_servo_buffers()
        self.ieee_flags = torch.zeros(worlds, dtype=torch.int32, device=device)
        self.observed_max_contacts = torch.zeros((), dtype=torch.int32, device=device)
        self.observed_max_pairs = self.observed_max_contacts.clone()
        self.physics_data = NewtonManager._solver.mjw_data
        self.physics_flags = wp.to_torch(self.physics_data.overflow)
        self.contact_count = wp.to_torch(self.physics_data.nacon)[0]
        self.broad_pair_count = wp.to_torch(self.physics_data.ncollision)[0]
        self.sigma_imi = self.tensor([.01, .02, .02, .01, .01, .01])
        self.reset(self.world_ids)
        deploy, privileged = self.observation_fields()
        self.schema = {"version": 1, "obs_mode": "privileged_teacher",
                       "deploy_obs": field_schema(deploy), "privileged_obs": field_schema(privileged),
                       "group_order_actor": OBS_GROUPS["policy"], "group_order_critic": OBS_GROUPS["critic"],
                       "right_joint_names": list(self.right.joint_names), "reference_offsets_frames": list(LOOKAHEAD),
                       "hinge_names": ["lower_hinge", "upper_hinge"], "fingertip_order": list(RIGHT_TIPS),
                       "physics_randomization_parameter_order": list(PARAMETERS),
                       "depth_axis_order": ["stand_part", "hand_group"], "depth_stand_parts": list(STAND_PARTS),
                       "depth_hand_groups": list(HAND_GROUPS),
                       "phase_normalization": "(frame - 37) / 323", "tray_quaternion_order": "xyzw",
                       "units": {"joint_position": "rad for rotational and m for prismatic",
                                 "joint_velocity": "rad/s for rotational and m/s for prismatic",
                                 "hinge_position": "rad", "tray_position": "m in env-local world axes",
                                 "contact_force": "N in tray axes", "penetration": "mm"}}

    def contact_masks(self):
        table = json.loads(MASK_PATH.read_text())
        if table["frames_inclusive"] != [37, 360]:
            raise ValueError("Contact mask and frozen reference frame ranges disagree")
        mask = np.zeros((324, 2), dtype=bool)
        for j, name in enumerate(RIGHT_TIPS[:2]):
            for start, stop in table["thresholds"]["8"][name]["frame_ranges"]:
                mask[start - self.first:stop - self.first + 1, j] = True
        return torch.as_tensor(mask, device=self.device)

    def pose(self):
        return self.stand.data.body_link_pose_w.torch[:, self.tray_id]

    def tray_local(self, pose, points):
        return quat_apply_inverse(pose[:, None, 3:], points - pose[:, None, :3])

    def build_geometry_reference(self):
        local, world = [], []
        for start in range(0, len(self.ref["right"]), self.n):
            ids = (self.world_ids + start).clamp(max=323)
            for name in ("left", "right", "stand"):
                q = self.ref[name][ids]
                self.scene[name].write_joint_state_to_sim_index(position=q, velocity=torch.zeros_like(q))
            self.sim.forward()
            points = self.right.data.body_link_pos_w.torch[:, self.palm_and_tips]
            local.append(self.tray_local(self.pose(), points))
            world.append(points[:, 1:] - self.scene.env_origins[:, None, :])
        return torch.cat(local)[:324], torch.cat(world)[:324]

    def randomize(self, seed):
        nominal_hinge_friction = self.stand.data.joint_friction_coeff.torch[:, self.hinges].clone()
        common = self.zero.new_ones((self.n, 5))
        if self.scenario == "E2":
            EvaluationScene.randomize_physics(self, seed)
            keys = ("sliding_friction_scale", "pd_stiffness_scale", "pd_damping_scale")
            common[:, :3] = self.tensor([self.perturbations[key] for key in keys]).T
        elif self.scenario == "train":
            rng = substream(seed, 28)
            common = self.tensor(np.column_stack((rng.uniform(.85, 1.15, self.n),
                                                  rng.uniform(.85, 1.15, self.n),
                                                  rng.uniform(.85, 1.15, self.n),
                                                  rng.uniform(.5, 2., (self.n, 2)))))
            solver = NewtonManager._solver
            model = NewtonManager.get_model()
            shape_map = solver.mjc_geom_to_newton_shape.numpy()
            world, geom = np.nonzero(shape_map >= 0)
            shape = shape_map[world, geom]
            labels = np.asarray(model.shape_label)[shape]
            include = np.asarray([any("/" + x + "/" in label for x in ("left", "right", "stand"))
                                  for label in labels])
            indices = torch.as_tensor(shape[include], device=self.device)
            if len(np.unique(shape[include])) != indices.numel():
                raise RuntimeError("Friction geometry map is not distinct per world")
            materials = wp.to_torch(model.shape_material_mu)
            geom_friction = wp.to_torch(solver.mjw_model.geom_friction)
            nominal = geom_friction[world[include], geom[include], 0].clone()
            friction_scale = common[world[include], 0]
            materials[indices] *= friction_scale
            solver.notify_model_changed(ModelFlags.SHAPE_PROPERTIES)
            torch.testing.assert_close(geom_friction[world[include], geom[include], 0], nominal * friction_scale)
            for name in ("right", "left"):
                hand = self.scene[name]
                fingers = self.joint_ids[name]["finger"]
                kp = (hand.data.joint_stiffness.torch[:, fingers] * common[:, 1:2]).contiguous()
                kd = (hand.data.joint_damping.torch[:, fingers] * common[:, 2:3]).contiguous()
                hand.write_joint_stiffness_to_sim_index(stiffness=kp, joint_ids=fingers)
                hand.write_joint_damping_to_sim_index(damping=kd, joint_ids=fingers)
            hinge = (self.stand.data.joint_viscous_friction_coeff.torch[:, self.hinges] * common[:, 3:5]).contiguous()
            self.stand.write_joint_viscous_friction_coefficient_to_sim_index(
                joint_viscous_friction_coeff=hinge, joint_ids=self.hinges)
            torch.testing.assert_close(self.stand.data.joint_viscous_friction_coeff.torch[:, self.hinges], hinge)
        friction = (self.stand.data.joint_friction_coeff.torch[:, self.hinges]
                    if self.scenario == "E2" else nominal_hinge_friction)
        return torch.cat((common, friction), dim=-1)

    def initialize_servo_buffers(self):
        solver = NewtonManager._solver
        model = solver.mj_model
        names = [mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, i) for i in range(model.njnt)]
        channels = []
        for hinge in ("lower_hinge", "upper_hinge"):
            ids = [i for i, name in enumerate(names) if name and name.endswith(hinge)]
            if len(ids) != 1:
                raise RuntimeError(f"Missing native hinge {hinge}")
            drives = np.flatnonzero((model.actuator_trnid[:, 0] == ids[0])
                                    & (model.actuator_trntype == mujoco.mjtTrn.mjTRN_JOINT))
            if len(drives) != 2:
                raise RuntimeError(f"Expected position and velocity PD channels for {hinge}")
            channels.append(drives)
        self.pos_drive, self.vel_drive = self.tensor(channels).long().T
        self.gain = wp.to_torch(solver.mjw_model.actuator_gainprm)
        self.bias = wp.to_torch(solver.mjw_model.actuator_biasprm)

    def reset(self, env_ids):
        # Use an explicit world selection for every mutable episode field and asset command.
        if not env_ids.numel():
            return
        self.scene.reset(env_ids)
        if self.scenario == "train":
            start = torch.randint(37, 341, (env_ids.numel(),), generator=self.generator, device=self.device)
            self.rsi_histogram.scatter_add_(0, start - 37, torch.ones_like(start, dtype=torch.float32))
            jitter = self.zero.new_zeros((env_ids.numel(), 3))
        else:
            start = torch.full_like(env_ids, 37)
            jitter = (torch.rand((env_ids.numel(), 3), generator=self.generator, device=self.device) - .5) * .003
        index = start - self.first
        self.initial_wrist_jitter[env_ids] = jitter
        for name in ("left", "right", "stand"):
            q = self.ref[name][index]
            if name == "right":
                q[:, self.right_wrist[:3]] += jitter
                self.right_command[env_ids] = q
            self.scene[name].write_joint_state_to_sim_index(position=q, velocity=torch.zeros_like(q), env_ids=env_ids)
        self.phase[env_ids] = start
        self.time_started[env_ids] = start
        for data in (self.episode_length_buf, self.prev, self.brace_offset, self.penetration.tensor,
                     self.contact_force, self.brace_force, self.episode_terms, self.episode_contact_steps):
            data[env_ids] = 0
        # The constructor initializes the native flags after the geometry precomputation.
        self.physics_flags[env_ids] = 0
        self.sim.forward()

    def observation_fields(self):
        idx = self.phase - self.first
        commands = (idx[:, None] + self.window).clamp(max=323)
        joints = self.right.data.joint_pos.torch
        if self.encoder_bias is not None:
            joints = joints + self.encoder_bias
        deploy = {
            "right_joint_position": joints.clone(), "right_joint_velocity": self.right.data.joint_vel.torch.clone(),
            "previous_action": self.prev.clone(), "phase": idx[:, None].float() / 323.,
            "offline_right_joint_reference": self.ref["right"][commands],
            "offline_hinge_reference": self.hinge_reference[commands],
        }
        tray = self.pose()
        privileged = {
            "live_hinge_position": self.angles(), "live_hinge_velocity": self.stand.data.joint_vel.torch[:, self.hinges],
            "live_tray_pose": torch.cat((tray[:, :3] - self.scene.env_origins, tray[:, 3:]), dim=-1),
            "right_tip_contact_forces": self.contact_force.clone(),
            "right_hand_penetration": self.penetration.tensor[:, 1].clone(),
            "left_brace_force": self.brace_force[:, None].clone(),
            "physics_randomization": self.physics_parameters,
        }
        return deploy, privileged

    def observations(self):
        deploy, privileged = self.observation_fields()
        groups = {"deploy_obs": deploy, "privileged_obs": privileged}
        return TensorDict({key: torch.cat([v.flatten(1) for v in values.values()], dim=-1)
                           for key, values in groups.items()}, batch_size=[self.n])

    def apply_servo(self):
        # Native independent position/velocity actuators already exist in the MJWarp model.
        # Updating their batched gains retains implicit damping and avoids a model/graph rebuild.
        scale = ((self.episode_length_buf < 20).float() * (1. - self.servo_scale) + self.servo_scale
                 if self.servo_scale else torch.zeros_like(self.episode_length_buf, dtype=torch.float32))
        kp, kv = self.kp * scale[:, None], self.kv * scale[:, None]
        self.gain[:, self.pos_drive, 0] = kp
        self.bias[:, self.pos_drive, 1] = -kp
        self.gain[:, self.vel_drive, 0] = kv
        self.bias[:, self.vel_drive, 2] = -kv

    def advance(self, raw_action, *, measure_reward=True):
        previous_action = self.prev.clone()
        self.prev.mul_(.7).add_(raw_action.clamp(-1., 1.), alpha=.3)
        previous_phase = self.phase.clone()
        self.phase.add_((self.episode_length_buf > 0).long()).clamp_(max=360)
        idx = self.phase - self.first
        right = self.ref["right"][idx] + self.prev @ self.action_map
        self.right_command.copy_(right.clamp(*self.right.data.soft_joint_pos_limits.torch.unbind(-1)))
        self.command(self.right, right)

        # Original left-side hold-brace script, including its load feedback and release.
        release = ((self.phase - 333.) / 15.).clamp(0., 1.)[:, None]
        left = torch.lerp(self.ref["left"][idx.clamp(max=137 - self.first)], self.ref["left"][idx], release)
        feedback = (.8 - self.brace_force) * .0005
        self.brace_offset.sub_(torch.where(self.phase >= 120, feedback, 0.).clamp(-.001, .001)).clamp_(-.016, .006)
        left[:, self.left_z] += self.brace_offset * ((345. - self.phase) / 20.).clamp(0., 1.)
        self.command(self.left, left)

        self.apply_servo()
        if self.servo_scale:
            old, target = self.hinge_reference[previous_phase - self.first], self.hinge_reference[idx]
            velocity = (target - old) / (DECIMATION * DT)
            command = self.stand.actuators.target_command
            command.set_velocity_index(value=velocity.contiguous(), joint_ids=self.hinges)
        self.penetration.peak.zero_()
        for tick in range(DECIMATION):
            if self.servo_scale:
                position = torch.lerp(old, target, (tick + 1) / DECIMATION)
                command.set_position_index(value=position.contiguous(), joint_ids=self.hinges)
            self.scene.write_data_to_sim()
            self.sim.step(render=False)
            self.scene.update(DT)
            self.penetration.sample()
            self.ieee_flags.bitwise_or_(self.physics_flags)
            torch.maximum(self.observed_max_contacts, self.contact_count, out=self.observed_max_contacts)
            torch.maximum(self.observed_max_pairs, self.broad_pair_count, out=self.observed_max_pairs)
        self.episode_length_buf.add_(1)
        self.sample_forces()
        return self.reward(idx, previous_action) if measure_reward else None

    def sample_forces(self):
        right = torch.stack([sensor.data.normal_force_matrix_w.torch[:, 0, 0] for sensor in self.sensors["right"]], 1)
        self.contact_force.copy_(quat_apply_inverse(self.pose()[:, None, 3:], right))
        base = self.stand.data.body_link_pose_w.torch[:, self.base_id]
        left = torch.stack([sensor.data.normal_force_matrix_w.torch[:, 0, 0] for sensor in self.sensors["left"]], 1)
        points = torch.stack([sensor.data.contact_pos_w.torch[:, 0, 0] for sensor in self.sensors["left"]], 1)
        local_force = quat_apply_inverse(base[:, None, 3:], left)
        local_point = self.tray_local(base, points)
        on_top = (local_point[..., 2] > self.brace_z[0]) & (local_point[..., 2] < self.brace_z[1])
        self.brace_force.copy_(torch.where(on_top, local_force[..., 2].clamp_min(0.), 0.).sum(1))

    def reward(self, idx, previous_action):
        hinge_error = (self.angles() - self.hinge_reference[idx]).abs()
        r_task = torch.exp(-.5 * (hinge_error / np.deg2rad(10.)).square().sum(-1))
        points = self.right.data.body_link_pos_w.torch[:, self.palm_and_tips]
        local = self.tray_local(self.pose(), points)
        r_imi = torch.exp(-.5 * ((local - self.goal_local[idx]) / self.sigma_imi[None, :, None]).square().sum(-1)).mean(-1)
        finger = self.joint_ids["right"]["finger"]
        angle_error = self.right.data.joint_pos.torch[:, finger] - self.ref["right"][idx][:, finger]
        r_bc = torch.exp(-.5 * (angle_error / np.deg2rad(15.)).square().mean(-1))
        mask = self.mask[idx]
        forces = self.contact_force[:, :2]
        touch = forces.norm(dim=-1) > 0.
        opposite = torch.nn.functional.cosine_similarity(forces[:, 0], forces[:, 1]) < -.5
        contact_slots = mask.sum(-1)
        eligible = contact_slots > 0
        bonus_eligible = contact_slots == 2
        fraction = (touch & mask).sum(-1) / contact_slots.clamp_min(1)
        r_con = (fraction + .5 * (opposite & touch.all(-1) & bonus_eligible)) / (1. + .5 * bonus_eligible)
        r_smooth = (self.prev - previous_action).square().mean(-1)
        groups = self.penetration.tensor[:, 1].amax(dim=1)
        penetration = groups.amax(-1)
        penalty = self.penalty_weight * (groups - .4).clamp_min(0.).amax(-1).square()
        total = r_task + .2 * r_imi + .1 * r_bc + .2 * r_con - .01 * r_smooth - penalty
        components = torch.stack((r_task, r_imi, r_bc, r_con, r_smooth, penalty, total), dim=-1)
        tip_world = points[:, 1:] - self.scene.env_origins[:, None, :]
        tip_error = (tip_world - self.goal_tip_world[idx]).norm(dim=-1).amax(-1)
        reasons = torch.stack(((hinge_error > np.deg2rad(20.)).any(-1), tip_error > .04, penetration > 5.), dim=-1)
        reasons &= self.episode_length_buf[:, None] > 10
        timeout = (self.phase >= 360) | (self.episode_length_buf >= 414)
        # True failure has priority if it coincides with the horizon.
        timeout &= ~reasons.any(dim=-1)
        return components, reasons, timeout, eligible, penetration


class TeacherEnv(VecEnv):
    def __init__(self, scene):
        self.scene = scene
        self.device = scene.device
        self.num_envs = scene.n
        self.num_actions = 12
        self.max_episode_length = 414
        self.episode_length_buf = scene.episode_length_buf
        self.cfg = scene.schema
        self.obs = scene.observations()

    def get_observations(self):
        return self.obs

    def step(self, actions):
        scene = self.scene
        components, reasons, timeout, eligible, depth = scene.advance(actions)
        scene.episode_terms.add_(components[:, :4])
        scene.episode_contact_steps.add_(eligible.long())
        done = timeout | reasons.any(dim=-1)
        obs = scene.observations()
        env_ids = done.nonzero(as_tuple=True)[0]
        finished_lengths = scene.episode_length_buf[env_ids]
        finished_means = scene.episode_terms[env_ids] / finished_lengths[:, None]
        finished_contacts = scene.episode_contact_steps[env_ids]
        finished_means[:, 3] = scene.episode_terms[env_ids, 3] / finished_contacts.clamp_min(1)
        extras = {"time_outs": timeout, "late_observations": obs,
                  "components": components, "reasons": reasons, "finished_lengths": finished_lengths,
                  "finished_means": finished_means, "finished_contact_valid": finished_contacts > 0,
                  "depth": depth, "contact_eligible": eligible}
        if env_ids.numel():
            scene.reset(env_ids)
            reset_obs = scene.observations()
            self.obs = obs.clone()
            for key in reset_obs.keys():
                self.obs[key][env_ids] = reset_obs[key][env_ids]
        else:
            self.obs = obs
        return self.obs, components[:, -1], done, extras
