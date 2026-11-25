"""Train an index–thumb grasp on the complete Wuji hands in Isaac Lab / Newton."""

import argparse
from functools import partial
import json
from pathlib import Path
import sys

import numpy as np
import imageio.v2 as imageio
import torch
from tensordict import TensorDict
from rsl_rl.env import VecEnv
import isaaclab.sim as sim_utils
from isaaclab.app import launch_simulation
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sensors import ContactSensorCfg
from isaaclab.utils import instantiate
from isaaclab.utils.math import quat_apply, quat_apply_inverse
from isaaclab_newton.physics import MJWarpSolverCfg, NewtonCfg

from replay import (
    TIPS, TAKE, TRAJECTORY, VIEWS, annotate, articulation, camera, load_reference,
    set_colors, sha256, stand_render_asset,
)

# Reuse the PPO runner from the adjacent Newton lift experiment.
sys.path.append(str(TAKE / "newton_two_finger_v1"))
from run import make_runner
from penetration import HAND_GROUPS, STAND_PARTS, PenetrationMonitor

HERE = Path(__file__).resolve().parent
DT = 1 / 120
DECIMATION = 4
GOAL = np.deg2rad(30.)
# Tray-local CAD bands: upper side of the exposed rim for index, underside for thumb.
# Local Z points down when folded. Each band includes its adjacent edge face.
LOW = ((-.024, -.029, .0048), (-.027, -.006, .0085))
HIGH = ((.026, .010, .0090), (.001, .032, .0130))
RIGHT_TIPS = ("index_finger", "thumb", "middle_finger", "ring_finger", "pinky")


def read_review(path):
    review = json.loads(path.read_text())
    if review.get("schema_version") != 1 or review.get("trajectory_sha256") != sha256(TRAJECTORY):
        raise ValueError("Review format or retarget trajectory does not match this task")
    regions = review["regions"]
    names = ("index", "thumb", "brace")
    if not all(regions[name]["approved"] is True for name in names):
        raise ValueError("Review must approve both tray regions and the left-hand brace region")
    low = np.array([regions[name]["low_mm"] for name in names[:2]], dtype=float) / 1000
    high = np.array([regions[name]["high_mm"] for name in names[:2]], dtype=float) / 1000
    brace = np.array(regions["brace"]["z_mm"], dtype=float) / 1000
    if (low.shape != (2, 3) or high.shape != (2, 3) or brace.shape != (2,)
            or not np.isfinite(low).all() or not np.isfinite(high).all()
            or not np.isfinite(brace).all() or np.any(low >= high) or brace[0] >= brace[1]):
        raise ValueError("Expected finite, correctly ordered bounds in millimeters")
    return low.tolist(), high.tolist(), brace.tolist()


class GraspScene:
    def __init__(self, cfg, args):
        self.n = args.num_envs
        self.device = args.device
        self.episode_steps = args.steps
        self.num_actions = 12 if args.wrist else 6
        self.init_frame = args.frame
        self.full_motion = args.full_motion
        self.pace_grasp = args.pace_grasp
        self.hold_brace = args.hold_brace
        self.goal_release = args.goal_release_mm * .001
        self.edge_weight = args.edge_weight
        self.start_frames = args.full_starts
        self.reference_end_frame = args.reference_end_frame
        self.lead_limit = np.deg2rad(args.lead_deg) if args.lead_deg is not None else None
        self.max_wrist_lift = args.lift_assist_mm * .001
        self.lift_weight = args.lift_weight
        self.fps = 30.
        self.generator = torch.Generator(device=self.device).manual_seed(args.seed)
        self.sim = sim_utils.SimulationContext(cfg)
        scene_cfg = InteractiveSceneCfg(num_envs=self.n, env_spacing=.85)
        for side in ("left", "right", "stand"):
            setattr(scene_cfg, side, articulation(side, physics=True))
        if args.render:
            stand_path = args.output / "stand_render.usda"
            stand_render_asset(stand_path)
            scene_cfg.stand.spawn.usd_path = str(stand_path)
            scene_cfg.board_edge = camera("board_edge")
        if args.stiff_stand:
            from contact_profile import configure_stand_contact
            stand_path = configure_stand_contact(Path(scene_cfg.stand.spawn.usd_path),
                                                 args.output / "stand_stiff.usda", parts=("tray",),
                                                 profile=args.tray_profile)
            scene_cfg.stand.spawn.usd_path = str(stand_path)
        for side, names, target in (("right", RIGHT_TIPS, "tray"), ("left", TIPS, "base")):
            for name in names:
                setattr(scene_cfg, f"{side}_{name}", ContactSensorCfg(
                    prim_path=f"{{ENV_REGEX_NS}}/{side}/{side[0]}_{name}_tip_sensor_frame",
                    filter_prim_paths_expr=[f"{{ENV_REGEX_NS}}/stand/{target}"],
                    track_contact_points=True,
                ))
        self.scene = instantiate(scene_cfg)
        self.sim.reset()
        if args.stiff_stand:
            from contact_profile import check_stand_contact
            check_stand_contact(parts=("tray",), profile=args.tray_profile)
        if args.render:
            eye, target = VIEWS["board_edge"]
            self.scene["board_edge"].set_world_poses_from_view(self.tensor([eye]), self.tensor([target]))
            set_colors(self.scene, partial(torch.as_tensor, device=args.device, dtype=torch.float32), args.device)
        self.left, self.right, self.stand = (self.scene[name] for name in ("left", "right", "stand"))
        if not self.stand.is_fixed_base or torch.any(self.stand.data.joint_stiffness.torch):
            raise RuntimeError("Expected the fixed stand with passive hinges")
        frames, qpos, self.fps, _, cols, channels, *_ = load_reference(args.thumb_reference)
        self.first = int(frames[0])
        assert self.fps == 30.
        self.ref = {}
        for name in ("left", "right", "stand"):
            asset = self.scene[name]
            ids = [cols[channels[name][j]] for j in asset.joint_names]
            self.ref[name] = self.tensor(qpos[:, ids])
        self.hinges = [self.stand.joint_names.index(k) for k in ("lower_hinge", "upper_hinge")]
        if self.full_motion:
            if (self.first, int(frames[-1])) != (37, 360):
                raise ValueError("Full-motion phase windows require source frames 37 through 360")
            self.hinge_reference = self.ref["stand"][:, self.hinges]
            self.hinge_range = self.hinge_reference.amax(dim=0) - self.hinge_reference.amin(dim=0)
        self.right_tips = [self.right.body_names.index(f"r_{k}_tip") for k in RIGHT_TIPS]
        self.tray_id = self.stand.body_names.index("tray")
        self.base_id = self.stand.body_names.index("base")
        self.sensors = {
            side: [self.scene[f"{side}_{name}"] for name in names]
            for side, names in (("right", RIGHT_TIPS), ("left", TIPS))
        }
        self.right_wrist = [self.right.joint_names.index(f"virtual_{part}{axis}")
                            for part in "tr" for axis in "xyz"]
        self.left_z = self.left.joint_names.index("virtual_tz")
        low, high, self.brace_z = args.review_bounds
        self.low, self.high = self.tensor(low), self.tensor(high)
        self.action_map = torch.zeros(self.num_actions, self.right.num_joints, device=args.device)
        for channel, finger in ((0, "index_finger"), (3, "middle_finger"), (4, "ring_finger"), (5, "pinky")):
            for joint, weight in (("mcp_flex", .42), ("pip", .66), ("dip", .40)):
                self.action_map[channel, self.right.joint_names.index(f"r_{finger}_{joint}")] = weight
        self.action_map[1, self.right.joint_names.index("r_thumb_cmc_abd")] = .40
        for joint, weight in (("cmc_flex", .38), ("mcp", .46), ("ip", .40)):
            self.action_map[2, self.right.joint_names.index(f"r_thumb_{joint}")] = weight
        if args.wrist:
            for i, (joint, weight) in enumerate(zip(self.right_wrist, (.022, .022, .022, .27, .27, .27))):
                self.action_map[6 + i, joint] = weight
        self.zero = torch.zeros((self.n, self.num_actions), device=args.device)
        self.params = dict(scene="fixed Wuji Hand 2 / Newton MJWarp", reference="TopoRetarget + WiLoR",
                           seed=args.seed, train_start_frame=args.frame, physics_hz=120, control_hz=30,
                           action_dim=self.num_actions, goal_deg=30, tray_local_roi_m=dict(low=low, high=high),
                           brace_z_m=self.brace_z,
                           annotations_sha256=sha256(args.annotations) if args.annotations else None,
                           reference_end_frame=self.reference_end_frame,
                           reference_lead_limit_deg=args.lead_deg,
                           grasp_wrist_lift_mm=args.lift_assist_mm,
                           lift_reward_scale=args.lift_weight,
                           tabletop_collider=False, episode_steps=self.episode_steps)
        if self.full_motion:
            self.params.update(full_motion=True, train_start_frames=self.start_frames or [37],
                               goal_deg=self.hinge_reference[-1].rad2deg().tolist(),
                               pace_grasp=self.pace_grasp, hold_brace=self.hold_brace, edge_reward_scale=self.edge_weight,
                               learning_rate_override=args.learning_rate)
        self.step_id = 0
        if args.thumb_reference:
            self.params["thumb_reference_sha256"] = sha256(args.thumb_reference)
        if self.goal_release:
            self.params["goal_release_mm"] = args.goal_release_mm
        if args.stiff_stand or args.thumb_penetration_weight:
            self.params.update(stiff_tray=args.stiff_stand, tray_profile=args.tray_profile,
                               thumb_penetration_weight=args.thumb_penetration_weight)

        self.penetration = PenetrationMonitor(self.n, self.device) if args.measure_penetration else None
        self.penetration_weight = args.penetration_weight
        self.thumb_penetration_weight = args.thumb_penetration_weight
        self.penetration_tolerance_mm = args.penetration_tolerance_mm
        if self.penetration:
            self.params.update(penetration_weight=self.penetration_weight,
                               penetration_reward_hand="right",
                               penetration_tolerance_mm=self.penetration_tolerance_mm,
                               penetration_axes=["control_step", "environment", "hand", "stand_part", "hand_group"],
                               penetration_hands=["left", "right"], penetration_parts=STAND_PARTS,
                               penetration_groups=HAND_GROUPS, penetration_sample_hz=120)

    def tensor(self, values):
        return torch.as_tensor(values, device=self.device, dtype=torch.float32)

    def angles(self):
        return self.stand.data.joint_pos.torch[:, self.hinges]

    def sample(self):
        result = {}
        for side, part_id in (("right", self.tray_id), ("left", self.base_id)):
            pose = self.stand.data.body_link_pose_w.torch[:, part_id]
            orientation = pose[:, None, 3:].expand(-1, len(TIPS), -1)
            forces = torch.stack([s.data.normal_force_matrix_w.torch[:, 0, 0] for s in self.sensors[side]], 1)
            points = torch.stack([s.data.contact_pos_w.torch[:, 0, 0] for s in self.sensors[side]], 1)
            local_force = quat_apply_inverse(orientation, forces)
            local_points = quat_apply_inverse(orientation, points - pose[:, None, :3])
            if side == "right":
                tip_pos = self.right.data.body_link_pos_w.torch[:, self.right_tips]
                pad = quat_apply_inverse(orientation, tip_pos - pose[:, None, :3])
                result["right_pad"] = pad
                result["right_force"] = local_force
                result["right_point"] = local_points.nan_to_num()
                result["distance"] = (pad[:, :2] - pad[:, :2].clamp(self.low, self.high)).norm(dim=-1)
                on_band = ((local_points[:, :2] >= self.low) & (local_points[:, :2] <= self.high)).all(-1)
                normal = local_force[:, :2, 2] * self.tensor([-1., 1.])
                result["right_normal"] = normal
                result["edge_load"] = torch.where(on_band, normal.clamp_min(0.), 0.)
                result["edge_hit"] = on_band & (normal >= .25)
            else:
                on_top = (local_points[..., 2] > self.brace_z[0]) & (local_points[..., 2] < self.brace_z[1])
                # Forces are on the sensor links. An upward reaction means downward force on the base.
                result["brace_force"] = torch.where(on_top, local_force[..., 2].clamp_min(0.), 0.).sum(1)
                result["left_force"] = local_force
                result["left_point"] = local_points.nan_to_num()
        return result

    def reset(self):
        self.scene.reset()
        if self.penetration:
            self.penetration.peak.zero_()
        self.step_id = 0
        self.phase = torch.full((self.n,), float(self.init_frame), device=self.device)
        if self.goal_release:
            self.release_progress = torch.zeros_like(self.phase)
            self.release_direction = torch.zeros(self.n, 3, device=self.device)
        if self.start_frames:
            starts = self.tensor(self.start_frames)
            self.phase = starts[torch.arange(self.n, device=self.device) % len(starts)]
        self.brace_offset = torch.zeros(self.n, device=self.device)
        self.wrist_lift = torch.zeros_like(self.brace_offset)
        self.prev = self.zero.clone()
        self.progress = torch.zeros(self.n, device=self.device)
        for name, asset in (("left", self.left), ("right", self.right), ("stand", self.stand)):
            target = self.ref[name][self.phase.long() - self.first]
            if name == "right":
                jitter = torch.rand((self.n, 3), generator=self.generator, device=self.device) - .5
                target[:, self.right_wrist[:3]] += jitter * .003
            asset.write_joint_state_to_sim_index(position=target, velocity=torch.zeros_like(target))
        self.sim.forward()
        self.measurement = self.sample()
        self.shape = self.approach(self.measurement)
        self.pos_peak = self.angles()[:, 0].clamp_min(0.)
        self.pinch_ticks = torch.zeros(self.n, device=self.device)
        return self.observations()

    def approach(self, measurement):
        return torch.exp(-measurement["distance"] / .016).mean(1)

    def observations(self):
        ref = self.ref["right"][self.phase.long() - self.first]
        q = self.right.data.joint_pos.torch
        speed = self.right.data.joint_vel.torch
        m = self.measurement
        return torch.cat((
            (q - ref).clamp(-1., 1.), (speed / 8.).clamp(-2., 2.),
            (m["right_pad"][:, :2].reshape(self.n, -1) / .07).clamp(-4., 4.),
            (m["distance"] / .04).clamp(0., 4.), (m["right_force"][:, :2].flatten(1) / 6.).clamp(-2., 2.),
            (m["edge_load"] / 4.).clamp(0., 2.), self.angles(),
            self.stand.data.joint_vel.torch[:, self.hinges].clamp(-3., 3.),
            m["brace_force"][:, None].clamp(max=8.) / 8.,
            (self.phase[:, None] - self.first) / 118., self.prev,
        ), dim=1).nan_to_num()

    def command(self, asset, targets):
        lo, hi = asset.data.soft_joint_pos_limits.torch.unbind(-1)
        asset.actuators.target_command.set_position_index(value=targets.clamp(lo, hi))

    def step(self, action):
        action = .7 * self.prev + .3 * action.clamp(-1., 1.)
        speeds = torch.where(self.phase < 129., 1., .24)
        can_lift = self.measurement["edge_hit"].all(-1)
        speeds = torch.where(can_lift, 1., speeds)
        if self.full_motion:
            previous_angles = self.angles().clone()
            if self.pace_grasp:
                speeds = torch.where(self.phase < 156., speeds, 1.) * float(self.step_id > 0)
            else:
                speeds = float(self.step_id > 0)
        if self.lead_limit is not None:
            next_frame = (self.phase + speeds).long().clamp(max=self.reference_end_frame) - self.first
            next_angle = self.ref["stand"][next_frame, self.hinges[0]]
            ahead = next_angle > self.angles()[:, 0].clamp_min(0.) + self.lead_limit
            speeds = torch.where(ahead, 0., speeds)
        self.phase = (self.phase + speeds).clamp(max=float(self.reference_end_frame))
        i = self.phase.long() - self.first
        right = self.ref["right"][i] + action @ self.action_map
        if self.goal_release:
            goal_error = (previous_angles - self.hinge_reference[-1]).abs().amax(dim=1)
            start_release = ((self.phase >= 264.) & (goal_error <= np.deg2rad(4.))
                             & (self.release_progress == 0.))
            tray_orientation = self.stand.data.body_link_pose_w.torch[:, self.tray_id, 3:]
            outward = quat_apply(tray_orientation, self.tensor([0., 1., 0.]).expand(self.n, -1))
            self.release_direction = torch.where(start_release[:, None], outward, self.release_direction)
            active = start_release | (self.release_progress > 0.)
            self.release_progress = (self.release_progress + active / 9.).clamp(max=1.)
            fade = ((360. - self.phase) / 5.).clamp(0., 1.)
            right[:, self.right_wrist[:3]] += (
                self.goal_release * self.release_progress * fade)[:, None] * self.release_direction
        if self.max_wrist_lift:
            # Lift the commanded wrist after both fingers take load. Back off on a slip.
            change = torch.where(can_lift & (self.angles()[:, 0] < GOAL), .0008, -.0002)
            self.wrist_lift = (self.wrist_lift + change).clamp(0., self.max_wrist_lift)
            right[:, self.right_wrist[2]] += self.wrist_lift
        # Keep the left hand in the reference brace posture while the right hand opens the stand.
        left = self.ref["left"][i if self.full_motion else i.clamp(max=137 - self.first)].clone()
        if self.hold_brace:
            release = ((self.phase - 333.) / 15.).clamp(0., 1.)[:, None]
            left = torch.lerp(self.ref["left"][i.clamp(max=137 - self.first)], left, release)
        feedback = (.8 - self.measurement["brace_force"]) * .0005
        brace_active = self.phase >= 120
        self.brace_offset = (self.brace_offset - torch.where(brace_active, feedback, 0.).clamp(-.001, .001)).clamp(-.016, .006)
        brace_weight = ((345. - self.phase) / 20.).clamp(0., 1.) if self.full_motion else 1.
        left[:, self.left_z] += self.brace_offset * brace_weight
        self.command(self.left, left)
        self.command(self.right, right)
        if self.penetration:
            self.penetration.peak.zero_()
        for _ in range(DECIMATION):
            self.scene.write_data_to_sim()
            self.sim.step(render=False)
            self.scene.update(DT)
            if self.penetration:
                self.penetration.sample()
        self.step_id += 1
        self.measurement = self.sample()
        m = self.measurement
        q = self.angles()
        touch = m["edge_hit"].all(-1)
        grip = (m["edge_load"] / .8).clamp(0., 1.).amin(-1)
        approach = self.approach(m)
        angle = q[:, 0].clamp(0., GOAL)
        new_progress = (angle - self.progress).clamp_min(0.)
        self.progress = torch.maximum(self.progress, angle)
        direction = torch.nn.functional.cosine_similarity(m["right_force"][:, 0], m["right_force"][:, 1])
        grip *= (.5 - .5 * direction).clamp(0., 1.)
        cover = (m["right_force"][:, 2:].norm(dim=-1) / .5).clamp(0., 1.).mean(-1)
        contact_reward = 3.0 * (approach - self.shape) + .035 * approach + .13 * grip * (1. + .1 * cover)
        if self.full_motion:
            target = self.hinge_reference[i]
            error = (q - target).abs()
            improvement = ((previous_angles - target).abs() - error) / self.hinge_range
            edge_weight = ((195. - self.phase) / 40.).clamp(0., 1.)
            manipulating = ((self.phase - 155.) / 40.).clamp(0., 1.) * ((345. - self.phase) / 12.).clamp(0., 1.)
            tracking = (self.phase >= 137) * (12. * improvement.sum(-1)
                        - .35 * (error / self.hinge_range).sum(-1)
                        + .10 * torch.exp(-error / .17).mean(-1))
            tray_touch = (m["right_force"].norm(dim=-1).amax(dim=-1) / .8).clamp(0., 1.)
            reward = self.edge_weight * edge_weight * contact_reward + .05 * manipulating * tray_touch + self.lift_weight * tracking
        else:
            reward = (contact_reward + self.lift_weight * grip * (14. * new_progress + .20 * angle / GOAL)
                      - .12 * (q[:, 1].abs() - .20).clamp_min(0.))
        reward -= (.018 * (action - self.prev).square().mean(-1)
                   + .012 * (m["right_force"].norm(dim=-1) - 6.).clamp_min(0.).mean(1))
        if self.penetration_weight:
            peak = self.penetration.tensor[:, 1].flatten(1).amax(dim=1)
            reward -= self.penetration_weight * (peak - self.penetration_tolerance_mm).clamp_min(0.).square()
        if self.thumb_penetration_weight:
            thumb_depth = self.penetration.tensor[:, 1, STAND_PARTS.index("tray"), HAND_GROUPS.index("thumb")]
            excess_mm = (thumb_depth - self.penetration_tolerance_mm).clamp(0., 4.)
            reward -= self.thumb_penetration_weight * excess_mm.square()
        self.prev, self.shape = action, approach
        self.pinch_ticks += touch
        self.pos_peak = torch.maximum(self.pos_peak, q[:, 0])
        return self.observations(), reward


class TrainingEnv(VecEnv):
    def __init__(self, scene):
        self.scene = scene
        self.device = scene.device
        self.num_envs = scene.n
        self.num_actions = scene.num_actions
        self.max_episode_length = scene.episode_steps
        self.episode_length_buf = torch.zeros(scene.n, device=scene.device, dtype=torch.long)
        self.cfg = scene.params
        self.obs = scene.reset()

    def get_observations(self):
        return TensorDict({"policy": self.obs}, batch_size=[self.num_envs])

    def step(self, action):
        self.obs, rewards = self.scene.step(action)
        self.episode_length_buf += 1
        done = self.episode_length_buf >= self.max_episode_length
        extras = {}
        if self.scene.step_id >= self.max_episode_length:
            extras["log"] = {"Grasp/peak_deg": self.scene.pos_peak.rad2deg().mean(),
                             "Grasp/pinch_steps": self.scene.pinch_ticks.mean()}
            extras["time_outs"] = done.clone()
            self.obs = self.scene.reset()
            self.episode_length_buf.zero_()
        return self.get_observations(), rewards, done, extras


@torch.no_grad()
def evaluate(scene, args, policy=None):
    scene.init_frame = args.eval_frame
    scene.start_frames = None
    scene.generator.manual_seed(args.seed + 1000)
    features = scene.reset()
    data = {k: [] for k in ("angle", "edge_hit", "right_force", "right_point", "left_force",
                             "left_point", "brace_force", "distance", "phase", "action")}
    video = imageio.get_writer(args.output / "replay.mp4", fps=30, codec="libx264") if args.render else None
    if scene.penetration:
        data["penetration_mm"] = []
    for _ in range(scene.episode_steps):
        batch = TensorDict({"policy": features}, batch_size=[scene.n])
        action = scene.zero if policy is None else policy(batch)
        features, _ = scene.step(action)
        if scene.penetration:
            data["penetration_mm"].append(scene.penetration.tensor.clone())
        for k in ("edge_hit", "right_force", "right_point", "left_force", "left_point", "brace_force", "distance"):
            data[k].append(scene.measurement[k].clone())
        data["angle"].append(scene.angles().clone())
        data["phase"].append(scene.phase.clone())
        data["action"].append(action.clone())
        if video is not None:
            scene.sim.render()
            sensor = scene.scene["board_edge"]
            sensor.update(0., force_recompute=True)
            image = sensor.data.output["rgb"].torch[0, ..., :3].cpu().numpy()
            frame = int(scene.phase[0])
            angle = scene.angles()[0].rad2deg().cpu().numpy()
            ref_angle = scene.ref["stand"][frame - scene.first, scene.hinges].rad2deg().cpu().numpy()
            video.append_data(annotate(image, "board_edge", frame, (scene.step_id - 1) / 30., angle, ref_angle))
    if video is not None:
        video.close()
    arrays = {k: torch.stack(v).cpu().numpy() for k, v in data.items()}
    a, contacts = np.rad2deg(arrays["angle"]), arrays["edge_hit"].all(-1)
    lifted = contacts & (a[..., 0] > 2.)
    holding = (a[..., 0] >= 30.) & contacts & (arrays["brace_force"] >= .25)
    streak = np.zeros(scene.n, dtype=int)
    longest = np.zeros_like(streak)
    for active in holding:
        streak = np.where(active, streak + 1, 0)
        longest = np.maximum(longest, streak)
    report = {
        **scene.params,
        "eval_start_frame": args.eval_frame,
        "envs": scene.n,
        "mode": args.mode,
        "lower_peak_deg": float(a[..., 0].max()),
        "upper_peak_abs_deg": float(np.abs(a[..., 1]).max()),
        "median_lower_peak_deg": float(np.median(a[..., 0].max(0))),
        "envs_reached_30_deg": int((a[..., 0].max(0) >= 30.).sum()),
        "envs_held_30_deg_half_second": int((longest >= 15).sum()),
        "envs_with_edge_pinch": int(contacts.any(0).sum()),
        "envs_with_pinch_above_2_deg": int(lifted.any(0).sum()),
        "peak_lower_while_pinching_deg": float(a[..., 0][contacts].max()) if contacts.any() else None,
        "edge_hits_index_thumb": arrays["edge_hit"].sum((0, 1)).tolist(),
        "peak_load_index_thumb_n": np.linalg.norm(arrays["right_force"][:, :, :2], axis=-1).max((0, 1)).tolist(),
        "min_distance_index_thumb_mm": (1000. * arrays["distance"].min((0, 1))).tolist(),
        "peak_left_brace_n": float(arrays["brace_force"].max()),
        "left_brace_fraction_during_lift": float((arrays["brace_force"][lifted] >= .25).mean()) if lifted.any() else None,
    }
    if scene.full_motion:
        reference = scene.hinge_reference.rad2deg().cpu().numpy()[arrays["phase"].astype(int) - scene.first]
        error = np.abs(a - reference)
        report.update(final_median_deg=np.median(a[-1], axis=0).tolist(),
                      full_hinge_mae_deg=error.mean(axis=(0, 1)).tolist(),
                      final_both_within_10_deg=int((error[-1] <= 10.).all(axis=-1).sum()))
    if scene.penetration:
        depth = arrays["penetration_mm"]
        peak = depth.max(axis=(2, 3, 4))
        peak_by_hand = depth.max(axis=(3, 4))
        step, env, side, part, finger = np.unravel_index(depth.argmax(), depth.shape)
        report.update(penetration_peak_mm=float(peak.max()),
                      penetration_control_step_p95_mm=float(np.percentile(peak, 95)),
                      penetration_episode_peak_median_mm=float(np.median(peak.max(axis=0))),
                      penetration_peak_by_hand_mm=peak_by_hand.max(axis=(0, 1)).tolist(),
                      penetration_control_step_p95_by_hand_mm=np.percentile(peak_by_hand, 95, axis=(0, 1)).tolist(),
                      penetration_fraction_above_tolerance=float((peak > scene.penetration_tolerance_mm).mean()),
                      penetration_worst=dict(step=int(step), env=int(env), phase=float(arrays["phase"][step, env]),
                                             hand=("left", "right")[side], part=STAND_PARTS[part],
                                             hand_group=HAND_GROUPS[finger]) if peak.max() > 0 else None)
        if scene.full_motion:
            reached_goal = (error[-1] <= 5.).all(axis=1)
            within_depth = peak.max(axis=0) <= scene.penetration_tolerance_mm
            report["final_both_within_5_deg_and_entire_episode_within_depth_tolerance"] = int(
                (reached_goal & within_depth).sum())
    (args.output / "metrics.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    np.savez_compressed(args.output / "rollout.npz", **arrays)
    print(json.dumps(report, indent=2, allow_nan=False), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("zero", "train", "eval"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--num-envs", type=int, default=32)
    parser.add_argument("--iterations", type=int, default=20)
    parser.add_argument("--seed", type=int, default=43)
    parser.add_argument("--steps", type=int)
    parser.add_argument("--frame", type=int, default=103)
    parser.add_argument("--eval-frame", type=int, default=37)
    parser.add_argument("--reference-end-frame", type=int, choices=range(155, 161), default=155,
                        metavar="155–160", help="Last reference frame in the lower-hinge lift experiment")
    parser.add_argument("--annotations", type=Path, help="Reviewed contact regions exported from the local page")
    parser.add_argument("--wrist", action="store_true")
    parser.add_argument("--full-motion", action="store_true", help="Follow the complete 324-frame two-hinge task")
    parser.add_argument("--pace-grasp", action="store_true", help="Slow reference frames 129–155 while seeking the pinch")
    parser.add_argument("--hold-brace", action="store_true", help="Keep the left-hand brace pose through frame 333, then blend into withdrawal")
    parser.add_argument("--edge-weight", type=float, default=1., help="Scale the full-motion approach and edge-contact reward")
    parser.add_argument("--full-starts", nargs="+", type=int, help="Training-only groups of reference start frames")
    parser.add_argument("--learning-rate", type=float, help="Override PPO learning rate after checkpoint loading")
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--finish-checkpoint", type=Path, help="Blend to a full-motion policy over reference frames 155–175")
    parser.add_argument("--lead-deg", type=float, help="Limit reference lower hinge lead over the physical hinge")
    parser.add_argument("--lift-assist-mm", type=float, default=0., help="Bound added wrist lift after a measured pinch")
    parser.add_argument("--lift-weight", type=float, default=1., help="Scale physical lower-hinge reward")
    parser.add_argument("--render", action="store_true", help="Render a Newton replay with a single environment")
    parser.add_argument("--measure-penetration", action="store_true", help="Record signed MJWarp hand–stand contact penetration")
    parser.add_argument("--thumb-reference", type=Path, help="Use a corrected variant of the source thumb trajectory")
    parser.add_argument("--thumb-only-update", action="store_true",
                        help="Update only the two thumb outputs of the actor and train the critic")
    parser.add_argument("--penetration-weight", type=float, default=0., help="Right-hand reward penalty per square mm beyond tolerance")
    parser.add_argument("--thumb-penetration-weight", type=float, default=0.,
                        help="Thumb–tray reward penalty per square mm beyond tolerance, capped at 4 mm of excess")
    parser.add_argument("--stiff-stand", action="store_true", help="Use a less compliant Newton contact profile on the tray")
    parser.add_argument("--tray-profile", choices=("stiff", "preserve-friction", "moderate"), default="stiff")
    parser.add_argument("--goal-release-mm", type=float, default=0.,
                        help="Withdraw the right wrist outward after both passive hinges enter the target band")
    parser.add_argument("--penetration-tolerance-mm", type=float, default=1., help="Allowed contact overlap in mm")
    args = parser.parse_args()
    if not all(np.isfinite(value) and value >= 0 for value in
               (args.penetration_weight, args.thumb_penetration_weight, args.penetration_tolerance_mm)):
        parser.error("Penetration weight and tolerance must be finite and nonnegative")
    if not np.isfinite(args.goal_release_mm) or args.goal_release_mm < 0. or (args.goal_release_mm and not args.full_motion):
        parser.error("Goal release needs a finite nonnegative distance and full-motion mode")
    args.measure_penetration |= max(args.penetration_weight, args.thumb_penetration_weight) > 0.
    if args.thumb_only_update and (args.mode != "train" or args.checkpoint is None or args.thumb_reference is None):
        parser.error("--thumb-only-update requires training with a checkpoint and a repaired thumb reference")
    if args.full_motion:
        horizon = 414 if args.pace_grasp else 324
        if (args.eval_frame != 37 or args.steps not in (None, horizon) or args.lead_deg is not None
                or args.lift_assist_mm != 0):
            parser.error(f"Full-motion evaluation covers frames 37–360 in {horizon} steps, without lift or lead assists")
        args.frame, args.reference_end_frame, args.steps = 37, 360, horizon
    elif args.pace_grasp or args.hold_brace or args.edge_weight != 1.:
        parser.error("--pace-grasp, --hold-brace and --edge-weight require --full-motion")
    elif args.steps is None:
        args.steps = 128
    if args.full_starts and (not args.full_motion or args.mode != "train" or 37 not in args.full_starts
                             or len(args.full_starts) > args.num_envs or not all(37 <= start <= 360 for start in args.full_starts)):
        parser.error("--full-starts needs full-motion training with valid groups including frame 37")
    if args.learning_rate is not None and (args.mode != "train" or not 0. < args.learning_rate < 1.):
        parser.error("--learning-rate needs training mode and a value in (0, 1)")
    if not np.isfinite(args.edge_weight) or args.edge_weight < 0.:
        parser.error("--edge-weight must be finite and nonnegative")
    if args.mode == "eval" and args.checkpoint is None:
        parser.error("eval requires --checkpoint")
    if args.finish_checkpoint and (args.mode != "eval" or not args.full_motion):
        parser.error("--finish-checkpoint requires full-motion evaluation")
    if args.render and (args.num_envs != 1 or args.mode == "train"):
        parser.error("--render requires a single evaluation environment")
    if args.lead_deg is not None and args.lead_deg <= 0.:
        parser.error("--lead-deg expects a positive angle")
    if not 0. <= args.lift_assist_mm <= 30.:
        parser.error("--lift-assist-mm expects a distance from 0 to 30")
    if args.lift_weight <= 0.:
        parser.error("--lift-weight expects a positive multiplier")
    if min(args.num_envs, args.steps, args.iterations) < 1 or not all(37 <= f <= 155 for f in (args.frame, args.eval_frame)):
        parser.error("Counts must be positive and start frames within 37–155")
    args.review_bounds = (LOW, HIGH, (.008, .013))
    if args.annotations:
        try:
            args.review_bounds = read_review(args.annotations)
        except (OSError, KeyError, TypeError, ValueError) as error:
            parser.error(f"Invalid annotations: {error}")
    args.action_noise, args.action_slew, args.residual = .55, .3, True
    args.output.mkdir(parents=True)
    torch.manual_seed(args.seed)
    cfg = sim_utils.SimulationCfg(
        dt=DT, device=args.device, create_stage_in_memory=True,
        physics=NewtonCfg(num_substeps=2, use_cuda_graph=True, solver_cfg=MJWarpSolverCfg(
            integrator="implicitfast", cone="elliptic", njmax=1000, nconmax=350,
            enable_multiccd=True, ccd_iterations=50,
        )),
    )
    with launch_simulation(cfg, dict(device=args.device, headless=True, visualizer="none")):
        scene = GraspScene(cfg, args)
        if args.mode == "zero":
            evaluate(scene, args)
        else:
            checkpoint, args.checkpoint = args.checkpoint, None
            runner = make_runner(TrainingEnv(scene), args,
                                 str(args.output / "ppo") if args.mode == "train" else None)
            if checkpoint is not None:
                runner.load(str(checkpoint), load_optimizer=args.mode == "train" and not args.thumb_only_update)
            if args.mode == "train":
                if args.thumb_only_update:
                    actor = runner.alg.policy.actor
                    runner.alg.policy.requires_grad_(False)
                    runner.alg.policy.critic.requires_grad_(True)
                    layer = actor[-1].requires_grad_(True)
                    mask = torch.zeros_like(layer.bias)
                    mask[1:3] = 1.
                    layer.weight.register_hook(lambda gradient: gradient * mask[:, None])
                    layer.bias.register_hook(lambda gradient: gradient * mask)
                    scene.params["thumb_only_update"] = True
                if args.learning_rate is not None:
                    runner.alg.learning_rate = args.learning_rate
                    for group in runner.alg.optimizer.param_groups:
                        group["lr"] = args.learning_rate
                runner.learn(num_learning_iterations=args.iterations)
                runner.save(str(args.output / "policy.pt"))
            policy = runner.get_inference_policy(device=args.device)
            if args.finish_checkpoint:
                finish_runner = make_runner(runner.env, args)
                finish_runner.load(str(args.finish_checkpoint), load_optimizer=False)
                finish_policy = finish_runner.get_inference_policy(device=args.device)
                start_policy = policy

                def policy(observations):
                    weight = ((scene.phase - 155.) / 20.).clamp(0., 1.)[:, None]
                    return torch.lerp(start_policy(observations), finish_policy(observations), weight)

                scene.params.update(start_checkpoint_sha256=sha256(checkpoint),
                                    finish_checkpoint_sha256=sha256(args.finish_checkpoint),
                                    policy_blend_frames=[155, 175])
            evaluate(scene, args, policy)


if __name__ == "__main__":
    main()
