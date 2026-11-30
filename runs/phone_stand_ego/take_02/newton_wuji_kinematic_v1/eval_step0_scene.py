"""Evaluation-only scene and observation adapters for the fixed Wuji task."""

from pathlib import Path
from types import SimpleNamespace
from typing import Protocol, TypedDict

import numpy as np
from scipy.spatial.transform import Rotation
import torch
from tensordict import TensorDict
import warp as wp

import isaaclab.sim as sim_utils
from isaaclab.utils.math import quat_apply, quat_apply_inverse, quat_mul
from isaaclab_newton.physics import MJWarpSolverCfg, NewtonCfg, NewtonManager
from newton import ModelFlags

from policy_v0 import DT, HIGH, LOW, GraspScene, TrainingEnv, make_runner
from replay import sha256

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results" / "refactor_step0"
HISTORY = HERE / "results" / "thumb_execution_v1"
THUMB_REF = HERE / "results" / "thumb_repair_v1" / "reference.npz"
CHECKPOINTS = tuple(HISTORY / name / "policy.pt" for name in ("grasp_train", "finish_train"))
SEEDS = (83, 97)
EPISODES = 48
STEPS = 414
NCONMAX = 350
GOAL_DEG = (80., 64.)
LOWER_HINGE_FRICTION_NM = (.52, .78)  # Fixed-base eval range in newton_two_finger_v1/README.md.
RELEASE_MM = {"B0": 24., "B0prime": 0.}
OBSERVATION_KEYS = {"legacy": "legacy_obs", "privileged_teacher": "privileged_obs",
                    "deploy_student": "deploy_obs"}

# Standard deviations per measured component. Wrist translations use metric units.
E3_NOISE = {
    "right_joint_pos": {"angular_rad": .02, "prismatic_m": .002},
    "right_joint_vel": {"angular_rad_s": .05, "prismatic_m_s": .005},
    "right_pinch_tip_pos_m": .002,
    "tray_pos_m": .002,
    "tray_quat_xyzw": {"rotation_vector_rad": .01},
    "hinge_pos_rad": .02,
    "hinge_vel_rad_s": .05,
}


class Observations(TypedDict):
    deploy_obs: dict[str, torch.Tensor]
    privileged_obs: dict[str, torch.Tensor]
    legacy_obs: torch.Tensor | None


class PolicyAdapter(Protocol):
    observation_mode: str

    def __call__(self, observations: Observations) -> torch.Tensor:
        """Return one normalized 12-channel residual action per environment."""
        ...


def checkpoint_metadata():
    return {
        "reference_sha256": sha256(THUMB_REF),
        "grasp_checkpoint_sha256": sha256(CHECKPOINTS[0]),
        "finish_checkpoint_sha256": sha256(CHECKPOINTS[1]),
        "policy_blend_frames": [155, 175],
    }


def config(device, nconmax=NCONMAX, *, cuda_graph=True):
    return sim_utils.SimulationCfg(
        dt=DT, device=device, create_stage_in_memory=True,
        physics=NewtonCfg(num_substeps=2, use_cuda_graph=cuda_graph, solver_cfg=MJWarpSolverCfg(
            integrator="implicitfast", cone="elliptic", njmax=1000, nconmax=nconmax,
            enable_multiccd=True, ccd_iterations=50,
        )),
    )


def scene_args(device, seed, num_envs, release_mm, output):
    return SimpleNamespace(
        device=device, seed=seed, num_envs=num_envs, steps=STEPS, frame=37, full_motion=True,
        wrist=True, pace_grasp=True, hold_brace=True, goal_release_mm=release_mm, edge_weight=1.,
        full_starts=None, reference_end_frame=360, lead_deg=None, lift_assist_mm=0., lift_weight=1.,
        render=False, stiff_stand=True, tray_profile="stiff", output=output, thumb_reference=THUMB_REF,
        review_bounds=(LOW, HIGH, (.008, .013)), annotations=None, learning_rate=None,
        measure_penetration=True, penetration_weight=0., thumb_penetration_weight=0.,
        penetration_tolerance_mm=.5, mode="eval", checkpoint=None, action_noise=.55,
        residual=True, action_slew=.3,
    )


def substream(seed, name):
    return np.random.default_rng(np.random.SeedSequence([seed, name]))


class EvaluationScene(GraspScene):
    def __init__(self, cfg, args, suite, transform_ref=False):
        super().__init__(cfg, args)
        self.suite = suite
        self.transform_ref = transform_ref
        self.joint_ids = {}
        for side in ("left", "right"):
            names = self.scene[side].joint_names
            self.joint_ids[side] = {
                "finger": [i for i, name in enumerate(names) if not name.startswith("virtual_")],
                "prismatic": [names.index(f"virtual_t{axis}") for axis in "xyz"],
                "angular_wrist": [names.index(f"virtual_r{axis}") for axis in "xyz"],
            }
        self.perturbations = {}
        self.encoder_bias = None
        self.expected_base_pose = None
        if suite == "E1":
            self.place_stand(args.seed)
        elif suite == "E2":
            self.randomize_physics(args.seed)
        self.command_targets = {}

    def reference(self, side, phase=None):
        frames = (self.phase if phase is None else phase).long() - self.first
        return self.ref[side][frames]

    def place_stand(self, seed):
        rng = substream(seed, 1)
        translation = rng.uniform(-.01, .01, (self.n, 3))
        yaw_deg = rng.uniform(-10., 10., self.n)
        yaw = Rotation.from_euler("z", yaw_deg, degrees=True)
        base = self.stand.data.root_link_pose_w.torch.clone()
        nominal_pivot = (base[:, :3] - self.scene.env_origins).cpu().numpy()
        base[:, :3] += self.tensor(translation)
        base[:, 3:] = quat_mul(self.tensor(yaw.as_quat()), base[:, 3:])
        self.stand.write_root_link_pose_to_sim_index(root_pose=base.contiguous())
        self.expected_base_pose = base
        self.perturbations.update(stand_translation_world_m=translation.tolist(),
                                  stand_yaw_world_deg=yaw_deg.tolist(),
                                  e1_transform_reference=self.transform_ref)
        if self.transform_ref:
            for side in ("left", "right"):
                ids = self.joint_ids[side]
                shift = ids["prismatic"]
                angular = ids["angular_wrist"]
                source = self.ref[side].cpu().numpy()
                targets = np.broadcast_to(source[:, None], (len(source), self.n, len(source[0]))).copy()
                for env, rotation in enumerate(yaw):
                    pivot = nominal_pivot[env]
                    targets[:, env, shift] = rotation.apply(source[:, shift] - pivot) + pivot + translation[env]
                    # The USD wrist chain composes Rx @ Ry @ Rz (intrinsic XYZ).
                    angles = (rotation * Rotation.from_euler("XYZ", source[:, angular])).as_euler("XYZ")
                    targets[:, env, angular] = source[:, angular] + (
                        (angles - source[:, angular] + np.pi) % (2 * np.pi) - np.pi)
                self.ref[side] = PerWorldReference(self.tensor(targets))
                self.check_transformed_wrist(side, self.tensor(source), self.tensor(yaw.as_quat()), base[:, :3],
                                             self.tensor(translation))

    def check_transformed_wrist(self, side, source, rotation, base_position, translation):
        hand = self.scene[side]
        mount_id = hand.body_names.index(f"{side[0]}_mount")
        pivot = base_position - translation
        for index in (0, 127, len(source) - 1):
            q = source[index].expand(self.n, -1).contiguous()
            hand.write_joint_state_to_sim_index(position=q, velocity=torch.zeros_like(q))
            self.sim.forward()
            original = hand.data.body_link_pose_w.torch[:, mount_id].clone()
            frame = torch.full((self.n,), index, dtype=torch.long, device=self.device)
            q = self.ref[side][frame]
            hand.write_joint_state_to_sim_index(position=q, velocity=torch.zeros_like(q))
            self.sim.forward()
            transformed = hand.data.body_link_pose_w.torch[:, mount_id]
            target_pos = pivot + translation + quat_apply(rotation, original[:, :3] - pivot)
            torch.testing.assert_close(transformed[:, :3], target_pos, rtol=0., atol=2e-5)
            target_quat = quat_mul(rotation, original[:, 3:])
            cosine = (transformed[:, 3:] * target_quat).sum(-1).abs()
            torch.testing.assert_close(cosine, torch.ones_like(cosine), rtol=0., atol=2e-5)

    def check_base_pose(self):
        if self.expected_base_pose is None:
            return
        actual = self.stand.data.body_link_pose_w.torch[:, self.base_id]
        torch.testing.assert_close(actual[:, :3], self.expected_base_pose[:, :3], rtol=0., atol=2e-5)
        cosine = (actual[:, 3:] * self.expected_base_pose[:, 3:]).sum(-1).abs()
        torch.testing.assert_close(cosine, torch.ones_like(cosine), rtol=0., atol=2e-5)

    def randomize_physics(self, seed):
        rng = substream(seed, 2)
        friction = rng.uniform(.7, 1.3, self.n)
        stiffness = np.exp(rng.uniform(np.log(.75), np.log(1.5), self.n))
        damping = np.exp(rng.uniform(np.log(.3), np.log(3.), self.n))
        hinge_friction = rng.uniform(*LOWER_HINGE_FRICTION_NM, self.n)
        bias = rng.uniform(-.01, .01, (self.n, self.right.num_joints))
        bias[:, self.joint_ids["right"]["prismatic"]] = 0.
        self.encoder_bias = self.tensor(bias)

        # Scale both sides of each contact so the high-priority tray also changes the mixed coefficient.
        solver = NewtonManager._solver
        model = NewtonManager.get_model()
        shape_map = solver.mjc_geom_to_newton_shape.numpy()
        materials = wp.to_torch(model.shape_material_mu)
        geom_before = np.broadcast_to(solver.mjw_model.geom_friction.numpy(), (*shape_map.shape, 3)).copy()
        world, geom = np.nonzero(shape_map >= 0)
        shape_indices = shape_map[world, geom]
        labels = np.asarray(model.shape_label)[shape_indices]
        relevant = np.array([any(f"/{name}/" in label for name in ("left", "right", "stand")) for label in labels])
        world, geom, shape_indices = world[relevant], geom[relevant], shape_indices[relevant]
        if not len(shape_indices) or len(np.unique(shape_indices)) != len(shape_indices):
            raise RuntimeError("Expected distinct hand and stand shapes for per-world friction")
        materials[torch.as_tensor(shape_indices, device=self.device)] *= self.tensor(friction[world])
        solver.notify_model_changed(ModelFlags.SHAPE_PROPERTIES)
        geom_after = solver.mjw_model.geom_friction.numpy()
        np.testing.assert_allclose(geom_after[world, geom, 0], geom_before[world, geom, 0] * friction[world],
                                   atol=1e-6, rtol=1e-5)

        passive_nonzero = {}
        for side, hand in (("left", self.left), ("right", self.right)):
            passive = hand.data.joint_viscous_friction_coeff.torch.clone()
            passive_nonzero[side] = int(torch.count_nonzero(passive[0]))
            if passive_nonzero[side]:
                passive *= self.tensor(damping[:, None])
                hand.write_joint_viscous_friction_coefficient_to_sim_index(joint_viscous_friction_coeff=passive)
                torch.testing.assert_close(hand.data.joint_viscous_friction_coeff.torch, passive)
            kp = hand.data.joint_stiffness.torch.clone() * self.tensor(stiffness[:, None])
            kd = hand.data.joint_damping.torch.clone() * self.tensor(damping[:, None])
            hand.write_joint_stiffness_to_sim_index(stiffness=kp)
            hand.write_joint_damping_to_sim_index(damping=kd)
            torch.testing.assert_close(hand.data.joint_stiffness.torch, kp)
            torch.testing.assert_close(hand.data.joint_damping.torch, kd)
        hinge = self.stand.data.joint_friction_coeff.torch[:, self.hinges].clone()
        hinge[:, 0] = self.tensor(hinge_friction)
        self.stand.write_joint_friction_coefficient_to_sim_index(joint_friction_coeff=hinge, joint_ids=self.hinges)
        torch.testing.assert_close(self.stand.data.joint_friction_coeff.torch[:, self.hinges], hinge)
        self.perturbations.update(sliding_friction_scale=friction.tolist(), pd_stiffness_scale=stiffness.tolist(),
                                  pd_damping_scale=damping.tolist(), hand_passive_damping_scale=damping.tolist(),
                                  hand_passive_damping_nonzero_dofs=passive_nonzero,
                                  hinge_friction_nm=hinge.cpu().tolist(), right_angular_encoder_bias_rad=bias.tolist())

    def command(self, asset, targets):
        side = "right" if asset is self.right else "left"
        super().command(asset, targets)
        lo, hi = asset.data.soft_joint_pos_limits.torch.unbind(-1)
        self.command_targets[side] = targets.clamp(lo, hi)


class PerWorldReference:
    """Index a [frame, world, joint] reference with one frame per world."""

    def __init__(self, values):
        self.values = values
        self.worlds = torch.arange(values.shape[1], device=values.device)

    def __getitem__(self, frames):
        return self.values[frames, self.worlds]


class LegacyAdapter:
    observation_mode = "legacy"

    def __init__(self, scene, args):
        self.scene = scene
        env = TrainingEnv(scene)  # Shape/metadata for the historical inference loader.
        self.runners = [make_runner(env, args) for _ in CHECKPOINTS]
        for runner, checkpoint in zip(self.runners, CHECKPOINTS):
            runner.load(str(checkpoint), load_optimizer=False)
        self.policies = [runner.get_inference_policy(device=scene.device) for runner in self.runners]

    def __call__(self, observations):
        batch = TensorDict({"policy": observations["legacy_obs"]}, batch_size=[self.scene.n])
        weight = ((self.scene.phase - 155.) / 20.).clamp(0., 1.)[:, None]
        return torch.lerp(self.policies[0](batch), self.policies[1](batch), weight)


class ObservationStream:
    def __init__(self, scene, seed):
        self.scene = scene
        self.noisy = scene.suite == "E3"
        self.history = []
        self.generator = torch.Generator(device=scene.device).manual_seed(seed + 30_000)
        self.delay_histogram = torch.zeros(3, dtype=torch.long, device=scene.device)

    def noise(self, value, std):
        return value + torch.randn(value.shape, generator=self.generator, device=value.device) * std

    def corrupt(self, deploy):
        scene = self.scene
        noisy = dict(deploy)
        shift = scene.joint_ids["right"]["prismatic"]
        for field in ("right_joint_pos", "right_joint_vel"):
            radial, linear = E3_NOISE[field].values()
            sigma = torch.full_like(deploy[field][0], radial)
            sigma[shift] = linear
            noisy[field] = self.noise(deploy[field], sigma)
        for field in ("right_pinch_tip_pos_m", "tray_pos_m", "hinge_pos_rad", "hinge_vel_rad_s"):
            noisy[field] = self.noise(deploy[field], E3_NOISE[field])
        q = deploy["tray_quat_xyzw"]
        rotation = self.noise(torch.zeros_like(q[:, :3]), E3_NOISE["tray_quat_xyzw"]["rotation_vector_rad"])
        angle = rotation.norm(dim=-1, keepdim=True)
        quaternion = torch.cat((rotation * (.5 * torch.sinc(angle / (2 * torch.pi))), (angle * .5).cos()), dim=-1)
        noisy["tray_quat_xyzw"] = quat_mul(quaternion, q)
        packet = {field: noisy[field] for field in E3_NOISE}
        if not self.history:
            self.history = [packet, packet]
        self.history.append(packet)
        delay = torch.randint(0, 3, (scene.n,), device=scene.device, generator=self.generator)
        for steps in range(3):
            self.delay_histogram[steps] += (delay == steps).sum()
        world = torch.arange(scene.n, device=scene.device)
        for key in packet:
            noisy[key] = torch.stack([past[key] for past in reversed(self.history)])[delay, world]
        self.history.pop(0)
        return noisy

    def read(self, legacy) -> Observations:
        scene = self.scene
        tray = scene.stand.data.body_link_pose_w.torch[:, scene.tray_id]
        origin = scene.scene.env_origins
        joint_pos = scene.right.data.joint_pos.torch
        deploy = {
            "right_joint_pos": joint_pos if scene.encoder_bias is None else joint_pos + scene.encoder_bias,
            "right_joint_vel": scene.right.data.joint_vel.torch,
            "right_pinch_tip_pos_m": scene.right.data.body_link_pos_w.torch[:, scene.right_tips[:2]] - origin[:, None],
            "tray_pos_m": tray[:, :3] - origin,
            "tray_quat_xyzw": tray[:, 3:],
            "hinge_pos_rad": scene.angles(),
            "hinge_vel_rad_s": scene.stand.data.joint_vel.torch[:, scene.hinges],
            "right_joint_reference": scene.reference("right"),
            "phase": scene.phase,
            "previous_action": scene.prev,
        }
        if self.noisy:
            deploy = self.corrupt(deploy)
        privileged = {**scene.measurement, "penetration_mm": scene.penetration.tensor}
        if self.noisy or scene.encoder_bias is not None:
            legacy = legacy.clone()
            n = scene.right.num_joints
            legacy[:, :n] = (deploy["right_joint_pos"] - deploy["right_joint_reference"]).clamp(-1., 1.)
            if self.noisy:
                legacy[:, n:2*n] = (deploy["right_joint_vel"] / 8.).clamp(-2., 2.)
                relative = deploy["right_pinch_tip_pos_m"] - deploy["tray_pos_m"][:, None]
                pads = quat_apply_inverse(deploy["tray_quat_xyzw"][:, None], relative)
                legacy[:, 2*n:2*n+6] = (pads.flatten(1) / .07).clamp(-4., 4.)
                distance = (pads - pads.clamp(scene.low, scene.high)).norm(dim=-1)
                legacy[:, 2*n+6:2*n+8] = (distance / .04).clamp(0., 4.)
                hinge_start = 2*n + 16  # Pad position, distance, two forces and two edge loads.
                legacy[:, hinge_start:hinge_start+2] = deploy["hinge_pos_rad"]
                legacy[:, hinge_start+2:hinge_start+4] = deploy["hinge_vel_rad_s"].clamp(-3., 3.)
        return {"deploy_obs": deploy, "privileged_obs": privileged, "legacy_obs": legacy}
