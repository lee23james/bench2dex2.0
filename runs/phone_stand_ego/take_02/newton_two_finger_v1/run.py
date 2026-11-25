"""Run a stand torque probe, an open-loop baseline, or PPO lift training/evaluation."""
import argparse
from hashlib import sha256
import importlib.metadata
import json
import math
from pathlib import Path

from isaaclab.app import add_launcher_args, launch_simulation
import numpy as np
from rsl_rl.env import VecEnv
from rsl_rl.runners import OnPolicyRunner
from tensordict import TensorDict
import torch

from task import DECIMATION, DT, GOAL, LiftScene, sim_config


class LiftEnv(VecEnv):
    def __init__(self, scene):
        self.scene = scene
        self.num_envs = scene.n
        self.num_actions = scene.num_actions
        self.device = scene.device
        self.max_episode_length = scene.episode_steps
        self.episode_length_buf = torch.zeros(scene.n, dtype=torch.long, device=scene.device)
        self.cfg = scene.params
        self.obs = scene.reset()

    def get_observations(self):
        return TensorDict({"policy": self.obs}, batch_size=[self.num_envs])

    def step(self, actions):
        self.obs, reward, _ = self.scene.step(actions)
        self.episode_length_buf += 1
        done = self.episode_length_buf >= self.max_episode_length
        extras = {}
        if self.scene.step_id == self.max_episode_length:
            extras["log"] = {
                "Lift/success": self.scene.success.float().mean(),
                "Lift/peak_deg": self.scene.max_angle.rad2deg().mean(),
                "Lift/hold_seconds": self.scene.longest.float().mean() * DT,
            }
            self.obs = self.scene.reset()
            self.episode_length_buf.zero_()
            done = torch.ones_like(done)
        return self.get_observations(), reward, done, extras


def make_runner(env, args, log_dir=None):
    cfg = {
        "num_steps_per_env": 58, "save_interval": 10, "obs_groups": {"policy": ["policy"],
                                                                  "critic": ["policy"]},
        "policy": {
            "class_name": "ActorCritic", "init_noise_std": args.action_noise,
            "actor_obs_normalization": False, "critic_obs_normalization": False,
            "actor_hidden_dims": [64, 64], "critic_hidden_dims": [64, 64],
            "activation": "elu",
        },
        "algorithm": {
            "class_name": "PPO", "value_loss_coef": 1., "use_clipped_value_loss": True,
            "clip_param": .2, "entropy_coef": .004, "num_learning_epochs": 4,
            "num_mini_batches": 4, "learning_rate": .00035, "schedule": "fixed",
            "gamma": .99, "lam": .95, "desired_kl": .02, "max_grad_norm": 1.,
        },
    }
    runner = OnPolicyRunner(env, cfg, log_dir=log_dir, device=args.device)
    if args.checkpoint:
        info = runner.load(str(args.checkpoint), load_optimizer=args.mode == "train", map_location=args.device)
        if info and info["controller"] != controller_args(args):
            raise ValueError("Checkpoint controller differs from the requested controller")
    elif args.residual:
        with torch.no_grad():
            runner.alg.policy.actor[-1].weight.zero_()
            runner.alg.policy.actor[-1].bias.zero_()
    return runner


def controller_args(args):
    return {"residual": args.residual, "action_slew": args.action_slew, "residual_controller_revision": 2}


def write_report(out, filename, report):
    (out / filename).write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(json.dumps(report, indent=2), flush=True)


@torch.no_grad()
def probe(scene, args):
    # Physically apply a range of joint torques for 0.5 s while the pads are parked.
    axis = scene.hinge_ids[0 if args.probe_axis == "lower" else 1]
    limits = (.45, .92) if args.probe_axis == "lower" else (.10, .33)
    torques = torch.linspace(*limits, scene.n, device=scene.device)
    scene.reset(parking=True)
    initial = scene.stand.data.joint_pos.torch[:, axis].clone()
    angles = []
    for _ in range(60):
        scene.stand.set_joint_effort_target(torques[:, None], joint_ids=[axis])
        scene.tick()
        angles.append(scene.stand.data.joint_pos.torch[:, axis].clone())
    driven = torch.stack(angles)
    scene.stand.set_joint_effort_target(torques[:, None] * 0., joint_ids=[axis])
    release = []
    for _ in range(120):
        scene.tick()
        release.append(scene.stand.data.joint_pos.torch[:, axis].clone())
    moved = (driven - initial).rad2deg().amax(0)
    drift = (torch.stack(release) - release[0]).rad2deg().abs().amax(0)
    write_report(args.output, "probe.json", {
        **scene.params, "axis": args.probe_axis, "torque_nm": torques.tolist(),
        "physics_steps_driven": len(angles), "peak_positive_motion_deg": moved.tolist(),
        "first_torque_moving_over_one_degree_nm": next(
            (float(t) for t, m in zip(torques.tolist(), moved.tolist()) if m > 1.), None),
        "max_drift_after_first_release_sample_deg": drift.tolist(),
    })
    np.savez_compressed(args.output / "probe.npz", torque_nm=torques.cpu().numpy(),
                        initial_rad=initial.cpu().numpy(), driven_rad=driven.cpu().numpy(),
                        release_rad=torch.stack(release).cpu().numpy())


def scripted_action(scene):
    angle = scene.phi()[:, 0]
    lead = ((GOAL + .075 - angle) * 21.).clamp(-.25, .80)
    return torch.stack((lead, torch.full_like(lead, .35), lead * 0.), dim=-1)


@torch.no_grad()
def evaluate(scene, args, policy=None):
    # Pair the very same reset draws across controllers, even if the runner
    # requested an earlier reset while building the observation specification.
    scene.rng.manual_seed(args.seed)
    obs = scene.reset()
    rows, actions = [], []
    for _ in range(scene.episode_steps):
        if policy is not None:
            action = policy(TensorDict({"policy": obs}, batch_size=[scene.n]))
        elif args.mode == "baseline":
            action = scripted_action(scene)
        else:
            action = scene.zero
        obs, _, records = scene.step(action, record=True)
        rows.extend(records)
        actions.append(action.clone())
    trace = {k: torch.stack([row[k] for row in rows]).cpu().numpy() for k in rows[0]}
    trace["actions"] = torch.stack(actions).cpu().numpy()
    trace["env_origin"] = scene.scene.env_origins.cpu().numpy()
    trace["hinge_friction_nm"] = scene.hinge_friction.cpu().numpy()
    trace["reset_hinges_rad"] = scene.reset_angle.cpu().numpy()
    np.savez_compressed(args.output / "rollout.npz", **trace)
    report = {
        **scene.params, "mode": args.mode, "seed": args.seed, "envs": scene.n,
        "newton_version": importlib.metadata.version("newton"),
        "rsl_rl_version": importlib.metadata.version("rsl-rl-lib"),
        "checkpoint": str(args.checkpoint) if args.checkpoint else None,
        "checkpoint_sha256": sha256(args.checkpoint.read_bytes()).hexdigest() if args.checkpoint else None,
        "control_hz": round(1 / (DT * DECIMATION)), "policy_actions": [
            "angular lead about the CAD lower axis", "finger compression", "rim insertion depth"],
    }
    from verify import score
    write_report(args.output, "metrics.json", {**report, **score(trace)})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["probe", "zero", "baseline", "train", "eval"])
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--num-envs", type=int, default=64)
    parser.add_argument("--seed", type=int, default=43)
    parser.add_argument("--initial-deg", type=float, default=0.)
    parser.add_argument("--reset-jitter-deg", type=float, default=0.)
    parser.add_argument("--lower-friction-range", type=float, nargs=2)
    parser.add_argument("--free-base", action="store_true")
    parser.add_argument("--brace", action="store_true", help="Use a third pad to press on the free base")
    parser.add_argument("--probe-axis", choices=["lower", "upper"], default="lower")
    parser.add_argument("--iterations", type=int, default=30)
    parser.add_argument("--residual", action="store_true", help="Learn corrections to the geometric lift controller")
    parser.add_argument("--action-slew", type=float, default=1.)
    parser.add_argument("--action-noise", type=float, default=.5)
    parser.add_argument("--checkpoint", type=Path)
    add_launcher_args(parser)
    args = parser.parse_args()
    if args.num_envs < 1 or args.iterations < 1:
        parser.error("Environment and iteration counts must be positive")
    if args.brace and (not args.free_base or args.mode == "probe"):
        parser.error("Bracing is available for manipulation with a free base")
    if args.mode == "eval" and not args.checkpoint:
        parser.error("eval requires --checkpoint")
    if args.lower_friction_range and not 0. <= args.lower_friction_range[0] <= args.lower_friction_range[1]:
        parser.error("--lower-friction-range expects non-negative ascending bounds")
    if not 0. < args.action_slew <= 1. or args.action_noise <= 0.:
        parser.error("Action slew must be in (0, 1] and noise must be positive")
    args.output.mkdir(parents=True)
    torch.manual_seed(args.seed)
    cfg = sim_config(args.device)
    with launch_simulation(cfg, args):
        scene = LiftScene(cfg, args)
        if args.mode == "probe":
            probe(scene, args)
        elif args.mode in ("train", "eval"):
            env = LiftEnv(scene)
            runner = make_runner(env, args, log_dir=str(args.output / "ppo") if args.mode == "train" else None)
            if args.mode == "train":
                runner.learn(num_learning_iterations=args.iterations)
                args.checkpoint = args.output / "policy.pt"
                runner.save(str(args.checkpoint), infos={"controller": controller_args(args)})
            evaluate(scene, args, runner.get_inference_policy(device=args.device))
        else:
            evaluate(scene, args)


if __name__ == "__main__":
    main()
