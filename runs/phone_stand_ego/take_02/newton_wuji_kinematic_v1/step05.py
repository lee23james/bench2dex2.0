"""Run Step 0.5 diagnostics using the existing Wuji policy and Newton scene."""

import argparse
from pathlib import Path

import numpy as np
import torch

from eval_step0_scene import EvaluationScene, LegacyAdapter, checkpoint_metadata, config, scene_args
from eval_suite import launch, overflow_flags, versions, write_json
from isaaclab_newton.physics import NewtonManager

OUTPUT = Path(__file__).resolve().parent / "results" / "step05_diagnostics"
PHASES = {"approach": (37, 129), "acquire": (129, 137), "lift": (137, 277), "finish": (277, 361)}


def stats(values):
    return {
        "mean": float(values.mean()), "median": float(np.median(values)), "minimum": float(values.min()),
        "negative_steps": int((values < 0.).sum()), "negative_fraction": float((values < 0.).mean()),
    }


def reward_terms(scene, previous_angles, previous_action, previous_approach):
    """Attribute the reward returned by the unmodified legacy step, in its actual units."""
    m = scene.measurement
    phase = scene.phase
    target = scene.hinge_reference[phase.long() - scene.first]
    error = (scene.angles() - target).abs()
    improvement = ((previous_angles - target).abs() - error) / scene.hinge_range
    edge_weight = scene.edge_weight * ((195. - phase) / 40.).clamp(0., 1.)
    manipulating = ((phase - 155.) / 40.).clamp(0., 1.) * ((345. - phase) / 12.).clamp(0., 1.)
    tracking = scene.lift_weight * (phase >= 137.)
    grip = (m["edge_load"] / .8).clamp(0., 1.).amin(-1)
    direction = torch.nn.functional.cosine_similarity(m["right_force"][:, 0], m["right_force"][:, 1])
    grip = grip * (.5 - .5 * direction).clamp(0., 1.)
    force = m["right_force"].norm(dim=-1)
    cover = (force[:, 2:] / .5).clamp(0., 1.).mean(-1)
    depth = scene.penetration.tensor[:, 1]
    thumb_excess = (depth[:, 2, 1] - scene.penetration_tolerance_mm).clamp(0., 4.)
    whole_excess = (depth.flatten(1).amax(-1) - scene.penetration_tolerance_mm).clamp_min(0.)
    terms = {
        "approach_improvement": edge_weight * 3. * (scene.shape - previous_approach),
        "approach_proximity": edge_weight * .035 * scene.shape,
        "opposing_grip_and_cover": edge_weight * .13 * grip * (1. + .1 * cover),
        "manipulating_tray_touch": .05 * manipulating * (force.amax(-1) / .8).clamp(0., 1.),
        "hinge_tracking_improvement": tracking * 12. * improvement.sum(-1),
        "hinge_tracking_error": -tracking * .35 * (error / scene.hinge_range).sum(-1),
        "hinge_tracking_near_target": tracking * .10 * torch.exp(-error / .17).mean(-1),
        "action_slew_penalty": -.018 * (scene.prev - previous_action).square().mean(-1),
        "excess_tip_force_penalty": -.012 * (force - 6.).clamp_min(0.).mean(-1),
        "right_hand_penetration_penalty": -scene.penetration_weight * whole_excess.square(),
        "thumb_tray_penetration_penalty": -scene.thumb_penetration_weight * thumb_excess.square(),
    }
    return terms, -.007 * thumb_excess.square()


@torch.inference_mode()
def run_reward(device):
    output = OUTPUT / "reward_run"
    output.mkdir(exist_ok=True)
    args = scene_args(device, 83, 48, 24., output)
    cfg = config(device)
    torch.manual_seed(args.seed)
    rows = []
    with launch(cfg, device):
        scene = EvaluationScene(cfg, args, "E0")
        adapter = LegacyAdapter(scene, args)
        scene.generator.manual_seed(1083)
        observation = scene.reset()
        columns = None
        for _ in range(args.steps):
            action = adapter({"deploy_obs": {}, "privileged_obs": {}, "legacy_obs": observation})
            previous_angles = scene.angles().clone()
            previous_action, previous_approach = scene.prev, scene.shape
            observation, total = scene.step(action)
            terms, train_penalty = reward_terms(scene, previous_angles, previous_action, previous_approach)
            row = {"phase": scene.phase, "total": total, **terms,
                   "continuation_thumb_tray_penalty": train_penalty,
                   "continuation_total": total + train_penalty}
            columns = list(row)
            rows.append(torch.stack(list(row.values()), dim=-1))
        flags = overflow_flags(NewtonManager._solver.mjw_data)
        if flags:
            raise RuntimeError(f"MJWarp flagged the E0 rollout: {flags}")
        values = torch.stack(rows).cpu().numpy()
    sample = dict(zip(columns, values.transpose(2, 0, 1)))
    reconstruction = np.abs(sum(sample[k] for k in terms) - sample["total"])
    if not np.isfinite(values).all() or reconstruction.max() > 1e-6 or not (sample["phase"][-1] == 360.).all():
        raise RuntimeError("Legacy reward attribution or rollout validation failed")
    report = {
        "seed": 83, "jitter_seed": 1083, "environments": 48, "steps_per_environment": args.steps,
        "samples": args.steps * 48, "mode": "B0 E0, original 24 mm release",
        "legacy_eval_penetration_weights": {"right_hand": 0., "thumb_tray": 0.},
        "continuation_thumb_tray_weight_on_same_trajectory": .007,
        "reconstruction_max_abs_error": float(reconstruction.max()), "runtime": versions(),
        "raw_columns": columns, "raw_array_axes": ["control_step", "episode", "column"],
        "raw_samples_npz": "reward_run/steps.npz", **checkpoint_metadata(),
        "phase_definition": {k: {"start_inclusive": a, "end_exclusive": b} for k, (a, b) in PHASES.items()},
        "stages": {},
    }
    for stage, (start, stop) in PHASES.items():
        mask = (sample["phase"] >= start) & (sample["phase"] < stop)
        summary = {k: stats(v[mask].astype(np.float64)) for k, v in sample.items() if k != "phase"}
        for key in ("total", "continuation_total"):
            m = summary[key]
            m["risk_trigger"] = m["negative_fraction"] > .2 or m["mean"] < 0.
            m["minimum_alive_bias_for_nonnegative_mean"] = max(0., -m["mean"])
        report["stages"][stage] = {"samples": int(mask.sum()), "statistics": summary}
    report["minimum_constant_bias_all_stage_means"] = {
        key: max(stage["statistics"][key]["minimum_alive_bias_for_nonnegative_mean"]
                 for stage in report["stages"].values())
        for key in ("total", "continuation_total")
    }
    np.savez_compressed(output / "steps.npz", values=values, columns=columns)
    write_json(OUTPUT / "reward_sign.json", report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("diagnostic", choices=("solver", "reference", "reward", "report"))
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    OUTPUT.mkdir(exist_ok=True)
    if args.diagnostic == "reward":
        run_reward(args.device)
    elif args.diagnostic == "solver":
        from step05_solver import run_solver
        run_solver(args.device, OUTPUT)
    elif args.diagnostic == "reference":
        from step05_reference import run_reference
        run_reference(args.device, OUTPUT)
    else:
        from step05_report import build_report
        build_report(OUTPUT)


if __name__ == "__main__":
    main()
