"""Run the fixed-base Wuji Step 0 evaluation matrix and both diagnostics."""

import argparse
from importlib import import_module, metadata
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import torch

from isaaclab.app import launch_simulation
from isaaclab_newton.physics import NewtonManager

from eval_step0_scene import (
    E3_NOISE, EPISODES, GOAL_DEG, NCONMAX, OBSERVATION_KEYS, RELEASE_MM, RESULTS, SEEDS, STEPS,
    EvaluationScene, LegacyAdapter, Observations, ObservationStream, PolicyAdapter,
    checkpoint_metadata, config, scene_args,
)
from penetration import HAND_GROUPS, STAND_PARTS
from policy_v0 import RIGHT_TIPS

SUITES = ("E0", "E1", "E2", "E3")
CONTACT_OVERFLOW = ("BROADPHASE", "NARROWPHASE", "CCD", "HFIELD", "EPA_HORIZON", "CONTACT_MATCH")


def write_json(path, data):
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def launch(cfg, device):
    return launch_simulation(cfg, {"device": device, "headless": True, "visualizer": "none"})


def versions():
    return {name: metadata.version(name) for name in ("torch", "newton", "mujoco-warp", "warp-lang", "rsl-rl-lib")}


def make_adapter(scene, args, policy_spec) -> PolicyAdapter:
    if policy_spec in RELEASE_MM:
        return LegacyAdapter(scene, args)
    module, attr = policy_spec.split(":", 1)
    factory = getattr(import_module(module), attr)
    adapter = factory(device=scene.device, num_envs=scene.n, num_actions=scene.num_actions,
                      right_joint_names=tuple(scene.right.joint_names))
    if adapter.observation_mode not in OBSERVATION_KEYS:
        raise ValueError(f"Unknown observation mode: {adapter.observation_mode}")
    return adapter


def policy_input(mode, observations: Observations) -> Observations:
    return {
        "deploy_obs": observations["deploy_obs"] if mode != "legacy" else {},
        "privileged_obs": observations["privileged_obs"] if mode == "privileged_teacher" else {},
        "legacy_obs": observations["legacy_obs"] if mode == "legacy" else None,
    }


def unique_dir(path):
    path.mkdir(parents=True, exist_ok=False)
    return path


def case_path(root, suite, policy, seed, transform_ref):
    if policy not in RELEASE_MM and ":" not in policy:
        raise ValueError("Specify a legacy baseline or an importable module:factory")
    safe_name = policy.replace(":", "_")
    if not safe_name or not all(ch.isalnum() or ch in "._-" for ch in safe_name):
        raise ValueError("Policy names must be importable module:factory names")
    suite_name = "E1_transform_ref" if suite == "E1" and transform_ref else suite
    return root / "cases" / suite_name / safe_name / str(seed)


def tracking_errors(scene, side):
    measured = scene.scene[side].data.joint_pos.torch
    ref = scene.reference(side)
    command = scene.command_targets[side]
    values = {}
    for names, target in (("reference", ref), ("command", command)):
        diff = (measured - target).abs()
        for group, ids in scene.joint_ids[side].items():
            unit_scale = 1000. if group == "prismatic" else 180. / np.pi
            values[f"{side}_{group}_{names}"] = diff[:, ids].mean(1) * unit_scale
    return values


def overflow_flags(data):
    from mujoco_warp._src.types import OverflowType

    flags = int(np.bitwise_or.reduce(data.overflow.numpy()))
    return [member.name for member in OverflowType if member.value & flags]


@torch.inference_mode()
def run_case(opts):
    output = unique_dir(case_path(opts.output, opts.suite, opts.policy, opts.seed, opts.e1_transform_ref))
    release = RELEASE_MM.get(opts.policy, 0.)
    args = scene_args(opts.device, opts.seed, EPISODES, release, output)
    cfg = config(opts.device)
    torch.manual_seed(opts.seed)
    with launch(cfg, opts.device):
        scene = EvaluationScene(cfg, args, opts.suite, opts.e1_transform_ref and opts.suite == "E1")
        adapter = make_adapter(scene, args, opts.policy)
        scene.generator.manual_seed(opts.seed + 1000)
        legacy = scene.reset()
        scene.check_base_pose()
        stream = ObservationStream(scene, opts.seed)
        initial_jitter = (scene.right.data.joint_pos.torch - scene.reference("right"))[:, scene.right_wrist[:3]]
        arrays = {}
        tray = STAND_PARTS.index("tray")
        pinch_groups = [HAND_GROUPS.index(name) for name in RIGHT_TIPS[:2]]
        for _ in range(STEPS):
            observations = stream.read(legacy)
            action = adapter(policy_input(adapter.observation_mode, observations))
            if action.shape != scene.zero.shape or action.device != scene.zero.device:
                raise ValueError("The adapter must return [num_envs, 12] actions on the simulation device")
            legacy, _ = scene.step(action)
            measure = scene.measurement
            depth = scene.penetration.tensor[:, 1]
            sample = {
                "phase": scene.phase, "angle_rad": scene.angles(), "action": action,
                "edge_hit": measure["edge_hit"], "brace_force_n": measure["brace_force"],
                "right_peak_mm": depth.flatten(1).amax(dim=1),
                "pinch_depth_mm": depth[:, tray, pinch_groups],
                "fingertip_force_n": measure["right_force"].norm(dim=-1),
                **tracking_errors(scene, "left"), **tracking_errors(scene, "right"),
            }
            for key, value in sample.items():
                arrays.setdefault(key, []).append(value.clone())
        scene.check_base_pose()
        arrays = {key: torch.stack(samples).cpu().numpy() for key, samples in arrays.items()}
        if not all(np.isfinite(values).all() for values in arrays.values()):
            raise RuntimeError("Non-finite rollout values")
        if not (arrays["phase"][-1] == 360.).all():
            raise RuntimeError("The scored horizon did not reach the final reference phase")
        data = NewtonManager._solver.mjw_data
        flags = overflow_flags(data)
        if set(CONTACT_OVERFLOW).intersection(flags) or set(("NEFC", "NJMAX_NNZ")).intersection(flags):
            raise RuntimeError(f"Incomplete contact/constraint data: {flags}")
        np.savez_compressed(output / "rollout.npz", **arrays)
        info = {
            "suite": opts.suite, "policy": opts.policy, "seed": opts.seed, "episodes": EPISODES, "steps": STEPS,
            "fixed_base": scene.stand.is_fixed_base, "observation_mode": adapter.observation_mode,
            "scripted_assistance": {"used": True, "left_reference_brace_and_feedback": True,
                                    "contact_conditioned_reference_pacing": True, "goal_release_mm": release},
            "goal_deg": GOAL_DEG, "nconmax": NCONMAX, "mjwarp_flags": flags,
            "nconmax_actual_per_world_budget": data.naconmax / scene.n,
            "right_wrist_initial_jitter_m": initial_jitter.cpu().tolist(), "jitter_seed": opts.seed + 1000,
            "perturbations": scene.perturbations, "right_fingertip_order": RIGHT_TIPS,
            "deploy_fields": list(observations["deploy_obs"]), "privileged_fields": list(observations["privileged_obs"]),
            "right_joint_names": scene.right.joint_names, "runtime": versions(),
        }
        if opts.suite == "E3":
            info["perturbations"]["e3_observation"] = {
                "noise_sigma": E3_NOISE, "delay_fields": list(E3_NOISE), "delays_control_steps": [0, 1, 2],
                "delay_distribution": "per-world per-control-step discrete uniform, shared by the fields",
                "delay_histogram": stream.delay_histogram.cpu().tolist(), "seed": opts.seed + 30_000,
            }
        if opts.policy in RELEASE_MM:
            info.update(checkpoint_metadata())
        write_json(output / "case.json", info)
        print(f"Completed {opts.suite} {opts.policy} seed {opts.seed} ({EPISODES} episodes)", flush=True)


def child(output, log_name, command, device):
    log_dir = output / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / f"{log_name}.log"
    with log_path.open("w") as log:
        result = subprocess.run([sys.executable, str(Path(__file__).resolve()), "--output", str(output),
                                 "--device", device, *command], stdout=log, stderr=subprocess.STDOUT, check=False)
    if result.returncode:
        raise RuntimeError(f"{log_name} exited with status {result.returncode}. See {log_path}")
    print(f"Completed {log_name}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=RESULTS)
    parser.add_argument("--device", default="cuda:0")
    sub = parser.add_subparsers(dest="command", required=True)
    matrix = sub.add_parser("matrix", help="Run the 16 baseline cells and generate the comparison")
    matrix.add_argument("--e1-transform-ref", action="store_true")
    case = sub.add_parser("case", help="Evaluate one policy, suite and historical seed")
    case.add_argument("suite", choices=SUITES)
    case.add_argument("policy", help="B0, B0prime, or an importable module:factory")
    case.add_argument("seed", type=int, choices=SEEDS)
    case.add_argument("--e1-transform-ref", action="store_true")
    sub.add_parser("reference", help="Run the pure FK collision scan")
    bench = sub.add_parser("benchmark", help="Measure one MJWarp batch size")
    bench.add_argument("num_envs", type=int, choices=(256, 512, 1024))
    bench.add_argument("--nconmax", type=int, default=NCONMAX)
    bench.add_argument("--native-nconmax", action="store_true", help="Use Newton automatic contact capacity floor")
    sub.add_parser("diagnostics", help="Run the reference scan and MJWarp grid")
    sub.add_parser("report", help="Regenerate the JSON and Markdown summaries from completed runs")
    teacher = sub.add_parser("teacher", help="Evaluate the single MVP-2 privileged Teacher with zero hinge assistance")
    teacher.add_argument("teacher_args", nargs=argparse.REMAINDER)
    opts = parser.parse_args()
    if opts.command == "teacher":
        from mvp2_eval import main as teacher_main
        teacher_main(opts.teacher_args)
        return
    opts.output = opts.output.resolve()
    if not opts.output.is_relative_to(RESULTS):
        parser.error(f"Output must be inside {RESULTS}")
    if opts.command == "case":
        run_case(opts)
    elif opts.command in ("reference", "benchmark"):
        if opts.command == "benchmark" and opts.nconmax < 1:
            parser.error("--nconmax must be positive")
        from eval_step0_diagnostics import benchmark, reference_scan
        (reference_scan if opts.command == "reference" else benchmark)(opts)
    elif opts.command == "matrix":
        for suite in SUITES:
            for seed in SEEDS:
                for policy in RELEASE_MM:
                    transformed = opts.e1_transform_ref and suite == "E1"
                    if (case_path(opts.output, suite, policy, seed, transformed) / "case.json").is_file():
                        continue
                    flag = ["--e1-transform-ref"] if transformed else []
                    name = f"{suite}{'_transform_ref' if transformed else ''}_{policy}_{seed}"
                    child(opts.output, name, ["case", suite, policy, str(seed), *flag], opts.device)
        from eval_step0_report import build_reports
        build_reports(opts.output)
    elif opts.command == "diagnostics":
        if not (opts.output / "diagnostic_a" / "scan.json").is_file():
            child(opts.output, "reference", ["reference"], opts.device)
        for worlds in (256, 512, 1024):
            if not (opts.output / "diagnostic_b" / f"{worlds}_ncon{NCONMAX}" / "benchmark.json").is_file():
                child(opts.output, f"benchmark_{worlds}", ["benchmark", str(worlds)], opts.device)
        from eval_step0_report import build_reports
        build_reports(opts.output)
    else:
        from eval_step0_report import build_reports
        build_reports(opts.output)


if __name__ == "__main__":
    main()
