"""Kinematic clearance and MJWarp sizing diagnostics for Step 0."""

from contextlib import contextmanager
import os
import subprocess
from threading import Event, Thread
from time import perf_counter
from unittest.mock import patch

import mujoco
import mujoco_warp as mjw
import numpy as np
import torch
import warp as wp

import isaaclab.sim as sim_utils
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.utils import instantiate
from isaaclab_newton.physics import NewtonManager

from contact_profile import configure_stand_contact
from eval_step0_scene import NCONMAX, STEPS, THUMB_REF, EvaluationScene, LegacyAdapter, config, scene_args
from eval_suite import CONTACT_OVERFLOW, launch, overflow_flags, unique_dir, versions, write_json
from penetration import HAND_GROUPS, STAND_PARTS, PenetrationMonitor
from replay import articulation, load_reference


def over_ranges(frames, depths, threshold):
    indices = np.flatnonzero(depths > threshold)
    runs = np.split(indices, np.flatnonzero(np.diff(indices) > 1) + 1)
    return [[int(frames[run[0]]), int(frames[run[-1]])] for run in runs if run.size]


@torch.inference_mode()
def reference_scan(opts):
    output = unique_dir(opts.output / "diagnostic_a")
    cfg = config(opts.device, cuda_graph=False)
    report = {"frame_range_inclusive": [37, 360], "reference_fps": 30, "physics_steps": 0,
              "measurement": "right hand against all five stand parts, maximum negative signed distance",
              "collision_profile": "same stiff tray as B0", "runtime": versions(), "variants": {}}
    with launch(cfg, opts.device):
        sim = sim_utils.SimulationContext(cfg)
        scene_cfg = InteractiveSceneCfg(num_envs=1, env_spacing=.85)
        for name in ("left", "right", "stand"):
            setattr(scene_cfg, name, articulation(name, physics=True))
        path = output / "stand_stiff.usda"
        scene_cfg.stand.spawn.usd_path = str(configure_stand_contact(scene_cfg.stand.spawn.usd_path, path))
        scene = instantiate(scene_cfg)
        sim.reset()
        monitor = PenetrationMonitor(1, opts.device)
        solver = NewtonManager._solver
        before = sim.get_physics_step_count()
        for variant, reference_path in (("frozen_source", None), ("repaired_thumb", THUMB_REF)):
            frames, qpos, fps, _, columns, channels, _, _, source_sha, reference_sha = load_reference(reference_path)
            if not np.array_equal(frames, np.arange(37, 361)) or fps != 30:
                raise RuntimeError("Expected consecutive source frames 37–360 at 30 Hz")
            targets = {}
            for name, joints in channels.items():
                asset = scene[name]
                if not asset.is_fixed_base or set(joints) != set(asset.joint_names):
                    raise RuntimeError(f"Unexpected articulation in FK scan: {name}")
                ids = [columns[joints[joint]] for joint in asset.joint_names]
                targets[name] = torch.as_tensor(qpos[:, ids], device=opts.device, dtype=torch.float32)
            by_part_and_group = []
            counts = []
            for index in range(len(frames)):
                for name, target in targets.items():
                    q = target[index:index+1]
                    scene[name].write_joint_state_to_sim_index(position=q, velocity=torch.zeros_like(q))
                sim.forward()
                solver._update_mjc_data(solver.mjw_data, NewtonManager.get_model(), NewtonManager.get_state_0())
                mjw.kinematics(solver.mjw_model, solver.mjw_data)
                mjw.collision(solver.mjw_model, solver.mjw_data)
                monitor.peak.zero_()
                monitor.sample()
                by_part_and_group.append(monitor.tensor[0, 1].clone())
                counts.append(torch.stack((wp.to_torch(monitor.data.nacon)[0],
                                           wp.to_torch(monitor.data.ncollision)[0])))
            counts = torch.stack(counts).cpu().numpy()
            flags = overflow_flags(monitor.data)
            if counts.max() > monitor.data.naconmax or set(flags).intersection(CONTACT_OVERFLOW):
                raise RuntimeError(f"Contact budget exceeded during kinematic scan: {flags}")
            depths = torch.stack(by_part_and_group).cpu().numpy()
            peaks = depths.max(axis=(1, 2))
            index, part, group = np.unravel_index(int(depths.argmax()), depths.shape)
            report["variants"][variant] = {
                "source_trajectory_sha256": source_sha, "reference_pose_sha256": reference_sha,
                "max_mm": float(peaks[index]), "peak_frame": int(frames[index]),
                "peak_stand_part": STAND_PARTS[part], "peak_hand_group": HAND_GROUPS[group],
                "above_2mm_inclusive": over_ranges(frames, peaks, 2.),
                "above_5mm_inclusive": over_ranges(frames, peaks, 5.),
                "frames_above_2mm": int((peaks > 2.).sum()), "frames_above_5mm": int((peaks > 5.).sum()),
                "global_contact_count_max": int(counts[:, 0].max()),
                "global_broadphase_pair_count_max": int(counts[:, 1].max()),
                "frames": [{"frame": int(frame), "right_peak_mm": float(peak)}
                           for frame, peak in zip(frames, peaks)],
            }
            np.savez_compressed(output / f"{variant}.npz", frame=frames, right_depth_mm=depths)
        if sim.get_physics_step_count() != before:
            raise RuntimeError("The FK diagnostic must perform zero physics steps")
        report["global_contact_capacity"] = monitor.data.naconmax
    write_json(output / "scan.json", report)


@wp.kernel
def record_capacity(
    contacts: wp.array(dtype=wp.int32), broad_pairs: wp.array(dtype=wp.int32),
    rows: wp.array(dtype=wp.int32), peaks: wp.array(dtype=wp.int32),
):
    world = wp.tid()
    if world == 0:
        wp.atomic_max(peaks, 0, contacts[0])
        wp.atomic_max(peaks, 1, broad_pairs[0])
    wp.atomic_max(peaks, 2, rows[world])


class BenchmarkMonitor(PenetrationMonitor):
    def __init__(self, worlds, device):
        super().__init__(worlds, device)
        self.peaks = wp.zeros(3, dtype=wp.int32, device=device)
        self.worlds = worlds

    def sample(self):
        super().sample()
        d = self.data
        wp.launch(record_capacity, dim=self.worlds, device=self.peak.device,
                  inputs=[d.nacon, d.ncollision, d.nefc, self.peaks])


class MemorySampler:
    def __init__(self):
        self.samples = []
        self.stop = Event()
        self.thread = Thread(target=self.poll, daemon=True)

    def sample(self):
        output = subprocess.check_output(
            ["nvidia-smi", "--query-compute-apps=pid,used_gpu_memory", "--format=csv,noheader,nounits"], text=True)
        for line in output.splitlines():
            pid, memory = line.split(",", 1)
            if int(pid) == os.getpid():
                value = int(memory)
                self.samples.append(value)
                return value
        return None

    def poll(self):
        while not self.stop.is_set():
            self.sample()
            self.stop.wait(.25)

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, *exc):
        self.stop.set()
        self.thread.join()


@contextmanager
def contact_allocation(nconmax, native):
    """Allocate an exact diagnostic cap by omitting unused CPU template contacts."""
    allocation = {}
    if native:
        yield allocation
        return

    put_data = mjw.put_data

    def allocate(model, template, **kwargs):
        allocation["cpu_template_contacts"] = int(template.ncon)
        if template.ncon > nconmax:
            # The source model's all-zero initialization overlaps the two hands. The
            # benchmark overwrites qpos at frame 37 before the first scored physics tick.
            # Use the same qpos/vel/time as the initializer without copying its derived contacts.
            initial = mujoco.MjData(model)
            initial.qpos[:] = template.qpos
            initial.qvel[:] = template.qvel
            initial.ctrl[:] = template.ctrl
            initial.time = template.time
            template = initial
        kwargs["nconmax"] = nconmax
        return put_data(model, template, **kwargs)

    with patch.object(mjw, "put_data", allocate):
        yield allocation


@torch.inference_mode()
def benchmark(opts):
    suffix = "_native" if opts.native_nconmax else ""
    output = unique_dir(opts.output / "diagnostic_b" / f"{opts.num_envs}_ncon{opts.nconmax}{suffix}")
    cfg = config(opts.device, opts.nconmax)
    args = scene_args(opts.device, 83, opts.num_envs, 24., output)
    torch.manual_seed(args.seed)
    warmup_steps = 32
    with MemorySampler() as memory, launch(cfg, opts.device):
        with contact_allocation(opts.nconmax, opts.native_nconmax) as allocation:
            scene = EvaluationScene(cfg, args, "E0")
        policy = LegacyAdapter(scene, args)
        monitor = BenchmarkMonitor(scene.n, scene.device)
        scene.penetration = monitor
        if not opts.native_nconmax and monitor.data.naconmax != scene.n * opts.nconmax:
            raise RuntimeError("MJWarp did not allocate the requested exact contact budget")

        def tick(legacy):
            action = policy({"deploy_obs": {}, "privileged_obs": {}, "legacy_obs": legacy})
            return scene.step(action)[0]

        scene.generator.manual_seed(args.seed + 1000)
        features = scene.reset()
        for _ in range(warmup_steps):
            features = tick(features)
        scene.generator.manual_seed(args.seed + 1000)
        features = scene.reset()
        monitor.peaks.zero_()
        monitor.data.overflow.zero_()
        memory_before = memory.sample()
        torch.cuda.synchronize(scene.device)
        wp.synchronize_device(scene.device)
        start = perf_counter()
        for _ in range(STEPS):
            features = tick(features)
        torch.cuda.synchronize(scene.device)
        wp.synchronize_device(scene.device)
        elapsed = perf_counter() - start
        memory_after = memory.sample()
        phase_complete = bool((scene.phase == 360.).all())
        contacts, pairs, rows = map(int, monitor.peaks.numpy())
        data = monitor.data
        flags = overflow_flags(data)
        report = {
            "num_envs": opts.num_envs, "seed": args.seed, "nconmax_requested": opts.nconmax,
            "allocation_mode": "native" if opts.native_nconmax else "exact",
            "nconmax_actual_per_world_budget": data.naconmax / scene.n, "global_contact_capacity": data.naconmax,
            "global_ccd_capacity": data.naccdmax, "max_active_contacts_global": contacts,
            "max_broadphase_pairs_global": pairs, "max_constraint_rows_any_world": rows,
            "global_capacity_fraction_max": max(contacts, pairs) / data.naconmax,
            "contact_overflow": bool(set(flags).intersection(CONTACT_OVERFLOW)
                                     or max(contacts, pairs) > data.naconmax),
            "mjwarp_flags": flags, "control_steps": STEPS, "warmup_control_steps": warmup_steps,
            "control_batches_per_s": STEPS / elapsed, "env_control_steps_per_s": STEPS * scene.n / elapsed,
            "env_physics_steps_per_s": 4 * STEPS * scene.n / elapsed,
            "elapsed_s": elapsed, "all_worlds_reached_frame_360": phase_complete,
            "gpu_device": torch.cuda.get_device_name(scene.device), "gpu_process_mib_before_timing": memory_before,
            "gpu_process_mib_after_timing": memory_after,
            "gpu_process_mib_peak_sampled": max(memory.samples) if memory.samples else None,
            "memory_sampling_interval_s": .25, "runtime": versions(), **allocation,
        }
    write_json(output / "benchmark.json", report)
    print(f"{scene.n} worlds in {elapsed:.2f}s at {report['env_control_steps_per_s']:.0f} env steps/s", flush=True)
