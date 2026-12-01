"""MVP-2 v2: bounded reference playback, early RSI and curriculum accounting."""

import torch

from mvp2_env import NUM_ENVS, OUT as V1_OUT, REWARD_NAMES, TRAIN_SEED, TeacherEnv, TeacherScene
from mvp2_env import reference_metadata as v1_reference_metadata

OUT = V1_OUT.with_name("mvp2_teacher_v2")
FIRST, LAST = 41, 351
HORIZON = LAST - FIRST + 1
RSI_LAST = 160
EARLY_START_LAST = 140
EPISODE_LIMIT = 414
LOWER_GATE_DEG = 40.
REWARD_GATE = .6
WRIST_ROTATION_SCALE = .10
CONTACT_WEIGHT = .4
ACTION_OVERFLOW_WEIGHT = .05
ACTION_AMPLITUDE_WEIGHT = .01


def reference_metadata():
    return {**v1_reference_metadata(), "active_frames_inclusive": [FIRST, LAST]}


def terminal_status(phase, episode_steps, reasons):
    timeout = (phase >= LAST) | (episode_steps >= EPISODE_LIMIT)
    return reasons & ~timeout[:, None], timeout


class TeacherSceneV2(TeacherScene):
    def __init__(self, cfg, device, seed, worlds, output, scenario):
        self.episode_peak_lower = None
        self.rsi_fixed_start_count = 0
        super().__init__(cfg, device, seed, worlds, output, scenario)
        self.init_frame = FIRST
        self.reference_end_frame = LAST
        self.rsi_histogram = self.rsi_histogram[:RSI_LAST - FIRST + 1]
        self.episode_peak_lower = self.angles()[:, 0].clone()
        for channel, joint in enumerate(self.right_wrist[3:], start=9):
            self.action_map[channel, joint] = WRIST_ROTATION_SCALE
        self.schema.update(version=2, reference_frames_inclusive=[FIRST, LAST],
                           phase_normalization=f"(frame - {FIRST}) / {LAST - FIRST}")

    def reset(self, env_ids, *, probe_start_frame=None):
        if not env_ids.numel():
            return
        self.scene.reset(env_ids)
        size = env_ids.numel()
        if probe_start_frame is not None:
            start = torch.full_like(env_ids, probe_start_frame)
            jitter = self.zero.new_zeros((size, 3))
        elif self.scenario == "train":
            fixed = torch.rand(size, device=self.device, generator=self.generator) < .5
            sampled = torch.randint(FIRST, RSI_LAST + 1, (size,), device=self.device, generator=self.generator)
            start = torch.where(fixed, FIRST, sampled)
            # Device-side counter keeps the reset path asynchronous.
            self.rsi_fixed_start_count = self.rsi_fixed_start_count + fixed.sum()
            self.rsi_histogram.scatter_add_(0, start - FIRST, torch.ones_like(start, dtype=torch.float32))
            jitter = self.zero.new_zeros((size, 3))
        else:
            start = torch.full_like(env_ids, FIRST)
            jitter = (torch.rand((size, 3), generator=self.generator, device=self.device) - .5) * .003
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
                     self.contact_force, self.brace_force, self.episode_terms, self.episode_contact_steps,
                     self.physics_flags):
            data[env_ids] = 0
        if self.episode_peak_lower is not None:
            self.episode_peak_lower[env_ids] = self.hinge_reference[index, 0]
        self.sim.forward()

    def observation_fields(self):
        deploy, privileged = super().observation_fields()
        window = (self.phase[:, None] - self.first + self.window).clamp(max=LAST - self.first)
        deploy["phase"] = ((self.phase[:, None] - FIRST).float() / (LAST - FIRST)).clamp(0., 1.)
        deploy["offline_right_joint_reference"] = self.ref["right"][window]
        deploy["offline_hinge_reference"] = self.hinge_reference[window]
        return deploy, privileged

    def advance(self, raw_action, *, measure_reward=True):
        base = super().advance(raw_action, measure_reward=measure_reward)
        if not measure_reward:
            return None
        components, reasons, _, eligible, depth = base
        torch.maximum(self.episode_peak_lower, self.angles()[:, 0], out=self.episode_peak_lower)
        absolute = raw_action.abs()
        overrun = (absolute - 1.).clamp_min(0.).square().mean(dim=-1)
        amplitude = self.prev.square().mean(dim=-1)
        components[:, -1] += (CONTACT_WEIGHT - .2) * components[:, 3]
        components[:, -1] -= ACTION_OVERFLOW_WEIGHT * overrun + ACTION_AMPLITUDE_WEIGHT * amplitude
        reasons, timeout = terminal_status(self.phase, self.episode_length_buf, reasons)
        return components, reasons, timeout, eligible, depth, {
            "mean_raw_action_abs": absolute.mean(),
            "raw_action_saturated_fraction": (absolute > 1.).float().mean(),
            "raw_action_overflow_penalty": ACTION_OVERFLOW_WEIGHT * overrun.mean(),
            "ema_action_amplitude_penalty": ACTION_AMPLITUDE_WEIGHT * amplitude.mean(),
        }


class TeacherEnvV2(TeacherEnv):
    def step(self, actions):
        scene = self.scene
        components, reasons, timeout, eligible, depth, action_stats = scene.advance(actions)
        scene.episode_terms.add_(components[:, :4])
        scene.episode_contact_steps.add_(eligible.long())
        done = timeout | reasons.any(dim=-1)
        obs = scene.observations()
        env_ids = done.nonzero(as_tuple=True)[0]
        finished_lengths = scene.episode_length_buf[env_ids]
        finished_means = scene.episode_terms[env_ids] / finished_lengths[:, None]
        finished_contacts = scene.episode_contact_steps[env_ids]
        finished_means[:, 3] = scene.episode_terms[env_ids, 3] / finished_contacts.clamp_min(1)
        extras = {"time_outs": timeout, "late_observations": obs, "components": components, "reasons": reasons,
                  "finished_lengths": finished_lengths, "finished_means": finished_means,
                  "finished_contact_valid": finished_contacts > 0, "depth": depth,
                  "finished_start_frames": scene.time_started[env_ids], "finished_peak_lower_deg":
                  scene.episode_peak_lower[env_ids].rad2deg(), "action_stats": action_stats}
        if env_ids.numel():
            scene.reset(env_ids)
            reset_obs = scene.observations()
            self.obs = obs.clone()
            for key in reset_obs.keys():
                self.obs[key][env_ids] = reset_obs[key][env_ids]
        else:
            self.obs = obs
        return self.obs, components[:, -1], done, extras


def early_start_stats(records):
    starts = torch.cat([x["finished_start_frames"] for x in records])
    early = starts <= EARLY_START_LAST
    count = int(early.sum())
    lengths = torch.cat([x["finished_lengths"] for x in records])[early]
    lower = torch.cat([x["finished_peak_lower_deg"] for x in records])[early]
    terms = torch.cat([x["finished_means"] for x in records])[early]
    contact_valid = torch.cat([x["finished_contact_valid"] for x in records])[early]
    means = [None] * 4
    if count:
        means[:3] = terms[:, :3].mean(0).tolist()
    if contact_valid.any():
        means[3] = float(terms[contact_valid, 3].mean())
    peak = float(lower.mean()) if count else None
    metrics = dict(zip(REWARD_NAMES[:4], means))
    metrics["mean_lower_hinge_peak_deg"] = peak
    blockers = [name for name, value in metrics.items()
                if value is None or value < (LOWER_GATE_DEG if name == "mean_lower_hinge_peak_deg" else REWARD_GATE)]
    return {"max_start_frame": EARLY_START_LAST, "finished_episodes": count,
            "eligible_contact_finished_episodes": int(contact_valid.sum()),
            "mean_episode_length": float(lengths.float().mean()) if count else None,
            "mean_lower_hinge_peak_deg": peak, "component_reward_means": dict(zip(REWARD_NAMES[:4], means)),
            "decay_gate_met": not blockers, "blocking_metrics": blockers}
