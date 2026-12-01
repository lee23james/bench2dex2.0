"""MVP-2 v3 whole-hand contact, reference windows and post-decay episode cohorts."""

import mujoco_warp
import numpy as np
import torch
import warp as wp
from isaaclab_newton.physics import NewtonManager
from mujoco_warp._src.support import contact_force_fn
from newton import ShapeFlags

from mvp2_env import REWARD_NAMES
from mvp2_v2_env import (EARLY_START_LAST, FIRST, LAST, LOWER_GATE_DEG, OUT as V2_OUT,
                         TeacherEnvV2, TeacherSceneV2)
from penetration import HAND_GROUPS, STAND_PARTS
from reference_v2 import OUT as REFERENCE_OUT
from replay import sha256

OUT = V2_OUT.with_name("mvp2_teacher_v3")
CONTACT_THRESHOLD_N = .15
CONTACT_WEIGHT = .4
MISS_WEIGHT = .15
IMITATION_WEIGHT = .15
TASK_GATE = .80
CONTACT_GATE = .50
COOLDOWN = 10
ZERO_KP = .05


def runs(mask):
    return [chunk[[0, -1]].tolist() for chunk in
            np.split(np.flatnonzero(mask), np.flatnonzero(np.diff(np.flatnonzero(mask)) > 1) + 1) if chunk.size]


def contact_windows(hinges, first, fps):
    speed = np.abs(np.rad2deg(np.gradient(hinges, 1. / fps, axis=0))).max(axis=1)
    active = np.arange(first, first + len(speed))
    allowed = (active >= FIRST) & (active <= LAST)
    raw = runs((speed > 2.) & allowed)
    if not raw:
        raise ValueError("No reference hinge motion above 2 deg/s in the active window")
    core = raw[:1]
    for start, end in raw[1:]:
        if start - core[-1][1] - 1 <= 15:
            core[-1] = [core[-1][0], end]
        else:
            core.append([start, end])

    def expand(before):
        mask = np.zeros_like(allowed)
        for start, end in core:
            mask |= (active >= first + start - before) & (active <= first + end + 5)
        return mask & allowed

    positive, miss = expand(25), expand(5)
    spans = lambda segments: [[first + start, first + end] for start, end in segments]
    return positive, miss, {
        "fps": fps, "angular_speed_difference": "centered finite difference", "min_abs_hinge_speed_deg_s": 2.,
        "max_filled_gap_frames": 15, "raw_motion_frames": spans(raw), "core_motion_frames": spans(core),
        "contact_reward_mask": {"padding_before_after_frames": [25, 5], "frames_inclusive": spans(runs(positive))},
        "contact_miss_mask": {"padding_before_after_frames": [5, 5], "frames_inclusive": spans(runs(miss))},
    }


def reference_metadata(scene):
    return {"reference_path": "results/reference_v2/reference.npz",
            "reference_sha256": sha256(REFERENCE_OUT / "reference.npz"), "active_frames_inclusive": [FIRST, LAST],
            "contact_windows": scene.window_metadata}


@wp.kernel
def reduce_tray_force(count: wp.array[int], worlds: wp.array[int], pairs: wp.array[wp.vec2i],
                      category: wp.array2d[int], tray: int, right_min: int, right_max: int,
                      cone: int, frames: wp.array[wp.mat33], friction: wp.array[mujoco_warp._src.types.vec5],
                      dimensions: wp.array[int], addresses: wp.array2d[int], constraint_forces: wp.array2d[float],
                      max_constraints: int, totals: wp.array[float]):
    contact = wp.tid()
    if contact >= count[0]:
        return
    world = worlds[contact]
    a, b = pairs[contact][0], pairs[contact][1]
    if world < 0 or world >= category.shape[0] or a < 0 or b < 0:
        return
    low = wp.min(category[world, a], category[world, b])
    high = wp.max(category[world, a], category[world, b])
    if low == tray and high >= right_min and high <= right_max:
        force = contact_force_fn(cone, frames, friction, dimensions, addresses, constraint_forces, max_constraints,
                                 count, world, contact, False)
        if force[0] > 0.0:
            wp.atomic_add(totals, world, force[0])


class TrayContact:
    def __init__(self, monitor, device):
        solver = NewtonManager._solver
        self.model = solver.mjw_model
        self.data = monitor.data
        self.categories = monitor.category
        self.tray_code = -1 - STAND_PARTS.index("tray")
        self.hand_first, self.hand_last = 1 + len(HAND_GROUPS), 2 * len(HAND_GROUPS)
        self.totals = wp.zeros(self.categories.shape[0], dtype=float, device=device)
        self.force_n = wp.to_torch(self.totals)

    def sample(self):
        data, con = self.data, self.data.contact
        self.totals.zero_()
        wp.launch(reduce_tray_force, dim=data.naconmax, device=self.totals.device,
                  inputs=[data.nacon, con.worldid, con.geom, self.categories, self.tray_code,
                          self.hand_first, self.hand_last, self.model.opt.cone,
                          con.frame, con.friction, con.dim, con.efc_address, data.efc.force, data.njmax, self.totals])

    def coverage(self):
        model = NewtonManager.get_model()
        mapping = NewtonManager._solver.mjc_geom_to_newton_shape.numpy()
        categories = self.categories.numpy()
        path = [model.body_label[i] if i >= 0 else "" for i in model.shape_body.numpy()]
        collisions = (model.shape_flags.numpy() & int(ShapeFlags.COLLIDE_SHAPES)) != 0
        right_set = {i for i, body in enumerate(path) if "/right/" in body and collisions[i]}
        tray_set = {i for i, body in enumerate(path) if body.endswith("/stand/tray") and collisions[i]}
        right_geoms = (categories >= self.hand_first) & (categories <= self.hand_last)
        tray_geoms = categories == self.tray_code
        actual_right = set(mapping[right_geoms]) & right_set
        actual_tray = set(mapping[tray_geoms]) & tray_set
        all_right_mapped = bool(right_set) and actual_right == right_set
        all_tray_mapped = bool(tray_set) and actual_tray == tray_set
        if not (all_right_mapped and all_tray_mapped):
            raise RuntimeError(f"Missing solver collision geometry: "
                               f"{[path[i] for i in sorted((right_set - actual_right) | (tray_set - actual_tray))][:20]}")
        body_labels = sorted({path[i].rsplit("/", 1)[-1] for i in actual_right})
        return {"source": "MJWarp contact_force_fn, positive normal component in contact frame",
                "reduction": "sum scalar normal loads on all right-hand/tray pairs at final physics substep",
                "threshold_n_strictly_greater_than": CONTACT_THRESHOLD_N, "uses_penetration_as_contact": False,
                "all_right_hand_collision_shapes_mapped": all_right_mapped, "all_tray_collision_shapes_mapped": all_tray_mapped,
                "right_hand_collision_bodies": body_labels,
                "right_hand_collision_geoms_per_world": int(len(actual_right) // len(mapping)),
                "tray_collision_geoms_per_world": int(len(actual_tray) // len(mapping)),
                "num_worlds": len(mapping)}

    def crosscheck(self):
        data, con = self.data, self.data.contact
        n = int(wp.to_torch(data.nacon)[0])
        world = wp.to_torch(con.worldid)[:n].long()
        geom = wp.to_torch(con.geom)[:n].long()
        category = wp.to_torch(self.categories)
        valid = (world >= 0) & (world < len(category)) & (geom >= 0).all(1)
        ids = valid.nonzero(as_tuple=True)[0]
        first, second = category[world[ids, None], geom[ids]].unbind(1)
        lo, hi = torch.minimum(first, second), torch.maximum(first, second)
        ids = ids[(lo == self.tray_code) & (hi >= self.hand_first) & (hi <= self.hand_last)]
        if not ids.numel():
            return None
        forces = wp.empty(int(ids.numel()), dtype=wp.spatial_vector, device=self.totals.device)
        mujoco_warp.contact_force(self.model, self.data, wp.from_torch(ids.int().contiguous()), False, forces)
        normal = wp.to_torch(forces)[:, 0].clamp_min(0.)
        expected = torch.zeros_like(self.force_n).scatter_add_(0, world[ids], normal)
        torch.testing.assert_close(expected, self.force_n, atol=2e-5, rtol=1e-5)
        a = category[world[ids, None], geom[ids]].amax(1)
        # Code 12 covers palm/wrist and other non-finger collision bodies.
        palm_load = (a == self.hand_last) & (normal > 0.)
        return {"pair_count": int(ids.numel()), "loaded_pairs": int((normal > 0.).sum()),
                "palm_or_other_loaded_pairs": int(palm_load.sum()),
                "max_difference_n": float((expected - self.force_n).abs().max()),
                "worlds_above_threshold": int((expected > CONTACT_THRESHOLD_N).sum())}


class TeacherSceneV3(TeacherSceneV2):
    def __init__(self, cfg, device, seed, worlds, output, scenario):
        self.contact_monitor = None
        self.episode_kp_generation = None
        self.kp_generation = 0
        super().__init__(cfg, device, seed, worlds, output, scenario)
        reward, miss, self.window_metadata = contact_windows(self.hinge_reference.cpu().numpy(), self.first, self.fps)
        self.contact_reward_mask = torch.as_tensor(reward, device=device)
        self.contact_miss_mask = torch.as_tensor(miss, device=device)
        self.contact_monitor = TrayContact(self.penetration, device)
        self.episode_kp_generation = torch.zeros_like(self.phase)
        self.episode_contact_hits = torch.zeros_like(self.phase)
        self.episode_miss_window_steps = torch.zeros_like(self.phase)

    def contact_masks(self):
        # The inherited v1 digit contact term is zero; v3 supplies the part-level contact term.
        return torch.zeros((len(self.hinge_reference), 2), dtype=torch.bool, device=self.device)

    def reset(self, env_ids, *, probe_start_frame=None):
        super().reset(env_ids, probe_start_frame=probe_start_frame)
        if self.episode_kp_generation is not None:
            self.episode_kp_generation[env_ids] = self.kp_generation
            self.episode_contact_hits[env_ids] = 0
            self.episode_miss_window_steps[env_ids] = 0
            self.contact_monitor.force_n[env_ids] = 0.

    def sample_forces(self):
        super().sample_forces()
        self.contact_monitor.sample()

    def advance(self, raw_action, *, measure_reward=True):
        result = super().advance(raw_action, measure_reward=measure_reward)
        if not measure_reward:
            return None
        components, reasons, timeout, _, depth, action = result
        idx = self.phase - self.first
        hit = self.contact_monitor.force_n > CONTACT_THRESHOLD_N
        positive = self.contact_reward_mask[idx]
        miss_window = self.contact_miss_mask[idx]
        rewarded_contact = (positive & hit).float()
        missed_contact = (miss_window & ~hit).float()
        components[:, 3] = rewarded_contact
        components[:, -1] += CONTACT_WEIGHT * rewarded_contact - MISS_WEIGHT * missed_contact
        components[:, -1] += (IMITATION_WEIGHT - .20) * components[:, 1]
        self.episode_contact_hits.add_((miss_window & hit).long())
        self.episode_miss_window_steps.add_(miss_window.long())
        action.update(r_miss=missed_contact.mean(), r_miss_penalty=MISS_WEIGHT * missed_contact.mean(),
                      whole_hand_tray_contact_fraction=hit.float().mean())
        return components, reasons, timeout, positive, depth, action


class TeacherEnvV3(TeacherEnvV2):
    def step(self, actions):
        scene = self.scene
        components, reasons, timeout, eligible, depth, action_stats = scene.advance(actions)
        scene.episode_terms.add_(components[:, :4])
        scene.episode_contact_steps.add_(eligible.long())
        done = timeout | reasons.any(dim=-1)
        obs = scene.observations()
        env_ids = done.nonzero(as_tuple=True)[0]
        lengths = scene.episode_length_buf[env_ids]
        means = scene.episode_terms[env_ids] / lengths[:, None]
        reward_window_steps = scene.episode_contact_steps[env_ids]
        means[:, 3] = scene.episode_terms[env_ids, 3] / reward_window_steps.clamp_min(1)
        extras = {"time_outs": timeout, "late_observations": obs, "components": components, "reasons": reasons,
                  "finished_lengths": lengths, "finished_means": means,
                  "finished_contact_valid": reward_window_steps > 0, "depth": depth,
                  "finished_start_frames": scene.time_started[env_ids],
                  "finished_peak_lower_deg": scene.episode_peak_lower[env_ids].rad2deg(),
                  "finished_generation": scene.episode_kp_generation[env_ids],
                  "finished_miss_window_steps": scene.episode_miss_window_steps[env_ids],
                  "finished_miss_window_hits": scene.episode_contact_hits[env_ids], "action_stats": action_stats}
        if env_ids.numel():
            scene.reset(env_ids)
            reset_obs = scene.observations()
            self.obs = obs.clone()
            for key in reset_obs.keys():
                self.obs[key][env_ids] = reset_obs[key][env_ids]
        else:
            self.obs = obs
        return self.obs, components[:, -1], done, extras


def early_start_stats(records, generation):
    def combine(key):
        return torch.cat([x[key] for x in records])

    early = combine("finished_start_frames") <= EARLY_START_LAST
    fresh = combine("finished_generation") == generation
    eligible = early & fresh
    count = int(eligible.sum())
    lengths = combine("finished_lengths")[eligible]
    lower = combine("finished_peak_lower_deg")[eligible]
    reward = combine("finished_means")[eligible]
    frames = combine("finished_miss_window_steps")[eligible]
    hits = int(combine("finished_miss_window_hits")[eligible].sum())
    total = int(frames.sum())
    means = reward[:, :3].mean(0).tolist() if count else [None] * 3
    contact = hits / total if total else None
    peak = float(lower.mean()) if count else None
    terms = dict(zip(REWARD_NAMES[:4], [*means, contact]))
    criteria = (("r_task", means[0], TASK_GATE), ("mean_lower_hinge_peak_deg", peak, LOWER_GATE_DEG),
                ("r_con", contact, CONTACT_GATE))
    blockers = [name for name, value, minimum in criteria if value is None or value < minimum]
    return {"max_start_frame": EARLY_START_LAST, "finished_episodes": count,
            "prior_generation_early_episodes_excluded": int((early & ~fresh).sum()),
            "eligible_contact_finished_episodes": int((frames > 0).sum()),
            "miss_window_contact_hits": hits, "miss_window_frames": total,
            "mean_episode_length": float(lengths.float().mean()) if count else None, "mean_lower_hinge_peak_deg": peak,
            "component_reward_means": terms, "decay_gate_met": not blockers, "blocking_metrics": blockers}


def cooldown_remaining(iteration, last_decay):
    return max(0, COOLDOWN + 1 - (iteration - last_decay)) if last_decay is not None else 0
