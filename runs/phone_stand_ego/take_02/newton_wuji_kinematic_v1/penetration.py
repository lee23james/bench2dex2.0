"""Signed MJWarp collision depths in mm, aggregated over a policy step."""

import numpy as np
import warp as wp

from isaaclab_newton.physics import NewtonManager

STAND_PARTS = ("base", "arm", "tray", "hook_left", "hook_right")
HAND_GROUPS = ("index_finger", "thumb", "middle_finger", "ring_finger", "pinky", "other")


@wp.kernel
def reduce_contact_depth(
    count: wp.array(dtype=wp.int32),
    world: wp.array(dtype=wp.int32),
    geoms: wp.array(dtype=wp.vec2i),
    distance: wp.array(dtype=wp.float32),
    category: wp.array2d(dtype=wp.int32),
    groups_per_hand: int,
    peak_mm: wp.array4d(dtype=wp.float32),
):
    contact = wp.tid()
    if contact >= count[0] or distance[contact] >= 0.0:
        return
    scene_id = world[contact]
    pair = geoms[contact]
    if scene_id < 0 or scene_id >= category.shape[0] or pair[0] < 0 or pair[1] < 0:
        return
    first = category[scene_id, pair[0]]
    second = category[scene_id, pair[1]]
    hand = wp.max(first, second) - 1
    part = -wp.min(first, second) - 1
    if hand >= 0 and part >= 0:
        wp.atomic_max(peak_mm, scene_id, hand // groups_per_hand, part,
                      hand % groups_per_hand, -1000.0 * distance[contact])


class PenetrationMonitor:
    def __init__(self, num_envs, device):
        solver = NewtonManager._solver
        self.data = solver.mjw_data
        model = NewtonManager.get_model()
        shape_map = solver.mjc_geom_to_newton_shape.numpy()
        if shape_map.shape[0] != num_envs:
            raise ValueError("Unexpected MJWarp world mapping for hand–stand penetration")
        classifications = np.zeros(model.shape_count, dtype=np.int32)
        shape_bodies = model.shape_body.numpy()
        for shape_id, shape in enumerate(model.shape_label):
            body_id = shape_bodies[shape_id]
            body = model.body_label[body_id] if body_id >= 0 else ""
            path = shape if any(marker in shape for marker in ("/left/", "/right/", "/stand/")) else body
            if "/stand/" in path:
                part = path.split("/stand/")[-1].split("/")[0]
                if part in STAND_PARTS:
                    classifications[shape_id] = -1 - STAND_PARTS.index(part)
            for side_id, side in enumerate(("left", "right")):
                if f"/{side}/" in path:
                    finger = next((i for i, name in enumerate(HAND_GROUPS[:-1]) if name in path), len(HAND_GROUPS) - 1)
                    classifications[shape_id] = 1 + side_id * len(HAND_GROUPS) + finger
        categories = np.where(shape_map >= 0, classifications[shape_map.clip(min=0)], 0)
        expected = set(range(-len(STAND_PARTS), 0)) | set(range(1, 2 * len(HAND_GROUPS) + 1))
        if any(not expected.issubset(set(row)) for row in categories):
            raise ValueError(f"Incomplete Newton geometry mapping: {np.unique(categories[0])}; "
                             f"example labels: {model.shape_label[:4]}")
        self.category = wp.array(categories, dtype=wp.int32, device=device)
        self.peak = wp.zeros((num_envs, 2, len(STAND_PARTS), len(HAND_GROUPS)), dtype=wp.float32, device=device)
        self.tensor = wp.to_torch(self.peak)

    def sample(self):
        contact = self.data.contact
        wp.launch(reduce_contact_depth, dim=self.data.naconmax,
                  inputs=[self.data.nacon, contact.worldid, contact.geom, contact.dist,
                          self.category, len(HAND_GROUPS), self.peak], device=self.peak.device)
