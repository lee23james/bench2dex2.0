"""Wuji Teacher v4 with a frozen reference and a fixed finite fixture."""

import json
from pathlib import Path
from unittest.mock import patch

import isaaclab.sim as sim_utils
from isaaclab.assets import AssetBaseCfg
from isaaclab_newton.physics import NewtonManager
import numpy as np
import torch
import warp as wp
from newton import ModelFlags

from eval_step0_scene import EvaluationScene, LOWER_HINGE_FRICTION_NM, substream
import mvp2_env
from mvp2_env import PARAMETERS
from mvp2_v2_env import FIRST, LAST
from mvp2_v3_env import TeacherSceneV3
from penetration import HAND_GROUPS, STAND_PARTS, PenetrationMonitor
import policy_v0
from reference_v2 import read_v2
from replay import sha256

RUN = Path(__file__).resolve().parent / "results"
OUT = RUN / "mvp2_teacher_v4"
REF = RUN / "reference_v3"
AUDIT = RUN / "reference_v3_audit"
FIXTURE = OUT / "fixture_config.json"
FIXTURE_NAMES = ("pedestal", "tabletop")
PARTS = (*STAND_PARTS, *FIXTURE_NAMES)
NCONMAX = 512
W_PEN = .08
FRICTION_RANGE = (.70, 1.30)
KP_RANGE = (.75, 1.50)
KD_RANGE = (.30, 3.)
HINGE_DAMPING_RANGE = (.50, 2.)
ENCODER_BIAS_RANGE = (-.01, .01)


def write_once(path, content):
    if path.exists():
        if path.read_bytes() != content:
            raise ValueError(f"Frozen artifact differs at {path}")
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content)


def prepare():
    src = AUDIT / "reference_ring_only.npz"
    metadata = json.loads((AUDIT / "ring_repair.json").read_text())
    digest = sha256(src)
    if digest != metadata["candidate_sha256"] or metadata["worst_after_signed_mm"] < .5:
        raise ValueError("The audited ring-only reference failed its provenance or clearance check")
    write_once(REF / "reference.npz", src.read_bytes())
    provenance = {
        "reference_sha256": digest, "source": "results/reference_v3_audit/reference_ring_only.npz",
        "source_v2_sha256": metadata["source_sha256"], "active_frames_inclusive": [FIRST, LAST],
        "only_modified_joints": metadata["ring_joint_order"],
        "minimum_ring_hook_signed_mm": metadata["worst_after_signed_mm"],
        "speed_peak_within_source": True, "other_joint_coordinates_bitwise_unchanged": True,
    }
    write_once(REF / "provenance.json", (json.dumps(provenance, indent=2) + "\n").encode())
    desk = json.loads((AUDIT / "tabletop_config.json").read_text())
    config = {
        "frame": "stand_base_frame", "base_origin_is_env_origin": True,
        "base_bottom_footprint_xy_m": [[0., .11], [-.035, .035]],
        "fixtures": {
            "pedestal": {"size_m": [.100, .060, .060], "center_m": [.055, 0., -.030],
                         "material": {"static_friction": .6, "dynamic_friction": .6},
                         "inset_each_x_y_edge_m": .005},
            "tabletop": {"size_m": desk["size_xyz_m"], "center_m": [*desk["center_xy_m"], -.090],
                         "material": {"static_friction": .6, "dynamic_friction": .6}},
        },
        "interfaces_z_m": {"stand_base_bottom": 0., "pedestal_top": 0.,
                           "pedestal_bottom": -.060, "tabletop_top": -.060},
        "filter": "per-world static colliders, outside the stand/base brace sensor filter",
        "notes": "Pedestal and tabletop modeled as rigid immovable fixture geometry. Friction is a simulation setting.",
    }
    write_once(FIXTURE, (json.dumps(config, indent=2) + "\n").encode())


def read_v3():
    base = read_v2()
    path = REF / "reference.npz"
    provenance = json.loads((REF / "provenance.json").read_text())
    if sha256(path) != provenance["reference_sha256"]:
        raise ValueError("Frozen reference_v3 digest mismatch")
    with np.load(path, allow_pickle=False) as data:
        assert np.array_equal(data["frame_indices"], base[0]) and data["qpos_order"].tolist() == base[3]
        qpos, tips = data["qpos_kinematic"], data["fingertip_pos_world_m"]
    keep = [i for i, name in enumerate(base[3]) if not name.startswith("r_ring_finger_")]
    np.testing.assert_array_equal(qpos[:, keep], base[1][:, keep])
    return (base[0], qpos, *base[2:7], tips, *base[8:9], provenance["reference_sha256"])


def reference_metadata(scene):
    return {"reference_path": "results/reference_v3/reference.npz",
            "reference_sha256": sha256(REF / "reference.npz"),
            "fixture_config_sha256": sha256(FIXTURE), "active_frames_inclusive": [FIRST, LAST],
            "contact_windows": scene.window_metadata}


def add_fixtures(scene_cfg, *, visible=False):
    data = json.loads(FIXTURE.read_text())
    for name, spec in data["fixtures"].items():
        color = (.36, .38, .44) if name == "pedestal" else (.61, .56, .47)
        mat = sim_utils.PreviewSurfaceCfg(diffuse_color=color) if visible else None
        spawn = sim_utils.CuboidCfg(size=tuple(spec["size_m"]),
                                   collision_props=sim_utils.CollisionPropertiesCfg(),
                                   physics_material=sim_utils.RigidBodyMaterialCfg(**spec["material"]),
                                   visual_material=mat, visible=visible)
        asset = AssetBaseCfg(prim_path=f"{{ENV_REGEX_NS}}/{name}", spawn=spawn,
                             init_state=AssetBaseCfg.InitialStateCfg(pos=tuple(spec["center_m"])))
        setattr(scene_cfg, name, asset)
    return scene_cfg


def fixture_map():
    solver = NewtonManager._solver
    model = NewtonManager.get_model()
    shape_map = solver.mjc_geom_to_newton_shape.numpy()
    labels = np.asarray(model.shape_label)
    return shape_map, labels[shape_map.clip(min=0)]


def fixture_labels(mapped, name):
    return np.char.find(np.char.add(mapped, "/"), f"/{name}/") >= 0


class FixturePenetration(PenetrationMonitor):
    def __init__(self, worlds, device):
        super().__init__(worlds, device)
        shape, labels = fixture_map()
        categories = self.category.numpy()
        self.fixture_geom_count = {}
        for name in FIXTURE_NAMES:
            matches = fixture_labels(labels, name) & (shape >= 0)
            if not np.all(matches.sum(axis=1) == 1) or np.unique(shape[matches]).size != worlds:
                raise ValueError(f"Expected isolated finite fixture {name} in every Newton world; {labels[0, -8:]}")
            categories[matches] = -1 - PARTS.index(name)
            self.fixture_geom_count[name] = int(matches.sum())
        self.category = wp.array(categories, dtype=wp.int32, device=device)
        self.peak = wp.zeros((worlds, 2, len(PARTS), len(HAND_GROUPS)), dtype=wp.float32, device=device)
        self.tensor = wp.to_torch(self.peak)


def scale_friction(scene, scale, names):
    solver = NewtonManager._solver
    model = NewtonManager.get_model()
    shape_map, labels = fixture_map()
    keep = np.logical_or.reduce([fixture_labels(labels, name) for name in names]) & (shape_map >= 0)
    world, geom = np.nonzero(keep)
    indices = shape_map[keep]
    if len(np.unique(indices)) != len(indices):
        raise ValueError("Friction shape is shared across simulated worlds")
    material = wp.to_torch(model.shape_material_mu)
    native = wp.to_torch(solver.mjw_model.geom_friction)
    nominal = native[world, geom, 0].clone()
    factor = scene.tensor(scale[world])
    material[torch.as_tensor(indices, device=scene.device)] *= factor
    solver.notify_model_changed(ModelFlags.SHAPE_PROPERTIES)
    torch.testing.assert_close(native[world, geom, 0], nominal * factor)


class TeacherSceneV4(TeacherSceneV3):
    def __init__(self, cfg, device, seed, worlds, output, scenario, *, visible=False):
        instantiate = policy_v0.instantiate

        def with_fixtures(scene):
            return instantiate(add_fixtures(scene, visible=visible))

        with patch.object(mvp2_env, "read_v2", read_v3), patch.object(policy_v0, "instantiate", with_fixtures), \
                patch.object(policy_v0, "PenetrationMonitor", FixturePenetration):
            super().__init__(cfg, device, seed, worlds, output, scenario)
        base = self.stand.data.body_link_pose_w.torch[:, self.base_id]
        torch.testing.assert_close(base[:, :3], self.scene.env_origins)
        torch.testing.assert_close(base[:, 3:], self.tensor([0., 0., 0., 1.]).expand(self.n, 4))
        if self.penalty_weight != W_PEN or self.pace_grasp or not self.hold_brace:
            raise RuntimeError("v4 requires the v3 action, hold-brace and penetration settings")
        self.schema.update(version=4, depth_stand_parts=list(PARTS), physics_randomization_parameter_order=[
            *PARAMETERS, *(f"right_encoder_bias_rad/{joint}" for joint in self.right.joint_names)])

    def randomize(self, seed):
        common = np.ones((self.n, 5))
        if self.scenario == "E2":
            EvaluationScene.randomize_physics(self, seed)  # Original Step 0 seeded E2 dynamics.
            keys = ("sliding_friction_scale", "pd_stiffness_scale", "pd_damping_scale")
            common[:, :3] = np.column_stack([self.perturbations[key] for key in keys])
            scale_friction(self, common[:, 0], FIXTURE_NAMES)
        elif self.scenario == "train":
            rng = substream(seed, 28)
            common[:, 0] = rng.uniform(*FRICTION_RANGE, self.n)
            common[:, 1] = np.exp(rng.uniform(*np.log(KP_RANGE), self.n))
            common[:, 2] = np.exp(rng.uniform(*np.log(KD_RANGE), self.n))
            common[:, 3:] = rng.uniform(*HINGE_DAMPING_RANGE, (self.n, 2))
            scale_friction(self, common[:, 0], ("left", "right", "stand", *FIXTURE_NAMES))
            kp, kd = self.tensor(common[:, 1:2]), self.tensor(common[:, 2:3])
            for hand in (self.left, self.right):
                ids = [i for i, name in enumerate(hand.joint_names) if not name.startswith("virtual_")]
                stiff = (hand.data.joint_stiffness.torch[:, ids] * kp).contiguous()
                damp = (hand.data.joint_damping.torch[:, ids] * kd).contiguous()
                hand.write_joint_stiffness_to_sim_index(stiffness=stiff, joint_ids=ids)
                hand.write_joint_damping_to_sim_index(damping=damp, joint_ids=ids)
                torch.testing.assert_close(hand.data.joint_stiffness.torch[:, ids], stiff)
                torch.testing.assert_close(hand.data.joint_damping.torch[:, ids], damp)
            viscous = (self.stand.data.joint_viscous_friction_coeff.torch[:, self.hinges]
                       * self.tensor(common[:, 3:])).contiguous()
            self.stand.write_joint_viscous_friction_coefficient_to_sim_index(
                joint_viscous_friction_coeff=viscous, joint_ids=self.hinges)
            dry = self.stand.data.joint_friction_coeff.torch[:, self.hinges].clone()
            dry[:, 0] = self.tensor(rng.uniform(*LOWER_HINGE_FRICTION_NM, self.n))
            self.stand.write_joint_friction_coefficient_to_sim_index(joint_friction_coeff=dry, joint_ids=self.hinges)
            torch.testing.assert_close(self.stand.data.joint_viscous_friction_coeff.torch[:, self.hinges], viscous)
            torch.testing.assert_close(self.stand.data.joint_friction_coeff.torch[:, self.hinges], dry)
            bias = rng.uniform(*ENCODER_BIAS_RANGE, (self.n, self.right.num_joints))
            bias[:, self.joint_ids["right"]["prismatic"]] = 0.
            self.encoder_bias = self.tensor(bias)
        dry = self.stand.data.joint_friction_coeff.torch[:, self.hinges].clone()
        bias = self.zero.new_zeros((self.n, self.right.num_joints)) if self.encoder_bias is None else self.encoder_bias
        return torch.cat((self.tensor(common), dry, bias), dim=-1)


class FixtureGeometry:
    """Native signed-distance probe in a single compiled v4 environment."""

    def __init__(self, scene, bundle, pose):
        import mujoco
        from reference_v2 import NativeGeometry

        native = NativeGeometry(scene, bundle)
        self.native = native
        self.model, self.data = native.model, native.cpu
        self.mj = mujoco
        native.on_gpu(pose)
        self.data.qpos[:] = native.data.qpos.numpy()[0]
        self.data.mocap_pos[:] = native.data.mocap_pos.numpy()[0]
        self.data.mocap_quat[:] = native.data.mocap_quat.numpy()[0]
        self.binding = np.full(len(bundle[3]), -1, dtype=int)
        joint_names = [mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_JOINT, i)
                       for i in range(self.model.njnt)]
        for (asset, cols), side in zip(native.assets, ("left", "right", "stand")):
            for joint, idx in zip(asset.joint_names, cols):
                matches = [i for i, name in enumerate(joint_names)
                           if name and f"_{side}_" in name and name.endswith(f"_{joint}")]
                if len(matches) != 1:
                    raise ValueError(f"Unexpected native joint mapping for {side} {joint}")
                self.binding[idx] = self.model.jnt_qposadr[matches[0]]
        assert (self.binding >= 0).all()
        np.testing.assert_allclose(self.data.qpos[self.binding], pose, atol=2e-7, rtol=0)
        self.geoms = [np.flatnonzero(native.categories > len(HAND_GROUPS)),
                      np.flatnonzero((native.categories > 0) & (native.categories <= len(HAND_GROUPS)))]
        assert all(len(i) == 27 for i in self.geoms)
        self.names = [[mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_GEOM, int(i)) for i in ids]
                      for ids in self.geoms]
        self.boxes = [int(native.ids(-1 - PARTS.index(name)).item()) for name in FIXTURE_NAMES]
        body_names = [mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_BODY, i) for i in range(self.model.nbody)]
        self.mounts = [next(i for i, body in enumerate(body_names) if body.endswith(suffix))
                       for suffix in ("_right_r_mount", "_left_l_mount")]
        self.mj.mj_kinematics(self.model, self.data)
        expected = json.loads(FIXTURE.read_text())["fixtures"]
        for i, name in zip(self.boxes, FIXTURE_NAMES):
            if self.model.geom_type[i] != mujoco.mjtGeom.mjGEOM_BOX:
                raise RuntimeError(f"Fixture {name} is not a native finite box")
            np.testing.assert_allclose(self.model.geom_size[i] * 2, expected[name]["size_m"], atol=1e-7)
            np.testing.assert_allclose(self.data.geom_xpos[i], expected[name]["center_m"], atol=1e-7)

    def signed_mm(self, qpos, *, side=0, mount_pose=None):
        self.data.qpos[self.binding] = qpos
        self.mj.mj_kinematics(self.model, self.data)
        if mount_pose is not None:
            from scipy.spatial.transform import Rotation
            ids, mount = self.geoms[side], self.mounts[side]
            rotation = Rotation.from_quat(mount_pose[3:]).as_matrix()
            reposition = rotation @ self.data.xmat[mount].reshape(3, 3).T
            translation = mount_pose[:3] - reposition @ self.data.xpos[mount]
            self.data.geom_xpos[ids] = self.data.geom_xpos[ids] @ reposition.T + translation
            self.data.geom_xmat[ids] = (reposition @ self.data.geom_xmat[ids].reshape(-1, 3, 3)).reshape(-1, 9)
        return 1000. * np.array([[self.mj.mj_geomDistance(self.model, self.data, int(box), int(hand), .8, None)
                                  for hand in self.geoms[side]] for box in self.boxes])
