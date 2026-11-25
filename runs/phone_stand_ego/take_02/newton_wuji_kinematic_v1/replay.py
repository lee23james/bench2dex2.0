"""Replay frozen TopoRetarget motion on two Wuji Hand 2s with Isaac Lab and Newton."""

import argparse
from functools import partial
import hashlib
import importlib.metadata
import json
from pathlib import Path

import cv2
import imageio.v2 as imageio
import isaaclab
import numpy as np
import torch

import isaaclab.sim as sim_utils
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.app import launch_simulation
from isaaclab.assets import ArticulationCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sensors import CameraCfg, ContactSensorCfg
from isaaclab.utils import configclass, instantiate
from isaaclab_newton.physics import MJWarpSolverCfg, NewtonCfg, NewtonManager
from isaaclab_newton.renderers import NewtonWarpRendererCfg
from isaaclab_newton.sim.schemas import MujocoRigidBodyCfg, NewtonArticulationCfg
from pxr import Sdf, Usd, UsdGeom, UsdPhysics

TAKE = Path(__file__).resolve().parent.parent
RETARGET = TAKE / "retarget_2x4_v1"
TRAJECTORY = RETARGET / "topo/wilor/trajectory.npz"
REFERENCE = TAKE / "isaac_supermimic_s0/reference.npz"
ASSETS = TAKE / "newton_two_finger_v1/results/wuji_corrected_replay"
ASSET_PATHS = {name: ASSETS / f"{name}_newton.usda" for name in ("left", "right", "stand")}
SIDES = ("left", "right")
HINGES = ("lower_hinge", "upper_hinge")
TIPS = ("thumb", "index_finger", "middle_finger", "ring_finger", "pinky")
WIDTH, HEIGHT = 768, 576
VIEWS = {
    "overview": ((.51, -.47, .43), (.12, -.02, .045)),
    "board_edge": ((.46, .14, .43), (.095, .015, .045)),
}
HAND_COLORS = {"left": (.75, .37, .14), "right": (.16, .39, .63)}
STAND_COLORS = {"base": (.06, .30, .15), "arm": (.10, .46, .23), "tray": (.18, .62, .34),
                "hook_left": (.18, .62, .34), "hook_right": (.18, .62, .34)}
CONTACT_TIPS = ("thumb", "index_finger")
PHYSICS_STEPS_PER_FRAME = 4
CONTACT_THRESHOLD_N = .25


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def load_reference(thumb_reference=None):
    manifest = json.loads((RETARGET / "results.json").read_text())
    ref_manifest = json.loads(REFERENCE.with_name("manifest.json").read_text())
    trajectory_sha = sha256(TRAJECTORY)
    reference_sha = sha256(REFERENCE)
    if (trajectory_sha != manifest["results"]["wilor/topo"]["trajectory_sha256"]
            or trajectory_sha != ref_manifest["source_sha256"]
            or reference_sha != ref_manifest["reference_sha256"]):
        raise ValueError("Frozen TopoRetarget input hashes do not agree")
    with np.load(TRAJECTORY) as data, np.load(REFERENCE) as reference:
        frames = data["frame_indices"]
        qpos = data["qpos_kinematic"]
        fps = float(data["fps"])
        order = manifest["qpos_order"]
        if len(order) != len(set(order)) or qpos.shape != (len(frames), 54) or len(order) != 54:
            raise ValueError("Expected 54 unique source joints per frame")
        if (not np.isfinite(qpos).all() or fps <= 0 or not np.isfinite(fps)
                or not np.array_equal(frames, reference["frame_indices"])
                or not np.all(np.diff(frames) == 1)
                or tuple(reference["hand_order"]) != SIDES):
            raise ValueError("Invalid source trajectory or frame alignment")
        columns = {name: i for i, name in enumerate(order)}
        channels = {}
        for side, finger_names in zip(SIDES, reference["finger_joint_names"]):
            wrist_mapping = {
                f"virtual_{kind}{axis}": f"{side}_{source_kind}{i}"
                for kind, source_kind in (("t", "slide"), ("r", "hinge"))
                for i, axis in enumerate("xyz")
            }
            channels[side] = {**wrist_mapping, **{name: name for name in finger_names.tolist()}}
        channels["stand"] = {name: name for name in HINGES}
        mapped = [source for joints in channels.values() for source in joints.values()]
        if sorted(mapped) != sorted(order):
            raise ValueError("Expected a one-to-one mapping of all retarget joints")
        expected_poses = np.concatenate(
            (reference["wrist_pose_world_wxyz"], reference["tray_pose_world_wxyz"][:, None]), axis=1,
        )
        expected_tips = reference["fingertip_pos_world_m"]
        if not np.array_equal(qpos[:, [columns[name] for name in HINGES]], data["stand_reference_rad"]):
            raise ValueError("Retarget hinge positions disagree with the stand reference")
    if thumb_reference is not None:
        with np.load(thumb_reference) as repair:
            other_columns = [i for i, name in enumerate(order) if not name.startswith("r_thumb_")]
            repaired = repair["qpos_kinematic"]
            repaired_tips = repair["fingertip_pos_world_m"]
            if (repair["source_sha256"].item() != trajectory_sha
                    or not np.array_equal(frames, repair["frame_indices"])
                    or repair["qpos_order"].tolist() != order
                    or repaired.shape != qpos.shape or repaired_tips.shape != expected_tips.shape
                    or not np.isfinite(repaired).all() or not np.isfinite(repaired_tips).all()
                    or not np.array_equal(repaired[:, other_columns], qpos[:, other_columns])):
                raise ValueError("Thumb repair must match the source reference and only change its right thumb")
            qpos, expected_tips = repaired, repaired_tips
    return frames, qpos, fps, order, columns, channels, expected_poses, expected_tips, trajectory_sha, reference_sha


def articulation(name, physics=False):
    actuators = {}
    spawn = sim_utils.UsdFileCfg(usd_path=str(ASSET_PATHS[name]), fix_root_link=True)
    if name in SIDES:
        if physics:
            # Match the existing Newton Wuji controller for comparison with the prior replay.
            spawn.rigid_props = MujocoRigidBodyCfg(gravcomp=1.)
            spawn.articulation_props = NewtonArticulationCfg(self_collision_enabled=True)
            actuators = {
                "fingers": ImplicitActuatorCfg(
                    joint_names_expr=[f"{name[0]}_.*"], stiffness=1.3, damping=.055, effort_limit_sim=.6,
                ),
                "wrist_translation": ImplicitActuatorCfg(
                    joint_names_expr=["virtual_t.*"], stiffness=1800., damping=60., effort_limit_sim=55.,
                ),
                "wrist_rotation": ImplicitActuatorCfg(
                    joint_names_expr=["virtual_r.*"], stiffness=22., damping=1.5, effort_limit_sim=6.,
                ),
            }
        else:
            actuators = {"joints": ImplicitActuatorCfg(joint_names_expr=[".*"], stiffness=0., damping=0.)}
    return ArticulationCfg(
        prim_path=f"{{ENV_REGEX_NS}}/{name}",
        spawn=spawn, actuators=actuators,
    )


def stand_render_asset(path):
    """Keep visible CAD shells when Newton hides colliders on bodies with visual meshes."""
    source = Usd.Stage.Open(str(ASSET_PATHS["stand"]))
    layer = source.Flatten()
    stage = Usd.Stage.Open(layer)
    for body in stage.GetDefaultPrim().GetChildren():
        if not body.HasAPI(UsdPhysics.RigidBodyAPI):
            continue
        for mesh in body.GetChildren():
            if not mesh.IsA(UsdGeom.Mesh) or not mesh.HasAPI(UsdPhysics.CollisionAPI):
                continue
            imageable = UsdGeom.Imageable(mesh)
            if imageable.ComputeVisibility() == UsdGeom.Tokens.invisible:
                continue
            if imageable.ComputePurpose() not in (UsdGeom.Tokens.default_, UsdGeom.Tokens.proxy):
                continue
            visual_path = body.GetPath().AppendChild(f"{mesh.GetName()}_render")
            Sdf.CopySpec(layer, mesh.GetPath(), layer, visual_path)
            visual = stage.GetPrimAtPath(visual_path)
            visual.SetMetadata("apiSchemas", Sdf.TokenListOp.CreateExplicit([
                schema for schema in mesh.GetAppliedSchemas() if not schema.endswith("CollisionAPI")
            ]))
    layer.Export(str(path))


def camera(name):
    return CameraCfg(
        prim_path=f"{{ENV_REGEX_NS}}/{name}",
        width=WIDTH, height=HEIGHT, data_types=["rgb"],
        spawn=sim_utils.PinholeCameraCfg(focal_length=24., clipping_range=(.02, 2.)),
        renderer_cfg=NewtonWarpRendererCfg(use_cuda_graph=False, enable_textures=False),
    )


@configclass
class ReplaySceneCfg(InteractiveSceneCfg):
    left = articulation("left")
    right = articulation("right")
    stand = articulation("stand")
    overview = camera("overview")
    board_edge = camera("board_edge")


def physics_scene(scene_cfg):
    for side in SIDES:
        setattr(scene_cfg, side, articulation(side, physics=True))
    for finger in CONTACT_TIPS:
        setattr(scene_cfg, finger, ContactSensorCfg(
            prim_path=f"{{ENV_REGEX_NS}}/right/r_{finger}_tip_sensor_frame",
            filter_prim_paths_expr=["{ENV_REGEX_NS}/stand/tray"],
        ))
    stage = Usd.Stage.Open(str(ASSET_PATHS["stand"]))
    for name in HINGES:
        joint = stage.GetDefaultPrim().GetChild(name)
        if joint.HasAPI(UsdPhysics.DriveAPI, "angular"):
            raise RuntimeError(f"The stand hinge {name} must be passive")


def set_colors(scene, tensor, device):
    env_id = torch.zeros(1, dtype=torch.int32, device=device)
    for side, color in HAND_COLORS.items():
        hand = scene[side]
        names = tuple(hand.body_names)
        write_color = NewtonManager.create_visual_shape_color_writer(hand, names)
        write_color(tensor([[color] * len(names)]), env_id)
    stand = scene["stand"]
    write_color = NewtonManager.create_visual_shape_color_writer(stand, tuple(STAND_COLORS))
    write_color(tensor([list(STAND_COLORS.values())]), env_id)


def annotate(rgb, view, frame, phase_time, hinge_deg, reference_hinge_deg=None):
    image = rgb.copy()
    mode = "Newton FK" if reference_hinge_deg is None else "Newton physics"
    title = f"{mode} | {view.replace('_', ' ').capitalize()} | TopoRetarget"
    label = f"Frame {frame:03d}  +{phase_time:05.2f} s  Lower {hinge_deg[0]:.1f} / Upper {hinge_deg[1]:.1f} deg"
    if reference_hinge_deg is not None:
        label += f"  |  Ref {reference_hinge_deg[0]:.1f} / {reference_hinge_deg[1]:.1f}"
    cv2.rectangle(image, (0, 0), (WIDTH, 43), (32, 40, 49), -1)
    cv2.rectangle(image, (0, HEIGHT - 38), (WIDTH, HEIGHT), (32, 40, 49), -1)
    for text, y in ((title, 28), (label, HEIGHT - 13)):
        cv2.putText(image, text, (16, y), cv2.FONT_HERSHEY_SIMPLEX, .63, (250, 251, 253), 1, cv2.LINE_AA)
    return image


def pose_errors(actual, expected):
    xyz_error = np.linalg.norm(actual[..., :3] - expected[..., :3], axis=-1)
    actual_quat = actual[..., 3:].astype(np.float64)
    expected_quat = expected[..., 3:].astype(np.float64)
    actual_quat /= np.linalg.norm(actual_quat, axis=-1, keepdims=True)
    expected_quat /= np.linalg.norm(expected_quat, axis=-1, keepdims=True)
    cosine_half_angle = np.abs(np.sum(actual_quat * expected_quat, axis=-1))
    angle_deg = np.rad2deg(2 * np.arccos(np.clip(cosine_half_angle, 0., 1.)))
    return xyz_error, angle_deg


def replay(args, sim_cfg, scene_cfg, reference):
    frames, qpos, fps, order, columns, channels, expected_poses, expected_tips, trajectory_sha, reference_sha = reference
    sim = sim_utils.SimulationContext(sim_cfg)
    scene = instantiate(scene_cfg)
    sim.reset()
    tensor = partial(torch.as_tensor, device=args.device, dtype=torch.float32)
    set_colors(scene, tensor, args.device)
    streams = []
    for name, joints in channels.items():
        asset = scene[name]
        if not asset.is_fixed_base or set(asset.joint_names) != set(joints):
            raise RuntimeError(f"Unexpected {name} articulation joints: {asset.joint_names}")
        source_columns = [columns[joints[joint_name]] for joint_name in asset.joint_names]
        pose_body = f"{name[0]}_mount" if name in SIDES else "tray"
        streams.append((asset, source_columns, asset.body_names.index(pose_body)))
    for name, (eye, target) in VIEWS.items():
        scene[name].set_world_poses_from_view(tensor([eye]), tensor([target]))
    tip_indices = [[scene[side].body_names.index(f"{side[0]}_{finger}_tip") for finger in TIPS] for side in SIDES]
    input_qpos = tensor(qpos)
    readback = torch.empty_like(input_qpos)
    poses = torch.empty((len(frames), 3, 7), device=args.device)
    tips = torch.empty((len(frames), 2, len(TIPS), 3), device=args.device)
    zero_velocity = [torch.zeros((1, len(ids)), device=args.device) for _, ids, _ in streams]
    hinge_columns = [columns[name] for name in HINGES]
    hinges_deg = np.rad2deg(qpos[:, hinge_columns])
    dynamics = args.mode == "physics"
    if dynamics:
        stand = scene["stand"]
        hinge_ids = [stand.joint_names.index(name) for name in HINGES]
        if torch.any(stand.data.joint_stiffness.torch) or torch.any(stand.data.joint_damping.torch):
            raise RuntimeError("The imported stand has active drive gains")
        friction = stand.data.joint_friction_coeff.torch[0, hinge_ids].tolist()
        damping = stand.data.joint_viscous_friction_coeff.torch[0, hinge_ids].tolist()
        forces = torch.empty((len(frames), PHYSICS_STEPS_PER_FRAME, len(CONTACT_TIPS), 3), device=args.device)
        for (asset, ids, _), velocity in zip(streams, zero_velocity):
            asset.write_joint_state_to_sim_index(position=input_qpos[0:1, ids], velocity=velocity)
        sim.forward()

    start_steps = sim.get_physics_step_count()
    output_video = args.output / "replay.mp4"
    with imageio.get_writer(output_video, fps=fps, codec="libx264", quality=8, macro_block_size=16) as video:
        for index, frame in enumerate(frames):
            if dynamics:
                for asset, ids, _ in streams[:len(SIDES)]:
                    asset.actuators.target_command.set_position_index(value=input_qpos[index:index+1, ids])
                for step in range(PHYSICS_STEPS_PER_FRAME):
                    scene.write_data_to_sim()
                    sim.step(render=False)
                    scene.update(sim_cfg.dt)
                    for i, finger in enumerate(CONTACT_TIPS):
                        forces[index, step, i] = scene[finger].data.normal_force_matrix_w.torch[0, 0, 0]
            else:
                for (asset, ids, _), velocity in zip(streams, zero_velocity):
                    asset.write_joint_state_to_sim_index(position=input_qpos[index:index+1, ids], velocity=velocity)
                sim.forward()
            for i, (asset, ids, body) in enumerate(streams):
                readback[index, ids] = asset.data.joint_pos.torch[0]
                pose = asset.data.body_link_pose_w.torch[0, body]
                # Isaac Lab 3.0 Newton returns xyzw. The frozen reference stores wxyz.
                poses[index, i] = pose[[0, 1, 2, 6, 3, 4, 5]]
            for i, (side, indices) in enumerate(zip(SIDES, tip_indices)):
                tips[index, i] = scene[side].data.body_link_pos_w.torch[0, indices]

            sim.render()
            views = []
            actual_hinges_deg = (torch.rad2deg(readback[index, hinge_columns]).cpu().numpy()
                                 if dynamics else hinges_deg[index])
            for view in VIEWS:
                sensor = scene[view]
                sensor.update(0. if dynamics else 1. / fps, force_recompute=True)
                rgb = sensor.data.output["rgb"].torch[0, :, :, :3].cpu().numpy()
                views.append(annotate(rgb, view, frame, index / fps, actual_hinges_deg,
                                      hinges_deg[index] if dynamics else None))
            panel = np.concatenate(views, axis=1)
            video.append_data(panel)
            if frame in (145, 178):
                imageio.imwrite(args.output / f"frame_{frame:04d}.png", panel)

    actual_qpos = readback.cpu().numpy()
    actual_poses = poses.cpu().numpy()
    actual_tips = tips.cpu().numpy()
    physics_steps = sim.get_physics_step_count() - start_steps
    expected_physics_steps = len(frames) * PHYSICS_STEPS_PER_FRAME if dynamics else 0
    if physics_steps != expected_physics_steps:
        raise RuntimeError(f"Expected {expected_physics_steps} Newton physics steps, got {physics_steps}")
    if not all(np.isfinite(value).all() for value in (actual_qpos, actual_poses, actual_tips)):
        raise RuntimeError("Newton pose or joint readback contains non-finite data")
    np.testing.assert_allclose(np.linalg.norm(actual_poses[..., 3:], axis=-1), 1., atol=1e-5)
    xyz_error, angle_error = pose_errors(actual_poses, expected_poses)
    tip_error_mm = 1000. * np.linalg.norm(actual_tips - expected_tips, axis=-1)
    if not dynamics:
        np.testing.assert_array_equal(actual_qpos, qpos.astype(np.float32))
        if xyz_error.max() > .0001 or angle_error.max() > .01 or tip_error_mm.max() > .1:
            raise RuntimeError("Newton FK does not match the frozen reference")
    actual_hinge_deg = np.rad2deg(actual_qpos[:, hinge_columns])
    report = {
        "isaac_lab": Path(isaaclab.__file__).resolve().parents[3].joinpath("VERSION").read_text().strip(),
        "newton": importlib.metadata.version("newton"),
        "mode": args.mode,
        "physics_backend": "Newton MJWarp" if dynamics else "Newton MJWarp (FK only)",
        "renderer": "Newton Warp",
        "physics_steps": physics_steps,
        "device": args.device,
        "source": str(TRAJECTORY),
        "source_sha256": trajectory_sha,
        "pose_reference_sha256": reference_sha,
        "thumb_reference_sha256": sha256(args.thumb_reference) if args.thumb_reference else None,
        "assets": {name: {"path": str(path), "sha256": sha256(path)} for name, path in ASSET_PATHS.items()},
        "stand_render_asset": {
            "path": scene_cfg.stand.spawn.usd_path,
            "sha256": sha256(Path(scene_cfg.stand.spawn.usd_path)),
        },
        "frames": len(frames),
        "source_span": [int(frames[0]), int(frames[-1])],
        "fps": fps,
        "replayed_joint_count": len(order),
        "joint_mapping": channels,
        "joint_readback_matches_float32_input": bool(np.array_equal(actual_qpos, qpos.astype(np.float32))),
        "final_hinge_deg": actual_hinge_deg[-1].tolist(),
        ("pose_tracking_error" if dynamics else "fk_comparison"): {
            name: {"position_max_mm": float(xyz_error[:, i].max() * 1000.),
                   "rotation_max_deg": float(angle_error[:, i].max())}
            for i, name in enumerate((*SIDES, "tray"))
        },
        "fingertip_comparison_mm": {
            side: {finger: float(tip_error_mm[:, i, j].max()) for j, finger in enumerate(TIPS)}
            for i, side in enumerate(SIDES)
        },
    }
    extra_data = {}
    if dynamics:
        force_w = forces.cpu().numpy()
        if not np.isfinite(force_w).all():
            raise RuntimeError("Newton contact readback contains non-finite data")
        force_norm = np.linalg.norm(force_w, axis=-1)
        touching = force_norm >= CONTACT_THRESHOLD_N
        window = (frames >= 137) & (frames <= 185)
        report["dynamics"] = {
            "initialization": "first retarget frame, zero velocities",
            "control": "52 hand joint position targets, held for 4 physics ticks each",
            "stand": "fixed base, two passive hinges, no tabletop collider",
            "hinge_dry_friction_nm": friction,
            "hinge_viscous_friction_nm_s_per_rad": damping,
            "physics_hz": 1. / sim_cfg.dt,
            "solver_substeps_per_tick": sim_cfg.physics.num_substeps,
            "reference_final_hinge_deg": hinges_deg[-1].tolist(),
            "peak_hinge_deg": actual_hinge_deg.max(axis=0).tolist(),
            "hinge_mae_deg": np.abs(actual_hinge_deg - hinges_deg).mean(axis=0).tolist(),
            "right_thumb_and_index_normal_force_peak_n": force_norm.max(axis=(0, 1)).tolist(),
            "contact_threshold_n": CONTACT_THRESHOLD_N,
            "right_thumb_and_index_contact_ticks": touching.sum(axis=(0, 1)).tolist(),
            "right_both_tips_contact_ticks": int(touching.all(axis=-1).sum()),
            "right_both_tips_contact_ticks_during_source_137_185": int(touching[window].all(axis=-1).sum()),
        }
        extra_data = {
            "qpos_reference": qpos,
            "right_tray_contact_tip_order": np.asarray(CONTACT_TIPS),
            "right_tip_tray_normal_force_world_n": force_w,
        }
    np.savez_compressed(
        args.output / "replay.npz", frame_indices=frames, fps=fps, qpos_order=np.asarray(order),
        qpos_newton=actual_qpos, wrist_pose_world_wxyz=actual_poses[:, :2],
        hand_order=np.asarray(SIDES), tray_pose_world_wxyz=actual_poses[:, 2],
        fingertip_order=np.asarray(TIPS), fingertip_pos_world_m=actual_tips,
        **extra_data,
    )
    (args.output / "verification.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report["dynamics"] if dynamics else report["fk_comparison"], indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="New output directory")
    parser.add_argument("--device", default="cuda:0", help="CUDA device for Newton and Warp rendering")
    parser.add_argument("--mode", choices=("kinematic", "physics"), default="kinematic")
    parser.add_argument("--thumb-reference", type=Path)
    args = parser.parse_args()
    args.output = args.output.resolve()
    reference = load_reference(args.thumb_reference)
    scene_cfg = ReplaySceneCfg(num_envs=1, env_spacing=1., replicate_physics=True)
    dynamics = args.mode == "physics"
    if dynamics:
        physics_scene(scene_cfg)
        solver = MJWarpSolverCfg(
            integrator="implicitfast", cone="elliptic", njmax=1000, nconmax=350,
            enable_multiccd=True, ccd_iterations=50,
        )
    else:
        solver = MJWarpSolverCfg()
    sim_cfg = sim_utils.SimulationCfg(
        dt=1. / (reference[2] * (PHYSICS_STEPS_PER_FRAME if dynamics else 1)),
        device=args.device, create_stage_in_memory=True,
        physics=NewtonCfg(solver_cfg=solver, num_substeps=2 if dynamics else 1, use_cuda_graph=False),
    )
    args.output.mkdir(parents=True, exist_ok=False)
    stand_path = args.output / "stand_render.usda"
    stand_render_asset(stand_path)
    scene_cfg.stand.spawn.usd_path = str(stand_path)
    with launch_simulation(sim_cfg, {"device": args.device, "headless": True, "visualizer": "none"}):
        replay(args, sim_cfg, scene_cfg, reference)


if __name__ == "__main__":
    main()
