"""Headless MuJoCo checks of passive joint response, contact and rest poses."""
import json
import math
import os
from pathlib import Path
os.environ.setdefault("MUJOCO_GL", "egl")
import mujoco
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent
out = ROOT / "generated"
model = mujoco.MjModel.from_xml_path(str(out / "phone_stand.xml"))
report = {"engine": mujoco.__version__, "dt": float(model.opt.timestep),
          "robot_contact_execution": "not tested",
          "mass_and_friction": "estimated, not experimentally calibrated",
          "poses": {}, "torque_tests": []}
design = json.loads((ROOT / "design.json").read_text())
joint_ids = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
             for name in ["lower_hinge", "upper_hinge"]]
q_indices = [int(model.jnt_qposadr[j]) for j in joint_ids]
v_indices = [int(model.jnt_dofadr[j]) for j in joint_ids]
model.vis.global_.offwidth = 1000
model.vis.global_.offheight = 700
try:
    renderer = mujoco.Renderer(model, height=700, width=1000)
    renderer_error = None
except Exception as error:
    renderer = None
    renderer_error = type(error).__name__
report["rendering_error"] = renderer_error

for name in design["poses_deg"]:
    data = mujoco.MjData(model)
    key = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_KEY, name)
    mujoco.mj_resetDataKeyframe(model, data, key)
    mujoco.mj_forward(model, data)
    q0 = data.qpos[q_indices].copy()
    root0 = data.qpos[:3].copy()
    min_clearance = 1
    max_angle_error = np.zeros(2)
    max_root_drift = 0
    for step in range(600):
        mujoco.mj_step(model, data)
        max_angle_error = np.maximum(max_angle_error, np.abs(data.qpos[q_indices] - q0))
        max_root_drift = max(max_root_drift, float(np.linalg.norm(data.qpos[:2] - root0[:2])))
        for c in data.contact:
            min_clearance = min(min_clearance, float(c.dist))
    report["poses"][name] = {
        "duration_s": float(data.time),
        "initial_joint_deg": np.degrees(q0).tolist(),
        "final_joint_deg": np.degrees(data.qpos[q_indices]).tolist(),
        "peak_joint_drift_deg": np.degrees(max_angle_error).tolist(),
        "peak_base_planar_drift_m": max_root_drift,
        "base_tilt_deg": math.degrees(2 * math.acos(min(1, abs(float(data.qpos[3]))))),
        "minimum_contact_distance_m": min_clearance,
        "finite": bool(np.all(np.isfinite(data.qpos))),
    }
    if renderer is not None:
        camera = mujoco.MjvCamera()
        camera.lookat[:] = [.09, 0, .12]
        camera.distance = .46
        camera.azimuth = 125
        camera.elevation = -18
        renderer.update_scene(data, camera)
        Image.fromarray(renderer.render()).save(out / f"preview_{name}.png")

# Fix only the free base for these diagnostic pulse tests, so a hand-like torque
# tests joint mobility without confusing it with the free object's balance.
for position, joint in enumerate(["lower_hinge", "upper_hinge"]):
    fixed_xml = (out / "phone_stand.xml").read_text().replace(
        '<freejoint name="root" />', '')
    start = fixed_xml.find("<keyframe>")
    fixed_xml = fixed_xml[:start] + "</mujoco>"
    fixed = mujoco.MjModel.from_xml_string(fixed_xml, assets={
        "meshes/" + p.name: p.read_bytes() for p in (out / "meshes").glob("*.stl")})
    data = mujoco.MjData(fixed)
    data.qpos[:] = np.radians([-60, 110])
    mujoco.mj_forward(fixed, data)
    initial = float(data.qpos[position])
    effort = float(design["joint_physics"]["lower_friction_nm" if position == 0
                   else "upper_friction_nm"]) * 1.8 + .05
    if position == 0:
        effort = -effort
    for i in range(125):
        data.qfrc_applied[:] = 0
        if i < 75:
            data.qfrc_applied[position] = effort
        mujoco.mj_step(fixed, data)
    motion = math.degrees(float(data.qpos[position]) - initial)
    report["torque_tests"].append({"joint": joint, "base": "fixed diagnostic",
                                  "pulse_torque_nm": effort,
                                  "duration_s": .15, "motion_deg": motion})
# Geometric diagnostics along the two intended stages. These poses are not
# robot execution, and parent-child contact exclusions still apply.
path = [(alpha, 0) for alpha in np.linspace(0, 60, 31)]
path += [(60, upper) for upper in np.linspace(0, 110, 56)]
penetrations = []
for alpha, upper in path:
    data = mujoco.MjData(model)
    data.qpos[:] = [0, 0, .0005, 1, 0, 0, 0,
                    -math.radians(alpha), math.radians(upper)]
    mujoco.mj_forward(model, data)
    for contact in data.contact:
        if contact.dist < -.0005:
            penetrations.append({"alpha_deg": float(alpha), "upper_deg": float(upper),
                                 "depth_m": float(-contact.dist)})
report["task_path_collision_check"] = {
    "sampled_poses": len(path),
    "penetrations_over_0_5mm": penetrations,
    "contact_policy": "MuJoCo default excludes adjacent parent-child body contacts",
}
if renderer is not None:
    renderer.close()
report["acceptance"] = {
    "finite": all(p["finite"] for p in report["poses"].values()),
    "static_poses_hold_under_estimated_parameters": all(
        max(p["peak_joint_drift_deg"]) < 5 and p["base_tilt_deg"] < 5
        for p in report["poses"].values()),
    "both_joints_move_under_torque": all(abs(t["motion_deg"]) > 1
                                       for t in report["torque_tests"]),
}
(out / "physics_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2))
print(json.dumps(report, ensure_ascii=False, indent=2))
