"""Load the generated USD into the installed Isaac Lab and measure passive motion."""
import argparse
import json
import math
import sys
from pathlib import Path
from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
launcher = AppLauncher(args)
app = launcher.app

import torch
from isaaclab.sim import SimulationContext, SimulationCfg, UsdFileCfg, GroundPlaneCfg
from isaaclab.assets import Articulation, ArticulationCfg

root = Path(__file__).resolve().parent
design = json.loads((root / "design.json").read_text())
sim = SimulationContext(SimulationCfg(dt=1 / 120))
GroundPlaneCfg().func("/World/Ground", GroundPlaneCfg())
cfg = ArticulationCfg(
    prim_path="/World/Stand",
    spawn=UsdFileCfg(usd_path=str(root / "generated/phone_stand_open.usda")),
    init_state=ArticulationCfg.InitialStateCfg(
        pos=(0, 0, .001),
        joint_pos={"lower_hinge": -math.pi / 3, "upper_hinge": math.radians(110)}),
    actuators={},
)
stand = Articulation(cfg)
sim.reset()
from configure_isaac import configure_passive_friction
configure_passive_friction(stand, design)
report = {"engine": "Isaac Sim 5.1 / Isaac Lab 2.3.2 PhysX",
          "joint_names": stand.joint_names, "poses": {},
          "passive_friction": "runtime effort properties from design.json",
          "robot_contact_execution": "not tested"}
for name, angles in design["poses_deg"].items():
    state = stand.data.default_root_state.clone()
    stand.write_root_state_to_sim(state)
    positions = stand.data.default_joint_pos.clone()
    positions[:, stand.joint_names.index("lower_hinge")] = -math.radians(angles[0])
    positions[:, stand.joint_names.index("upper_hinge")] = math.radians(angles[1])
    stand.write_joint_state_to_sim(positions, torch.zeros_like(positions))
    stand.reset()
    peak = torch.zeros_like(positions)
    for _ in range(144):
        sim.step()
        stand.update(sim.get_physics_dt())
        peak = torch.maximum(peak, torch.abs(stand.data.joint_pos - positions))
    report["poses"][name] = {
        "initial_joint_deg": (positions[0] * 180 / math.pi).cpu().tolist(),
        "final_joint_deg": (stand.data.joint_pos[0] * 180 / math.pi).cpu().tolist(),
        "peak_joint_drift_deg": (peak[0] * 180 / math.pi).cpu().tolist(),
        "base_position_m": stand.data.root_pos_w[0].cpu().tolist(),
        "finite": bool(torch.isfinite(stand.data.joint_pos).all()),
    }
(root / "generated/isaac_report.json").write_text(json.dumps(report, indent=2))
print("PHONE_STAND_RESULT", json.dumps(report))
sys.stdout.flush()
# This isolated validator has no live workflow to preserve.
app.close(wait_for_replicator=False, skip_cleanup=True)
