"""Record tabletop PhysX states at 120 Hz and external torque on isolated copies."""
import json
import math
from pathlib import Path
from isaaclab.app import AppLauncher

app = AppLauncher(headless=True).app
import omni.usd
import torch
from isaaclab.sim import SimulationCfg, SimulationContext, UsdFileCfg, ArticulationRootPropertiesCfg
from isaaclab.assets import Articulation, ArticulationCfg

out = Path(__file__).resolve().parent
gen = out.parent / "generated"
real = json.loads((out/"real_release.json").read_text())["samples"][0]
stage = omni.usd.get_context().get_stage()
stage.GetRootLayer().subLayerPaths.append(str(gen/"phone_stand_tabletop.usda"))
sim = SimulationContext(SimulationCfg(dt=1/120, physics_prim_path="/World/PhysicsScene"))
init = ArticulationCfg.InitialStateCfg(pos=(0,0,.0005),joint_pos={".*":0.0})
free = Articulation(ArticulationCfg(prim_path="/World/PhoneStand",spawn=None,init_state=init,actuators={}))
fixed = Articulation(ArticulationCfg(prim_path="/World/TestFixture",
    spawn=UsdFileCfg(usd_path=str(gen/"phone_stand.usda"),
                     articulation_props=ArticulationRootPropertiesCfg(fix_root_link=True)),
    init_state=ArticulationCfg.InitialStateCfg(pos=(0,.18,.0005)), actuators={}))
sim.reset()
assert not free.is_fixed_base and fixed.is_fixed_base
joints = ["lower_hinge","upper_hinge","hook_left_hinge","hook_right_hinge"]
report = {"engine":"Isaac Sim 5.1 PhysX","dt_s":1/120,"joint_order":joints,"clips":{}}
for case, initial, driven in [
    ("reset",[0,0,0,0],None), ("lower_push",[0,0,0,0],0),
    ("upper_push",[60,0,0,0],1),
    ("release",[real["lower_deg"],real["upper_deg"],90,90],None)
]:
    stand = free if driven is None else fixed
    ids = [stand.joint_names.index(j) for j in joints]
    positions = torch.zeros_like(stand.data.default_joint_pos)
    positions[:,ids] = torch.deg2rad(torch.tensor([initial],device=stand.device,dtype=torch.float32))
    if driven is None:
        stand.write_root_state_to_sim(stand.data.default_root_state.clone())
    else:
        original_limits = stand.data.joint_pos_limits.clone()
        lock_id = ids[1-driven]
        lock_at = positions[0,lock_id].item()
        bounds = torch.tensor([[[lock_at-0.0002,lock_at+0.0002]]],device=stand.device)
        stand.write_joint_position_limit_to_sim(bounds,joint_ids=[lock_id],warn_limit_violation=False)
    stand.reset()
    stand.write_joint_state_to_sim(positions,torch.zeros_like(positions))
    stand.update(0)
    torque = torch.zeros((1,1,3),device=stand.device)
    target_body = stand.body_names.index("arm" if driven==0 else "tray")
    rows = []
    duration = 1 if case=="release" else 2
    for tick in range(120*duration+1):
        t=tick/120
        q=stand.data.joint_pos[0,ids].rad2deg().cpu().tolist()
        root_pose=stand.data.root_state_w[0,:7].cpu().tolist()
        # External world-Y torque on a body. Slow push against hinge friction;
        # remove it after 0.9 s of pushing or on reaching the target angle.
        strength=0.0
        if driven is not None and 0.2<=t<1.1 and q[driven] < (60 if driven==0 else 70):
            speed=stand.data.joint_vel[0,ids[driven]].item()
            nominal=(.84,.21)[driven]
            strength=max(0,min(nominal*1.25,nominal-0.05*speed))
        rows.append({"t":t,"joint_deg":q,"root_xyz_wxyz":root_pose,"body_torque_world_y_Nm":-strength})
        if tick==120*duration:
            break
        if driven is not None:
            torque[:,:,1]=-strength
            stand.set_external_force_and_torque(torch.zeros_like(torque),torque,body_ids=[target_body],is_global=True)
            stand.write_data_to_sim()
        sim.step(render=False)
        stand.update(1/120)
    if driven is not None:
        stand.write_joint_position_limit_to_sim(original_limits,warn_limit_violation=False)
    report["clips"][case]={"fixed_base":bool(stand.is_fixed_base),"initial_deg":initial,"samples":rows}
    print("STAND_TEST",case,rows[0]["joint_deg"],rows[-1]["joint_deg"],flush=True)
(out/"isaac_traces.json").write_text(json.dumps(report,separators=(",",":"),allow_nan=False))
app.close(wait_for_replicator=False,skip_cleanup=True)
