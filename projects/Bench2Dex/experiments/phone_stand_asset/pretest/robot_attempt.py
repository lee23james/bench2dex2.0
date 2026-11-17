"""Two-arm outer-edge reach and guarded lift using the Bench2Dex UR5/Schunk spawner."""
import json
import sys
from pathlib import Path
out = Path(__file__).resolve().parent
sys.path.insert(0, str(out.parents[2]))
from isaaclab.app import AppLauncher
app=AppLauncher(headless=True).app
import omni.usd
import torch
import numpy as np
from isaaclab.sim import SimulationCfg,SimulationContext,activate_contact_sensors
from isaaclab.utils.math import quat_apply, skew_symmetric_matrix
from pxr import UsdPhysics
from isaaclab.assets import Articulation,ArticulationCfg
from robots.multi_ur5_schunk_hand_with_flange import spawn_multi_ur5_schunk_hand_with_flange

stage=omni.usd.get_context().get_stage()
stage.GetRootLayer().subLayerPaths.append(str(out.parent/"generated/phone_stand_tabletop.usda"))
dt=1/120
sim=SimulationContext(SimulationCfg(dt=dt,physics_prim_path="/World/PhysicsScene"))
stand=Articulation(ArticulationCfg(prim_path="/World/PhoneStand",spawn=None,actuators={}))
setup=spawn_multi_ur5_schunk_hand_with_flange((.6,.5,.04),0,str(out))
robot=setup["interactive_objects"]["global_robot"]
activate_contact_sensors("/World/PhoneStand",threshold=0.0)
sim.reset()
stand.write_root_pose_to_sim(torch.tensor([[0,0,.0005,1,0,0,0]],device=stand.device))
home=robot.data.default_joint_pos.clone()
robot.write_joint_state_to_sim(home,torch.zeros_like(home))
robot.set_joint_position_target(home)
for _ in range(30):
    for hook in setup["pre_step_hooks"]: hook()
    robot.write_data_to_sim()
    sim.step(render=False)
    robot.update(dt)
    stand.update(dt)
print("ROBOT_LINKS",robot.body_names,flush=True)
print("HOME_TIPS",{n:robot.data.body_pos_w[0,i].tolist() for i,n in enumerate(robot.body_names) if n in ["thtip","fftip","left_hand_t","right_hand_t","left_hand_base_link","right_hand_base_link","L_arm_base_link","base_link"]},flush=True)
device=robot.device
sim_view=sim.physics_sim_view
sensor={}
for part,side in [("base","left"),("arm","right"),("tray","right")]:
    # Each filter matches physical finger links of one hand, separate from arm/table contacts.
    filters=["/World/Objects/GlobalRobot/"+n for n in robot.body_names if n.startswith(side+"_hand_") and "virtual" not in n]
    if side=="right":
        filters+=["/World/Objects/GlobalRobot/"+n for n in ("thtip","fftip","mftip","rftip","lftip")]
    sensor[part]=sim_view.create_rigid_contact_view("/World/PhoneStand/"+part,
        filter_patterns=filters)
    if sensor[part].sensor_count != 1 or sensor[part].filter_count!=len(filters):
        raise RuntimeError(f"Unusable contact sensor for {part}")
def vec(x):return torch.tensor(x,dtype=torch.float32,device=device)
def chain(side):
    prefix="L_arm_" if side=="left" else ""
    names=[prefix+x for x in ("shoulder_pan_joint","shoulder_lift_joint","elbow_joint","wrist_1_joint","wrist_2_joint","wrist_3_joint")]
    if side=="right":
        names+=["right_hand_"+x for x in ("Thumb_Opposition","Thumb_Flexion","Index_Finger_Proximal","Index_Finger_Distal")]
    return [robot.joint_names.index(n) for n in names]
chains=[chain("left"),chain("right")]
tip_names=["left_hand_t","thtip","fftip"]
tip_ids=[robot.body_names.index(n) for n in tip_names]
offsets=vec([[.014,0,0],[0,0,0],[0,0,0]])
def tip_state():
    shifted=quat_apply(robot.data.body_quat_w[0,tip_ids],offsets)
    return robot.data.body_pos_w[0,tip_ids]+shifted,shifted
def contact():
    return np.array([v.get_contact_force_matrix(dt=dt).norm(dim=-1).sum().item() for v in sensor.values()])
# Probe targets expressed in the folded stand frame. Fixed world-frame approach is
# intentional for an open-loop grasp diagnostic, and permits measuring object slip.
grasp=vec([[.008,-.027,.011],[.087,-.039,.012],[.087,.014,.023]])
hover=grasp+vec([[0,0,.08],[0,-.01,.08],[0,.01,.08]])
start=tip_state()[0].clone()
objids=[stand.joint_names.index(n) for n in ("lower_hinge","upper_hinge")]
history=[]
qcmd=home.clone()
limits=robot.data.joint_pos_limits[0]
for phase, a, b, seconds in [("approach",start,hover,4),("close",hover,grasp,3),("hold",grasp,grasp,1)]:
    for k in range(round(seconds/dt)):
        u=min(1,(k+1)*dt/seconds)
        goal=a+(b-a)*(u*u*(3-2*u))
        measured,shift=tip_state()
        jac=robot.root_physx_view.get_jacobians()[0,[i-1 for i in tip_ids]]
        jpos=jac[:,:3]-torch.bmm(skew_symmetric_matrix(shift),jac[:,3:])
        for which,(indexes,selected) in enumerate(zip(chains,[[0],[1,2]])):
            j=jpos[selected][:,:,indexes].reshape(-1,len(indexes))
            error=(goal[selected]-measured[selected]).flatten()
            # Damped resolved-rate IK with incremental joint targets and hard range limits.
            delta=j.T@torch.linalg.solve(j@j.T+.001*torch.eye(len(error),device=device),error)
            next_target=robot.data.joint_pos[0,indexes]+.55*delta
            step=torch.clamp(next_target-qcmd[0,indexes],-.009,.009)
            qcmd[0,indexes]=torch.clamp(qcmd[0,indexes]+step,limits[indexes,0],limits[indexes,1])
        robot.set_joint_position_target(qcmd)
        for hook in setup["pre_step_hooks"]:hook()
        robot.write_data_to_sim()
        sim.step(render=False)
        robot.update(dt)
        stand.update(dt)
        history.append((phase,goal.cpu().numpy(),tip_state()[0].cpu().numpy(),contact(),
                        qcmd[0].cpu().numpy().copy(),robot.data.joint_pos[0].cpu().numpy().copy(),
                        stand.data.joint_pos[0,objids].rad2deg().cpu().numpy().copy(),
                        stand.data.root_state_w[0,:7].cpu().numpy().copy()))
forces=np.stack([r[3] for r in history])
q=np.stack([r[6] for r in history])
root_pose=np.stack([r[7] for r in history])
# Only advance to lifting once the left base and both intended right-hand parts
# have supported contact simultaneously in the last 0.1 s.
gate=bool((forces[-12:]>0.02).all())
fields=("phase","tip_target_w","tip_measured_w","contact_force_norm_N","robot_joint_target_rad",
        "robot_joint_actual_rad","main_joint_deg","stand_xyz_wxyz")
np.savez_compressed(out/"robot_reach_trace.npz",**{key:np.stack(col) for key,col in zip(fields,zip(*history))},
    robot_joints=robot.joint_names,dt=dt,tip_names=tip_names,contact_parts=list(sensor))
result={"robot":"Bench2Dex dual UR5 + Schunk","dt_s":dt,"task_stage":"initial combined grasp","simultaneous_contact_gate":gate,
        "gate_definition":"last 12 steps: left/base, right/arm, right/tray each >0.02 N summed contact norm",
        "contact_parts":list(sensor),"max_contact_N":forces.max(axis=0).tolist(),
        "last_contact_N":forces[-1].tolist(),"tip_errors_mm":(1000*np.linalg.norm(history[-1][1]-history[-1][2],axis=1)).tolist(),
        "tip_order":tip_names,"main_joint_final_deg":q[-1].tolist(),
        "max_base_planar_displacement_mm":float(1000*np.linalg.norm(root_pose[:,:2]-root_pose[0,:2],axis=1).max()),
        "last_second_max_main_drift_deg":np.ptp(q[-120:],axis=0).tolist(),
        "object_drives":0,"stand_base_fixed":stand.is_fixed_base,"robot_base_fixed":robot.is_fixed_base}
(out/"robot_reach.json").write_text(json.dumps(result,indent=2,allow_nan=False))
np.savez(out/"robot_pose.npz",body_names=robot.body_names,
         xyz_wxyz=torch.cat((robot.data.body_pos_w,robot.data.body_quat_w),dim=-1)[0].cpu().numpy(),
         object_body_names=stand.body_names,
         object_xyz_wxyz=torch.cat((stand.data.body_pos_w,stand.data.body_quat_w),dim=-1)[0].cpu().numpy())
print("ROBOT_RESULT",result,flush=True)
app.close(wait_for_replicator=False,skip_cleanup=True)
