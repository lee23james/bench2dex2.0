"""Validate the free-base, passive USD in installed Isaac Sim, using native USD friction."""
import argparse,json,math,sys
from pathlib import Path
from isaaclab.app import AppLauncher
parser=argparse.ArgumentParser()
AppLauncher.add_app_launcher_args(parser)
args=parser.parse_args()
app=AppLauncher(args).app

import numpy as np
import torch
import trimesh
from isaaclab.sim import SimulationContext,SimulationCfg,UsdFileCfg,GroundPlaneCfg,ArticulationRootPropertiesCfg
from isaaclab.assets import Articulation,ArticulationCfg

root=Path(__file__).resolve().parent
design=json.loads((root/'design.json').read_text())
sim=SimulationContext(SimulationCfg(dt=1/120))
GroundPlaneCfg().func('/World/Ground',GroundPlaneCfg())
cfg=ArticulationCfg(prim_path='/World/Stand',
    spawn=UsdFileCfg(usd_path=str(root/'generated/phone_stand.usda'),
                    articulation_props=ArticulationRootPropertiesCfg(enabled_self_collisions=True)),
    init_state=ArticulationCfg.InitialStateCfg(pos=(0,0,.0005),joint_pos={'.*':0.0}),actuators={})
stand=Articulation(cfg)
sim.reset()
friction=stand.root_physx_view.get_dof_friction_properties()[0].cpu().tolist()
report={'engine':'Isaac Sim 5.1 / Isaac Lab 2.3.2 PhysX',
    'joint_names':stand.joint_names,'body_names':stand.body_names,'poses':{},
    'base':'free; no fixed joint, no per-step root reset',
    'self_collisions':'enabled; no whole-body-pair exclusions',
    'friction_source':'Native PhysxJointAxisAPI:angular loaded from USD; no runtime friction overwrite',
    'loaded_friction_static_dynamic_viscous':friction,'robot_contact_execution':'not tested',
    'folded_pose_basis':'user-specified 0 degree horizontal pose; dimensions and fittings partly estimated'}
for name,angles in design['poses_deg'].items():
    stand.write_root_state_to_sim(stand.data.default_root_state.clone())
    positions=stand.data.default_joint_pos.clone()
    for i,joint in enumerate(['lower_hinge','upper_hinge']):
        positions[:,stand.joint_names.index(joint)]=math.radians(angles[i])
    stand.write_joint_state_to_sim(positions,torch.zeros_like(positions))
    stand.reset()
    peak=torch.zeros_like(positions)
    for _ in range(144):
        sim.step()
        stand.update(sim.get_physics_dt())
        peak=torch.maximum(peak,torch.abs(stand.data.joint_pos-positions))
    state=stand.data.root_state_w[0].cpu().numpy()
    base_transform=trimesh.transformations.quaternion_matrix(state[3:7])
    base_transform[:3,3]=state[:3]
    # Compare PhysX link placement with independent analytical forward kinematics.
    q=stand.data.joint_pos[0].cpu().numpy()
    lower=q[stand.joint_names.index('lower_hinge')]
    upper=q[stand.joint_names.index('upper_hinge')]
    arm=trimesh.transformations.rotation_matrix(-math.radians(design['kinematics']['lower_fold_elevation_deg'])-lower,[0,1,0])
    arm[:3,3]=[design['parameters']['pivot_x'],0,design['dimensions_m']['lower_pivot_height']]
    tray=trimesh.transformations.rotation_matrix(math.pi-upper,[0,1,0])
    tray[:3,3]=[design['dimensions_m']['axis_distance'],0,0]
    expected=base_transform@arm@tray
    idx=stand.body_names.index('tray')
    actual_pos=stand.data.body_pos_w[0,idx].cpu().numpy()
    actual_rot=trimesh.transformations.quaternion_matrix(stand.data.body_quat_w[0,idx].cpu().numpy())[:3,:3]
    rotation_error=math.degrees(math.acos(float(np.clip((np.trace(expected[:3,:3].T@actual_rot)-1)/2,-1,1))))
    report['poses'][name]={
        'duration_s':1.2,'initial_joint_deg':list(angles),
        'final_joint_deg':(stand.data.joint_pos[0]*180/math.pi).cpu().tolist(),
        'peak_joint_drift_deg':(peak[0]*180/math.pi).cpu().tolist(),
        'base_position_m':stand.data.root_pos_w[0].cpu().tolist(),
        'tray_fk_position_error_m':float(np.linalg.norm(expected[:3,3]-actual_pos)),
        'tray_fk_rotation_error_deg':rotation_error,
        'finite':bool(torch.isfinite(stand.data.joint_pos).all())}
expected_friction=[[design['joint_physics']['lower_friction_nm' if n=='lower_hinge' else 'upper_friction_nm']]*2+
                   [design['joint_physics']['damping_nm_s']] for n in stand.joint_names]
report['acceptance']={'friction_loaded_from_usd':bool(np.allclose(friction,expected_friction,atol=1e-6)),
    'finite_poses':all(p['finite'] for p in report['poses'].values()),
    'pose_drift_under_5deg':all(max(p['peak_joint_drift_deg'])<5 for p in report['poses'].values()),
    'joint_frames_match_analytical_fk':all(p['tray_fk_position_error_m']<.001 and p['tray_fk_rotation_error_deg']<1 for p in report['poses'].values())}
(root/'generated/isaac_report.json').write_text(json.dumps(report,indent=2))
print('PHONE_STAND_RESULT',json.dumps(report))
sys.stdout.flush()
app.close(wait_for_replicator=False,skip_cleanup=True)
