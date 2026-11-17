"""Independent pose, all-link contact, passive direction and grasp-access checks.

Requires MuJoCo 3.3+, numpy and Pillow. No robot or learned controller is used.
"""
import json
import math
import os
from pathlib import Path
import xml.etree.ElementTree as ET
os.environ.setdefault('MUJOCO_GL','egl')
import mujoco
import numpy as np
from PIL import Image

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'generated'
D=json.loads((ROOT/'design.json').read_text())
NAMES=['lower_hinge','upper_hinge','hook_left_hinge','hook_right_hinge']
LIMITS=[D['kinematics']['lower_opening_limit_deg'],D['kinematics']['upper_opening_limit_deg'],D['kinematics']['hook_opening_limit_deg'],D['kinematics']['hook_opening_limit_deg']]
FRICTIONS=[D['joint_physics']['lower_friction_nm'],D['joint_physics']['upper_friction_nm'],D['joint_physics']['hook_friction_nm'],D['joint_physics']['hook_friction_nm']]
xml=(OUT/'phone_stand.xml').read_text()
model=mujoco.MjModel.from_xml_path(str(OUT/'phone_stand.xml'))
report={'engine':'MuJoCo '+mujoco.__version__,'dt_s':float(model.opt.timestep),
 'base':'free in all pose and task-path tests; fixed only for isolated torque diagnostics',
 'adjacent_body_contacts':'enabled, no body-pair exclusions',
 'mass_and_friction':'estimated, uncalibrated','folded_pose_basis':'user-specified horizontal 0 degrees; photo-aligned topology; estimated thin plate',
 'robot_contact_execution':'not tested','poses':{},'direction_tests':[]}

def reset(angles):
    data=mujoco.MjData(model)
    data.qpos[:]=[0,0,.0005,1,0,0,0,*np.radians(angles)]
    mujoco.mj_forward(model,data)
    return data

def contacts(data,threshold=0):
    return [{'geom1':mujoco.mj_id2name(model,mujoco.mjtObj.mjOBJ_GEOM,int(c.geom[0])),
             'geom2':mujoco.mj_id2name(model,mujoco.mjtObj.mjOBJ_GEOM,int(c.geom[1])),
             'distance_m':float(c.dist)} for c in data.contact if c.dist<threshold]

model.vis.global_.offwidth=1200
model.vis.global_.offheight=800
renderer=mujoco.Renderer(model,height=800,width=1200)
for name,angles in D['poses_deg'].items():
    data=reset(angles)
    initial=data.qpos.copy()
    initial_contacts=contacts(data,.0001)
    peak=np.zeros(4)
    max_penetration=0
    planar_drift=0
    for _ in range(600):
        mujoco.mj_step(model,data)
        peak=np.maximum(peak,np.abs(data.qpos[7:]-initial[7:]))
        planar_drift=max(planar_drift,float(np.linalg.norm(data.qpos[:2]-initial[:2])))
        max_penetration=max(max_penetration,max([-float(c.dist) for c in data.contact],default=0))
    report['poses'][name]={'duration_s':float(data.time),'initial_joint_deg':list(angles),
        'final_joint_deg':np.degrees(data.qpos[7:]).tolist(),'peak_joint_drift_deg':np.degrees(peak).tolist(),
        'peak_base_planar_drift_m':planar_drift,'base_tilt_deg':math.degrees(2*math.acos(min(1,abs(float(data.qpos[3]))))),
        'initial_contacts':initial_contacts,'maximum_penetration_m':max_penetration,
        'finite':bool(np.all(np.isfinite(data.qpos)))}
    # Render exact intended pose, not a silently resettled geometry.
    view=reset(angles)
    for label,azimuth,elevation in [('oblique',125,-20),('side',90,-5)]:
        camera=mujoco.MjvCamera()
        camera.lookat[:]=[.065,0,.065 if name!='folded' else .025]
        camera.distance=.35 if name!='folded' else .28
        camera.azimuth=azimuth
        camera.elevation=elevation
        renderer.update_scene(view,camera)
        Image.fromarray(renderer.render()).save(OUT/f'preview_{name}{"" if label=="oblique" else "_side"}.png')
renderer.close()

path=[(float(q),0.,0.,0.) for q in np.linspace(0,60,41)]
path += [(60.,float(q),0.,0.) for q in np.linspace(0,70,71)]
path += [(60.,70.,float(q),0.) for q in np.linspace(0,90,31)]
path += [(60.,70.,90.,float(q)) for q in np.linspace(0,90,31)]
failures=[]
for angles in path:
    bad=contacts(reset(angles),-.0001)
    if bad:failures.append({'joint_deg':angles,'contacts':bad})
report['task_path']={'sampled_poses':len(path),'penetration_threshold_m':.0001,'failures':failures,
    'note':'Geometric sampling with free-base transform held at its initial pose; not robot execution.'}

# Finite torque pulses, no position teleporting during the experiment.
fixed_tree=ET.fromstring(xml)
fixed_tree.find(".//freejoint").clear()
base=fixed_tree.find(".//body[@name='base']")
base.remove(base.find('freejoint'))
fixed_tree.remove(fixed_tree.find('keyframe'))
fixed=mujoco.MjModel.from_xml_string(ET.tostring(fixed_tree,encoding='unicode'),assets={
    'meshes/'+p.name:p.read_bytes() for p in (OUT/'meshes').glob('*.stl')})
for index,name in enumerate(NAMES):
    for sign in [1,-1]:
        data=mujoco.MjData(fixed)
        data.qpos[:]=np.radians([40,45,45,45])
        initial=data.qpos.copy()
        effort=sign*(FRICTIONS[index]*1.25+(.02 if index<2 else .0002))
        for _ in range(35):
            data.qfrc_applied[:]=0
            data.qfrc_applied[index]=effort
            mujoco.mj_step(fixed,data)
        motion=math.degrees(float(data.qpos[index]-initial[index]))
        report['direction_tests'].append({'joint':name,'base':'fixed diagnostic only',
            'torque_nm':effort,'duration_s':float(data.time),'motion_deg':motion,
            'expected':'positive opens; negative folds','sign_matches':bool(sign*motion>.1)})

report['stop_tests']=[]
for index,name in enumerate(NAMES):
    limit=LIMITS[index]
    for sign,boundary in [(-1,0),(1,limit)]:
        data=mujoco.MjData(fixed)
        angles=[40,0,45,45]
        angles[index]=boundary
        data.qpos[:]=np.radians(angles)
        effort=sign*(FRICTIONS[index]*1.25+(.02 if index<2 else .0002))
        overshoot=0.
        for _ in range(50):
            data.qfrc_applied[:]=0
            data.qfrc_applied[index]=effort
            mujoco.mj_step(fixed,data)
            overshoot=max(overshoot,sign*(math.degrees(data.qpos[index])-boundary))
        report['stop_tests'].append({'joint':name,'boundary_deg':boundary,'outward_torque_nm':effort,
            'duration_s':float(data.time),'maximum_overshoot_deg':float(overshoot),
            'within_1deg':overshoot<1,'status':'checks modeled stop only; actual stop angle unmeasured'})

report['hook_independence_tests']=[]
for index,name in [(2,'hook_left_hinge'),(3,'hook_right_hinge')]:
    data=mujoco.MjData(fixed)
    data.qpos[:]=np.radians([60,70,45,45])
    initial=data.qpos.copy()
    for _ in range(35):
        data.qfrc_applied[:]=0
        data.qfrc_applied[index]=FRICTIONS[index]*1.25+.0002
        mujoco.mj_step(fixed,data)
    other=3 if index==2 else 2
    report['hook_independence_tests'].append({'torqued_joint':name,
        'driven_motion_deg':math.degrees(float(data.qpos[index]-initial[index])),
        'other_hook_drift_deg':math.degrees(float(data.qpos[other]-initial[other])),
        'no_automatic_following':abs(math.degrees(float(data.qpos[other]-initial[other])))<1})

# Probe approach rays to exterior contacts; no probe inserted between arm/tray.
probe_tree=ET.fromstring(xml)
ET.SubElement(probe_tree.find('worldbody'),'geom',name='grasp_probe',type='sphere',size='.008',
              pos='0 0 .2',contype='0',conaffinity='0')
probe=mujoco.MjModel.from_xml_string(ET.tostring(probe_tree,encoding='unicode'),assets={
    'meshes/'+p.name:p.read_bytes() for p in (OUT/'meshes').glob('*.stl')})
pid=mujoco.mj_name2id(probe,mujoco.mjtObj.mjOBJ_GEOM,'grasp_probe')
fromto=np.zeros(6)
collision_ids=[i for i in range(probe.ngeom) if probe.geom_contype[i]>0]

def probe_patch(pose,body_name,point,side):
    data=mujoco.MjData(probe)
    data.qpos[:]=[0,0,.0005,1,0,0,0,*np.radians(D['poses_deg'][pose])]
    mujoco.mj_forward(probe,data)
    bid=mujoco.mj_name2id(probe,mujoco.mjtObj.mjOBJ_BODY,body_name)
    goal=data.xpos[bid]+data.xmat[bid].reshape(3,3)@np.asarray(point)
    minimum=1.
    limiting=None
    for displacement in np.linspace(.07,0,36):
        probe.geom_pos[pid]=goal+np.array([0,side*displacement,0])
        mujoco.mj_forward(probe,data)
        for gid in collision_ids:
            distance=float(mujoco.mj_geomDistance(probe,data,pid,gid,1,fromto))
            if distance<minimum:
                minimum=distance;limiting=mujoco.mj_id2name(probe,mujoco.mjtObj.mjOBJ_GEOM,gid)
    return {'pose':pose,'body':body_name,'probe_radius_m':.008,
        'target_probe_center_body_m':point,'target_probe_center_world_m':goal.tolist(),
        'lateral_approach_length_m':.07,'minimum_surface_clearance_m':minimum,
        'limiting_geom':limiting,'clear':minimum>=-.00005}

p=D['parameters'];L=D['dimensions_m']['axis_distance']
patches=[probe_patch('folded','arm',[.075,p['inner_width']/2+.0085,.002],1),
    probe_patch('folded','tray',[L-.075,-D['dimensions_m']['tray'][1]/2-.0085,p['tray_hinge_offset']],-1),
    probe_patch('raised','tray',[.02,D['dimensions_m']['tray'][1]/2+.0085,p['tray_hinge_offset']],1)]
span=float(np.linalg.norm(np.array(patches[0]['target_probe_center_world_m'])-patches[1]['target_probe_center_world_m']))
report['grasp_access']={'patches':patches,'initial_two_contact_center_span_m':span,
    'assumed_available_gripper_opening_m':.08,
    'initial_combined_grasp_candidate_clear':all(p['clear'] for p in patches[:2]) and span<.08,
    'tray_regrasp_candidate_clear':patches[2]['clear'],
    'limits':'16 mm spherical fingertip envelopes and lateral rays only. No complete hand, wrist, reachability, force closure or contact execution validation.'}
report['acceptance']={'finite_poses':all(p['finite'] for p in report['poses'].values()),
    'pose_hold_under_estimates':all(max(p['peak_joint_drift_deg'])<5 and p['base_tilt_deg']<5 for p in report['poses'].values()),
    'collision_clear_task_path':not failures,'all_four_axes_both_directions':all(t['sign_matches'] for t in report['direction_tests']),
    'candidate_grasp_access':report['grasp_access']['initial_combined_grasp_candidate_clear'] and report['grasp_access']['tray_regrasp_candidate_clear'],
    'modeled_stops_hold':all(t['within_1deg'] for t in report['stop_tests']),
    'four_passive_joints':model.njnt==5 and model.nu==0 and model.neq==0,
    'hooks_independent_in_model':all(t['no_automatic_following'] for t in report['hook_independence_tests']),
    'horizontal_folded_initial_state':D['kinematics']['lower_fold_elevation_deg']==0 and D['poses_deg']['folded']==[0,0,0,0]}
(OUT/'physics_report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2))
print(json.dumps(report,ensure_ascii=False,indent=2))
