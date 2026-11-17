"""Verify horizontal folding; never change the user's zero-angle initial state."""
import json
from pathlib import Path
import mujoco
ROOT=Path(__file__).resolve().parent
D=json.loads((ROOT/'design.json').read_text())
m=mujoco.MjModel.from_xml_path(str(ROOT/'generated/phone_stand.xml'))
d=mujoco.MjData(m)
mujoco.mj_resetDataKeyframe(m,d,mujoco.mj_name2id(m,mujoco.mjtObj.mjOBJ_KEY,'folded'))
mujoco.mj_forward(m,d)
failures=[{'geoms':[mujoco.mj_id2name(m,mujoco.mjtObj.mjOBJ_GEOM,int(g)) for g in c.geom],
           'distance_m':float(c.dist)} for c in d.contact if c.dist < -1e-6]
h=D['dimensions_m']['lower_pivot_height'];bt=D['dimensions_m']['base'][2]
tt=D['dimensions_m']['tray'][2];p=D['parameters'];offset=p['tray_hinge_offset']
tray_low=h-offset-tt/2;tray_high=h-offset+tt/2
collar_low=h-(p['arm_thickness']+2*p['collar_overhang'])/2
report={'asset_id':D['asset_id'],'revision':D['revision'],
 'arm_elevation_deg':D['kinematics']['lower_fold_elevation_deg'],
 'initial_joint_deg':D['poses_deg']['folded'],
 'tray_thickness_m':tt,'tray_thickness_source':'Estimated, not measured',
 'tray_folded_world_z_m':[tray_low,tray_high],
 'base_top_z_m':bt,'tray_base_nominal_gap_m':tray_low-bt,
 'tray_sleeve_collar_nominal_gap_m':collar_low-tray_high,
 'upper_hinge_tray_nominal_gap_m':offset-tt/2-p['upper_hinge_radius'],
 'adjacent_body_contacts':'enabled','penetrations_over_1micron':failures,
 'checks':{'horizontal_0deg_initial_state':D['kinematics']['lower_fold_elevation_deg']==0 and D['poses_deg']['folded']==[0,0,0,0],
    'no_initial_penetration':not failures,'tray_above_base':tray_low>=bt,
    'tray_below_arm_collar':tray_high<=collar_low},
 'limitations':'Estimated geometric thickness and fits support zero-degree folding; these are not caliper or mechanical tolerance measurements.'}
(ROOT/'generated/fold_fit_report.json').write_text(json.dumps(report,indent=2))
print(json.dumps(report,indent=2))
assert all(report['checks'].values())
