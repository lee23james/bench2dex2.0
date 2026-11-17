"""Estimate a collision-compatible folded stop without changing user dimensions.

A fitted stop is explicitly an estimate, not a measured real end stop. Re-run
only when measurements change, then inspect the new folded view against photos.
"""
import json
import math
from pathlib import Path
import xml.etree.ElementTree as ET
import mujoco
import numpy as np

ROOT=Path(__file__).resolve().parent
xml=ET.parse(ROOT/'generated/phone_stand.xml')
design=json.loads((ROOT/'design.json').read_text())
arm=xml.find(".//body[@name='arm']")
original=design['kinematics']['lower_fold_elevation_deg']
results=[]
chosen=None
for elevation in np.arange(0,45.001,.25):
    a=math.radians(-elevation)/2
    arm.set('quat',f'{math.cos(a)} 0 {math.sin(a)} 0')
    model=mujoco.MjModel.from_xml_string(ET.tostring(xml.getroot(),encoding='unicode'),assets={
        'meshes/'+p.name:p.read_bytes() for p in (ROOT/'generated/meshes').glob('*.stl')})
    data=mujoco.MjData(model)
    data.qpos[:7]=[0,0,.0005,1,0,0,0]
    data.qpos[7:]=0
    mujoco.mj_forward(model,data)
    min_dist=min([float(c.dist) for c in data.contact],default=1)
    if elevation==0 or min_dist>=-.00005:
        results.append({'elevation_deg':float(elevation),'minimum_contact_distance_m':min_dist})
    if min_dist>=-.00005:
        chosen=float(elevation+.5)
        break
if chosen is None:
    raise SystemExit('No folded configuration within search range; preserve design.')
report={'method':'minimum 0..45 deg elevation with adjacent-body collision filtering disabled, plus 0.5 deg estimated margin',
        'photo_topology':'tray faces down, folds backward under arm; hooks frozen in photographed folded state',
        'source_dimensions_m':design['measured_m'],'prior_estimated_elevation_deg':original,
        'search_events':results,'estimated_fold_elevation_deg':chosen,
        'real_folded_pose_confirmed':False,
        'reason':'1 cm plate thickness and 2 cm lower-axis height are unresolved relative to the nearly horizontal photo; this is a clearance fit, not real end-stop calibration'}
(ROOT/'generated/fold_fit_report.json').write_text(json.dumps(report,indent=2))
design['kinematics']['lower_fold_elevation_deg']=chosen
design['kinematics']['lower_opening_limit_deg']=100-chosen
design['poses_deg']['raised']=[60-chosen,0]
design['poses_deg']['open']=[60-chosen,70]
(ROOT/'design.json').write_text(json.dumps(design,ensure_ascii=False,indent=2))
print(json.dumps(report,indent=2))
