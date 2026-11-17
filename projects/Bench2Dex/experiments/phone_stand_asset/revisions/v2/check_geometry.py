import json,sys
from pathlib import Path
import numpy as np
from pxr import Usd, UsdPhysics
root=Path(__file__).resolve().parent
sys.path.insert(0,str(root))
from shape_geometry import geometry
D=json.loads((root/'design.json').read_text())
pieces,pivot=geometry(D)
by_name={s['name']:s['mesh'] for solids in pieces.values() for s in solids}
base=by_name['rounded_shell']
tray_names=['continuous_t_shell','white_pad_rim','continuous_rubber_insert','diamond_pad_surface']
tray_pts=np.concatenate([by_name[n].vertices for n in tray_names])
tray_extent=np.ptp(tray_pts,axis=0)
stage=Usd.Stage.Open(str(root/'generated/phone_stand_open.usda'))
bodies=[str(p.GetPath()) for p in stage.Traverse() if p.HasAPI(UsdPhysics.RigidBodyAPI)]
joints=[str(p.GetPath()) for p in stage.Traverse() if p.IsA(UsdPhysics.RevoluteJoint)]
closed=[s['mesh'].is_watertight for solids in pieces.values() for s in solids if s['collision']]
checks={
 'base_plate_matches_measured':bool(np.allclose(base.extents,D['measured_m']['base'],atol=1e-8)),
 'tray_plate_and_pad_match_measured':bool(np.allclose(tray_extent,D['measured_m']['tray'],atol=1e-8)),
 'lower_pivot_height_matches':bool(np.isclose(pivot[2],.02)),
 'upper_pivot_distance_matches':bool(np.isclose(UsdPhysics.RevoluteJoint(stage.GetPrimAtPath('/PhoneStand/upper_hinge')).GetLocalPos0Attr().Get()[0],.19)),
 'three_rigid_bodies_two_revolute_joints':len(bodies)==3 and len(joints)==2,
 'collision_solids_watertight':bool(all(closed)),
}
report={'checks':checks,'base_plate_extent_m':base.extents.tolist(),
 'tray_plate_and_pad_extent_m':tray_extent.tolist(),'rigid_bodies':bodies,'revolute_joints':joints,
 'cosmetic_geometry_excluded_from_contacts':True,
 'implementation_limits':['Rounded hinge caps are approximated by round cylindrical covers.',
 'Internal mass distribution is computed from overlapping proxy solids, not measured.',
 'Hook collision profiles are simplified floor and lip segments; detailed grasp-contact fidelity remains unvalidated.',
 'The fixed 190 mm arm and inherited zero-angle stacking do not reproduce the real compact folded pose.']}
(root/'generated/geometry_report.json').write_text(json.dumps(report,indent=2))
print(json.dumps(report,indent=2))
assert all(checks.values())
