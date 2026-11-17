"""Check measured dimensions, mass, joint frames, limits and absence of task drives."""
import json
from pathlib import Path
import numpy as np
from pxr import Gf,Usd,UsdGeom,UsdPhysics
from shape_geometry import geometry

ROOT=Path(__file__).resolve().parent
D=json.loads((ROOT/'design.json').read_text())
pieces,pivot=geometry(D)
names={s['name']:s['mesh'] for solids in pieces.values() for s in solids}
tray_names=['continuous_t_shell','white_pad_rim','continuous_rubber_insert','diamond_pad_surface']
tray_pts=np.concatenate([names[n].vertices for n in tray_names])
checks={
 'base_plate_dimensions':bool(np.allclose(names['rounded_shell'].extents,D['dimensions_m']['base'],atol=1e-8)),
 'tray_plate_and_inset_pad_dimensions':bool(np.allclose(np.ptp(tray_pts,axis=0),D['dimensions_m']['tray'],atol=1e-8)),
 'collision_solids_are_closed':all(s['mesh'].is_watertight and s['mesh'].volume>0 for ss in pieces.values() for s in ss if s['collision'])}
poses={}
for pose in D['poses_deg']:
 stage=Usd.Stage.Open(str(ROOT/f'generated/phone_stand_{pose}.usda'))
 cache=UsdGeom.XformCache()
 bodies=[p for p in stage.Traverse() if p.HasAPI(UsdPhysics.RigidBodyAPI)]
 joints=[p for p in stage.Traverse() if p.IsA(UsdPhysics.RevoluteJoint)]
 drives=[str(p.GetPath()) for p in stage.Traverse() if any(str(s).startswith('PhysicsDriveAPI:') for s in p.GetAppliedSchemas())]
 anchors=[]
 for prim in joints:
  joint=UsdPhysics.RevoluteJoint(prim)
  b0=stage.GetPrimAtPath(joint.GetBody0Rel().GetTargets()[0])
  b1=stage.GetPrimAtPath(joint.GetBody1Rel().GetTargets()[0])
  m0=cache.GetLocalToWorldTransform(b0);m1=cache.GetLocalToWorldTransform(b1)
  p0=m0.Transform(Gf.Vec3d(joint.GetLocalPos0Attr().Get()))
  p1=m1.Transform(Gf.Vec3d(joint.GetLocalPos1Attr().Get()))
  axis=joint.GetLocalRot0Attr().Get().Transform(Gf.Vec3f(0,1,0))
  world_axis=m0.TransformDir(Gf.Vec3d(axis))
  anchors.append({'name':prim.GetName(),'world_anchor_m':list(p0),
   'anchor_mismatch_m':float((p0-p1).GetLength()),'world_positive_axis':list(world_axis),
   'limits_deg':[joint.GetLowerLimitAttr().Get(),joint.GetUpperLimitAttr().Get()],
   'static_friction_nm':prim.GetAttribute('physxJointAxis:angular:staticFrictionEffort').Get(),
   'dynamic_friction_nm':prim.GetAttribute('physxJointAxis:angular:dynamicFrictionEffort').Get(),
   'viscous_usd_nm_per_deg_s':prim.GetAttribute('physxJointAxis:angular:viscousFrictionCoefficient').Get()})
 masses={p.GetName():UsdPhysics.MassAPI(p).GetMassAttr().Get() for p in bodies}
 poses[pose]={'rigid_bodies':[str(p.GetPath()) for p in bodies],'mass_kg':masses,'axes':anchors,'drives':drives}
 checks[pose+'_topology']=len(bodies)==5 and len(joints)==4 and not drives
 checks[pose+'_anchors']=all(a['anchor_mismatch_m']<1e-7 and np.allclose(a['world_positive_axis'],[0,1,0] if a['name'].startswith('hook_') else [0,-1,0],atol=1e-7) for a in anchors)
 checks[pose+'_axis_distance']=bool(np.isclose(np.linalg.norm(np.asarray(anchors[0]['world_anchor_m'])-anchors[1]['world_anchor_m']),D['dimensions_m']['axis_distance'],atol=1e-8))
 checks[pose+'_masses']=all(np.isclose(masses[k],v) for k,v in D['mass_kg'].items())
 checks[pose+'_free_base']=not any(p.IsA(UsdPhysics.FixedJoint) for p in stage.Traverse())
 checks[pose+'_self_collision']=bool(stage.GetPrimAtPath('/PhoneStand/base').GetAttribute('physxArticulation:enabledSelfCollisions').Get())
 for side in ['left','right']:
  tray_transform=cache.GetLocalToWorldTransform(stage.GetPrimAtPath('/PhoneStand/tray'))
  hook_transform=cache.GetLocalToWorldTransform(stage.GetPrimAtPath('/PhoneStand/hook_'+side))
  seat_in_tray=tray_transform.GetInverse().TransformDir(hook_transform.TransformDir(Gf.Vec3d(0,0,1)))
  expected=[0,0,1] if pose=='open' else [-1,0,0]
  checks[pose+'_'+side+'_hook_direction']=bool(np.allclose(seat_in_tray,expected,atol=1e-7))

report={'asset_id':D['asset_id'],'revision':D['revision'],'checks':checks,
 'dimensions_m':D['dimensions_m'],'poses':poses,
 'folded_initial_state':{'arm_elevation_deg':D['kinematics']['lower_fold_elevation_deg'],'joint_deg':D['poses_deg']['folded'],'basis':'User-specified 0 degrees with photo-aligned backward folding'},
 'limitations':['The zero-degree folded pose is specified by the user; travel endpoints and thin-plate thickness are estimated.',
 'Collision meshes and inertia use simplified overlapping solids; mass and friction are estimated.',
 'User confirms hook motion; two independent hook hinges are a model assumption, not a confirmed linkage description.']}
(ROOT/'generated/geometry_report.json').write_text(json.dumps(report,indent=2))
print(json.dumps({'checks':checks,'all_geometric_checks':all(checks.values())},indent=2))
assert all(checks.values())
