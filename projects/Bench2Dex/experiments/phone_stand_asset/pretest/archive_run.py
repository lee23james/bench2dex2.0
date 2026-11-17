"""Archive this attempt with explicit absent stages and version hashes."""
import csv,hashlib,json,math,sys
from pathlib import Path
import numpy as np
from pxr import Gf,Usd,UsdGeom,UsdPhysics
out=Path(__file__).resolve().parent
root=out.parent
a=np.load(out/"robot_reach_trace.npz")
dt=float(a["dt"]); n=len(a["phase"])
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
columns=["time_s","phase",*[f"target_rad/{x}" for x in a["robot_joints"]],
         *[f"actual_rad/{x}" for x in a["robot_joints"]],"lower_deg","upper_deg",
         *[f"base/{x}" for x in ("x_m","y_m","z_m","qw","qx","qy","qz")],
         "left_base_N","right_arm_N","right_tray_N"]
with (out/"steps.csv").open("w") as f:
 w=csv.writer(f);w.writerow(columns)
 for i in range(n):
  w.writerow([i*dt,str(a["phase"][i]),*a["robot_joint_target_rad"][i],*a["robot_joint_actual_rad"][i],
              *a["main_joint_deg"][i],*a["stand_xyz_wxyz"][i],*a["contact_force_norm_N"][i]])
phases=[]
for name in dict.fromkeys(a["phase"]):
 ids=np.flatnonzero(a["phase"]==name)
 phases.append(dict(name=str(name),start_s=float(ids[0]*dt),end_s=float((ids[-1]+1)*dt)))
trace=json.loads((out/"isaac_traces.json").read_text())
release=trace["clips"]["release"]["samples"]
summary={"asset_version":"v5","asset_sha256":digest(root/"generated/phone_stand.usda"),
 "design_sha256":digest(root/"design.json"),"robot":"dual UR5 + Schunk",
 "physics":"Isaac Sim 5.1 PhysX, dt=1/120 s","phases":phases,
 "initial_main_deg":a["main_joint_deg"][0].tolist(),"last_main_deg":a["main_joint_deg"][-1].tolist(),
 "success_angle_ranges_deg":None,"success_angle_ranges_status":"pending agreement before next task run",
 "stage_two_max_lower_offset_deg":None,"stage_two_status":"not reached; combined grasp failed",
 "base_max_slide_mm":float(1000*np.linalg.norm(a["stand_xyz_wxyz"][:,:2]-a["stand_xyz_wxyz"][0,:2],axis=1).max()),
 "robot_post_release_delta_deg":None,"robot_post_release_status":"release stage not executed",
 "separate_asset_release_initial_deg":release[0]["joint_deg"][:2],
 "separate_asset_release_delta_deg":(np.array(release[-1]["joint_deg"][:2])-release[0]["joint_deg"][:2]).tolist(),
 "contact_channels":["left hand/base","right hand/arm","right hand/tray"],
 "time_alignment":"row t=i*dt; targets apply during preceding transition, measured state and contact after integration; row 0 is first integrated sample",
 "next_required_records":["agreed final angle ranges","stage-two lower-axis deviation from regrasp entry","one-second post-withdrawal drift"],
 "hashes":{p.name:digest(p) for p in [out/"robot_reach_trace.npz",out/"steps.csv",out/"robot_reach.json",out/"robot_attempt.py"]}}
(out/"run_manifest.json").write_text(json.dumps(summary,indent=2,ensure_ascii=False))
# Animate actual recorded joint coordinates through USD joint frames.
src=Usd.Stage.Open(str(out/"robot_reach_snapshot.usda"))
dst=Usd.Stage.CreateNew(str(out/"robot_replay.usda"))
dst.GetRootLayer().subLayerPaths=[str(out/"robot_reach_snapshot.usda")]
dst.SetStartTimeCode(0);dst.SetEndTimeCode(n-1);dst.SetTimeCodesPerSecond(120)
def frame(pos,quat):
 m=Gf.Matrix4d(1).SetRotate(Gf.Quatd(quat).GetNormalized());m.SetTranslateOnly(Gf.Vec3d(pos));return m
joints=[]
for p in src.Traverse():
 if p.IsA(UsdPhysics.Joint) and str(p.GetPath()).startswith("/Recording/Robot/"):
  j=UsdPhysics.Joint(p);b0=j.GetBody0Rel().GetTargets();b1=j.GetBody1Rel().GetTargets()
  if not b0 or not b1:continue
  joints.append((p.GetName(),str(b0[0]),str(b1[0]),frame(j.GetLocalPos0Attr().Get(),j.GetLocalRot0Attr().Get()),
                 frame(j.GetLocalPos1Attr().Get(),j.GetLocalRot1Attr().Get()),p.IsA(UsdPhysics.RevoluteJoint),
                 UsdPhysics.RevoluteJoint(p).GetAxisAttr().Get() if p.IsA(UsdPhysics.RevoluteJoint) else None))
names=list(a["robot_joints"])
ops={str(p.GetPath()):UsdGeom.Xformable(dst.OverridePrim(p.GetPath())).MakeMatrixXform()
     for p in src.Traverse() if p.HasAPI(UsdPhysics.RigidBodyAPI)}
rootmat=frame((.5,-.43,0),Gf.Quatd(math.sqrt(.5),0,0,math.sqrt(.5)))
for i in sorted(set([*range(0,n,12),n-1])):
 transforms={"/Recording/Robot/base_link":rootmat}
 pending=joints.copy()
 while pending:
  old=len(pending)
  for j in pending.copy():
   name,parent,child,f0,f1,revolute,axis=j
   if parent not in transforms:continue
   angle=math.degrees(float(a["robot_joint_actual_rad"][i,names.index(name)])) if name in names else 0
   r=Gf.Matrix4d(1)
   if revolute:r.SetRotate(Gf.Rotation({"X":Gf.Vec3d(1,0,0),"Y":Gf.Vec3d(0,1,0),"Z":Gf.Vec3d(0,0,1)}[axis],angle))
   transforms[child]=f1.GetInverse()*r*f0*transforms[parent];pending.remove(j)
  if len(pending)==old:raise RuntimeError("Unresolved robot tree")
 for path,m in transforms.items():
  if path in ops:ops[path].Set(m,Usd.TimeCode(i))
dst.GetRootLayer().Save()
print("Archived",n,"steps")
