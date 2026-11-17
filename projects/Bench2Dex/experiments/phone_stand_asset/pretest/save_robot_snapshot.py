"""Make a visual USD snapshot from the measured final world poses."""
import os
from pathlib import Path
import numpy as np
from pxr import Gf, Usd, UsdGeom, UsdPhysics

out=Path(__file__).resolve().parent
data=np.load(out/"robot_pose.npz")
stage=Usd.Stage.CreateNew(str(out/"robot_reach_snapshot.usda"))
group=UsdGeom.Xform.Define(stage,"/Recording")
stage.SetDefaultPrim(group.GetPrim())
UsdGeom.SetStageUpAxis(stage,UsdGeom.Tokens.z)
UsdGeom.SetStageMetersPerUnit(stage,1)
robot_path=out.parents[3]/"dex2bench_dataset/Robots_p/ur5+schunk_hand/usd/Multi_UR5_schunk_hand_with_flange.usd"
for name,source,names,poses in [
    ("Robot",robot_path,data["body_names"],data["xyz_wxyz"]),
    ("Stand",out.parent/"generated/phone_stand.usda",data["object_body_names"],data["object_xyz_wxyz"])]:
    parent=UsdGeom.Xform.Define(stage,"/Recording/"+name)
    parent.GetPrim().GetReferences().AddReference(os.path.relpath(source,out))
    parent.MakeMatrixXform().Set(Gf.Matrix4d(1))
    for link,pose in zip(names,poses):
        body=stage.GetPrimAtPath(f"/Recording/{name}/{link}")
        if not body or not body.HasAPI(UsdPhysics.RigidBodyAPI):
            raise ValueError(link)
        x,y,z,w,qx,qy,qz=map(float,pose)
        matrix=Gf.Matrix4d(1).SetRotate(Gf.Quatd(w,qx,qy,qz).GetNormalized())
        matrix.SetTranslateOnly(Gf.Vec3d(x,y,z))
        UsdGeom.Xformable(body).MakeMatrixXform().Set(matrix)
        UsdPhysics.RigidBodyAPI(body).CreateRigidBodyEnabledAttr(False)
    for prim in Usd.PrimRange(parent.GetPrim()):
        if prim.IsA(UsdPhysics.Joint):
            UsdPhysics.Joint(prim).CreateJointEnabledAttr(False)
stage.GetRootLayer().Save()
