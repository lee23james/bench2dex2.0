"""Paper-style first-frame gravity + RANSAC support plane, applied jointly."""
from common import *
import json,numpy as np
from scipy.spatial.transform import Rotation
out=OUT/'adadex';hands=dict(np.load(out/'hands/hands_aligned.npz'));obj=dict(np.load(out/'object/poses_camera.npz'));K=hands['camera_K'][0]
D,valid=depth_metric(80);yy,xx=np.mgrid[420:525,740:940];keep=valid[yy,xx];uv=np.c_[xx[keep],yy[keep],np.ones(keep.sum())];points=(uv@np.linalg.inv(K).T)*D[yy[keep],xx[keep],None]
rng=np.random.default_rng(7);best=np.zeros(len(points),bool)
for _ in range(600):
 a=points[rng.choice(len(points),3,replace=False)];n=np.cross(a[1]-a[0],a[2]-a[0]);n/=np.linalg.norm(n)+1e-15;sel=np.abs((points-a[0])@n)<.005
 if sel.sum()>best.sum():best=sel
c=points[best].mean(0);_,_,vt=np.linalg.svd(points[best]-c,full_matrices=False);normal=vt[-1];g=json.loads((out/'gravity_first_frame.json').read_text());up=np.array(g['vec3d']);up/=np.linalg.norm(up)
if normal@up<0:normal=-normal
axis=np.cross(up,[0,0,1]);length=np.linalg.norm(axis);R=Rotation.from_rotvec(axis/(length+1e-15)*np.arctan2(length,up[2])).as_matrix();WTC=np.eye(4);WTC[:3,:3]=R;WTC[:3,3]=-R@c
CTO=obj['object_T_camera'];WTO=WTC[None]@CTO
np.savez_compressed(out/'scene_world.npz',frame_indices=hands['frame_indices'],world_T_camera=WTC,world_T_object=WTO,hand_vertices_world_m=hands['vertices_camera_m']@R.T+WTC[:3,3],hand_joints_world_m=hands['joints_camera_m']@R.T+WTC[:3,3],table_plane_world=np.r_[normal@R.T,0.])
(out/'world_alignment.json').write_text(json.dumps({'gravity':'actual GeoCalib on source frame80 only','source_frame':80,'table_rectangle_xyxy':[740,420,940,525],'table_depth':'inferred monocular MoGe-2, not measured RGB-D','plane_normal_camera':normal.tolist(),'plane_point_camera':c.tolist(),'ransac_inlier_fraction':float(best.mean()),'gravity_to_table_normal_degrees':float(np.degrees(np.arccos(np.clip(normal@up,-1,1)))),'world_T_camera':WTC.tolist(),'applies_to':'all hand vertices/joints and all independently tracked object poses','no_CAD_input':True},indent=2));print('Joint world alignment exported',len(CTO))
