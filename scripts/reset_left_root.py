"""Explicitly restore original network left wrist orientation, preserving fingers/shape.
This ablation uses raw network orientation as a prior, not orientation ground truth.
"""
from pathlib import Path
import numpy as np,torch
from smplx.lbs import batch_rodrigues
from infer_hawor_mesh import CheckpointMANO,load_official_state,project
root=Path(__file__).resolve().parents[1]
z=dict(np.load(root/'runs/left_hand_stability/temporal/hand_meshes_camera.npz'));raw=np.load(root/'runs/oblique_reconstruction/hawor_raw/hand_meshes_camera.npz')
assert np.array_equal(z['frame_indices'],raw['frame_indices'])
z['refinement_axis_angle_delta_rad'][:,0,0]=0
z['left_rotmat_canonical_right'][:,0]=raw['left_rotmat_canonical_right'][:,0]
m=CheckpointMANO(load_official_state(root/'weights/hawor/hawor.ckpt'))
with torch.no_grad():
 R=torch.from_numpy(z['left_rotmat_canonical_right']);o=m(global_orient=R[:,:1],hand_pose=R[:,1:],betas=torch.from_numpy(z['left_betas']))
 v=o.vertices.numpy()*[-1,1,1]+z['left_translation_camera_m'][:,None];j=o.joints.numpy()*[-1,1,1]+z['left_translation_camera_m'][:,None]
for key,val in [('vertices_camera_m',v),('joints_camera_m',j),('vertices_image_xy_px',project(v,z['camera_K'])),('joints_image_xy_px',project(j,z['camera_K']))]:z['left_'+key]=val.astype(np.float32)
z['vertices_camera_m'][:,0]=v;z['joints_camera_m'][:,0]=j
out=root/'runs/palm_orientation_repair/root_restored';out.mkdir(parents=True,exist_ok=True);np.savez_compressed(out/'hand_meshes_camera.npz',**z)
