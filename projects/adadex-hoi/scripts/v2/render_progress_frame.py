from common import *
import numpy as np,cv2,pyrender,trimesh
sys.path[:0]=[str(ROOT/'scripts'),str(OLD/'scripts'),str(OLD/'src')]
from align_depth import render,mesh
from compare_hoi_methods import geometry
from render_hand_object_meshes import object_parts
from bench2dex2.surface_reconstruction import label,render_meshes
z=np.load(OUT/'progress_review/poses_camera.npz');h=np.load(OLD/'runs/phone_stand_task_v1/snapshot/hands.npz');tr,d,fk,parts=geometry();base=trimesh.load(OUT/'inputs/video_segmentation/masks/frame_000080_masks/stand/stand.obj',process=False);base=base.simplify_quadric_decimation(face_count=60000);base.apply_scale(float(z['mesh_scale']));base.visual.vertex_colors=np.tile([95,197,114,255],(len(base.vertices),1));r=pyrender.OffscreenRenderer(960,540)
for k,f in enumerate(z['frame_indices']):
 im=cv2.imread(str(OUT/f'inputs/all_frames/{f:06d}.png'));n=base.copy();n.apply_transform(z['camera_T_object'][k]);old=[p for _,p in object_parts(tr,int(f),parts,fk,d)];images=[]
 for name,objects,K in [('Previous CAD',old,h['camera_K'][f-80]),('Actual SAM3D / Fast-SAM3D',[n],np.load(OUT/f'inputs/all_frames/{f:06d}_intrinsics.npy'))]:
  rgb,depth=render(objects,K,r);v=depth>0;overlay=im.copy();overlay[v]=(.4*im[v]+.6*rgb[v]).astype(np.uint8);images.append(label(cv2.resize(overlay,(640,360)),name,f'Actual completed tracking | source frame {f}'))
 cv2.imwrite(str(OUT/f'progress_review/frame_{f:06d}.jpg'),np.hstack(images))
print('QA images rendered')
