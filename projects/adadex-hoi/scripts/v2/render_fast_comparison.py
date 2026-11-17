"""Controlled object-branch replacement: same frozen hand, independent new object."""
from common import *
os.environ.setdefault('PYOPENGL_PLATFORM','egl')
import json,importlib.util
import av,cv2,numpy as np,pyrender,trimesh
sys.path[:0]=[str(ROOT/'scripts'),str(OLD/'scripts'),str(OLD/'src')]
from align_depth import render,mesh
from bench2dex2.surface_reconstruction import render_meshes,label
from compare_hoi_methods import geometry
from render_hand_object_meshes import object_parts

def main():
 dest=OUT/'videos';dest.mkdir(parents=True,exist_ok=True);data=np.load(OUT/'fastsam3d/poses_camera.npz');hands=dict(np.load(OLD/'runs/phone_stand_task_v1/snapshot/hands.npz'));ids=data['frame_indices'];np.testing.assert_array_equal(ids,hands['frame_indices'])
 base=trimesh.load(OUT/'inputs/video_segmentation/masks/frame_000080_masks/stand/stand.obj',process=False);base=base.simplify_quadric_decimation(face_count=60000);base.apply_scale(float(data['mesh_scale']));base.visual.vertex_colors=np.tile([95,197,114,255],(len(base.vertices),1));track,design,fk,parts=geometry()
 md=np.load(OLD/'runs/official_components_reprocess/sam3/masks.npz');masks=md['masks'];renderer=pyrender.OffscreenRenderer(960,540);view=pyrender.OffscreenRenderer(640,360)
 video=av.open(str(dest/'do_as_i_do_sam3d_fastsam3d_vs_previous.mp4'),'w');s=video.add_stream('libx264',rate=30);s.width=1280;s.height=844;s.pix_fmt='yuv420p';s.thread_count=4;s.options={'crf':'18','preset':'fast'}
 pts=hands['vertices_camera_m'][15:225:15].reshape(-1,3);lo,hi=np.percentile(pts,[1,99],axis=0);center=(lo+hi)/2;radius=max(.14,float(np.max(hi-lo))*.75);rows=[]
 for k,f in enumerate(ids):
  source=cv2.imread(str(OUT/f'inputs/all_frames/{f:06d}.png'));hs=[mesh(hands['vertices_camera_m'][k,h],hands['faces_'+side],h) for h,side in enumerate(['left','right'])];old_objects=[m for _,m in object_parts(track,int(f),parts,fk,design)];new=base.copy();new.apply_transform(data['camera_T_object'][k]);new_objects=[new]
  Kold=hands['camera_K'][k];Knew=np.load(OUT/f'inputs/all_frames/{f:06d}_intrinsics.npy');panels=[];ious=[]
  # Hand projections always use their original camera; new object projections
  # use the camera estimated by its own upstream MoGe/Fast branch.
  handrgb,handdepth=render(hs,Kold,renderer)
  for name,objects,Ko,subtitle in [('Previous CAD + articulated fit',old_objects,Kold,'Previous object model/trajectory | unchanged hands'),('SAM3D + Fast-SAM3D',new_objects,Knew,'Actual tracking | 3 samples, 25 steps | unchanged hands')]:
   rgb,depth=render(objects,Ko,renderer);vis=depth>0;overlay=source.copy();objvisible=vis&((handdepth==0)|(depth<handdepth));handvisible=(handdepth>0)&((depth==0)|(handdepth<=depth));overlay[objvisible]=(.38*source[objvisible]+.62*rgb[objvisible]).astype(np.uint8);overlay[handvisible]=(.38*source[handvisible]+.62*handrgb[handvisible]).astype(np.uint8)
   top=label(cv2.resize(overlay,(640,360)),name,f'Source frame {f} | {f/30:.3f}s | 30fps, 1x')
   bottom=label(render_meshes(hs+objects,view,yaw=28,center=center,radius=radius),'Same fixed 3D inspection view',subtitle);panels.append(np.vstack([top,bottom]));obs=masks[k,2];ious.append(float((vis&obs).sum()/max(1,(vis|obs).sum())))
  image=np.hstack(panels)
  for packet in s.encode(av.VideoFrame.from_ndarray(image,format='bgr24')):video.mux(packet)
  rows.append({'source_frame':int(f),'old_object_mask_iou':ious[0],'fastsam3d_object_mask_iou':ious[1]})
  if int(f) in [80,100,150,200,240,300,324]:cv2.imwrite(str(dest/f'fast_comparison_{f:06d}.jpg'),image)
  if k%40==0:print('RENDER FAST COMPARISON',int(f),flush=True)
 for packet in s.encode():video.mux(packet)
 video.close()
 (OUT/'fastsam3d/review_metrics.json').write_text(json.dumps({'frame_count':len(ids),'fps':30,'duration_s':len(ids)/30,'controlled_variable':'same frozen hand geometry; old CAD object branch versus actual SAM3D/FastSAM3D generated/tracked object','camera':'each method actual intrinsics used for object overlay; common hand intrinsics; same fixed inspection view','old_object_mask_iou_median':float(np.median([r['old_object_mask_iou'] for r in rows])),'fastsam3d_object_mask_iou_median':float(np.median([r['fastsam3d_object_mask_iou'] for r in rows])),'metrics_are_observation_agreement_not_3D_truth':True,'whole_object_rigid_assumption':True,'per_frame':rows},indent=2));print('Full FastSAM3D comparison exported',flush=True)
if __name__=='__main__':main()
