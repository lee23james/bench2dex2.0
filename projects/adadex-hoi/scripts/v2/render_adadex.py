"""Standalone AdaDex HOI video: only its new hand and object reconstruction."""
from common import *
os.environ.setdefault('PYOPENGL_PLATFORM','egl')
import json,time,hashlib
import av,cv2,numpy as np,pyrender,trimesh
sys.path[:0]=[str(ROOT/'scripts'),str(OLD/'src')]
from align_depth import render,mesh
from bench2dex2.surface_reconstruction import render_meshes,label

def main():
 folder=OUT/'adadex';dest=OUT/'videos';dest.mkdir(parents=True,exist_ok=True)
 hand=dict(np.load(folder/'hands/hands_aligned.npz'));obj=dict(np.load(folder/'object/poses_camera.npz'));np.testing.assert_array_equal(hand['frame_indices'],obj['frame_indices']);ids=hand['frame_indices'];base=trimesh.load(folder/'object/mesh_metric_centered.obj',process=False);base.visual.vertex_colors=np.tile([95,197,114,255],(len(base.vertices),1))
 view=pyrender.OffscreenRenderer(640,360);renderer=pyrender.OffscreenRenderer(960,540);c=av.open(str(dest/'adadex_reconstruction.mp4'),'w');stream=c.add_stream('libx264',rate=30);stream.width=1280;stream.height=844;stream.pix_fmt='yuv420p';stream.thread_count=4;stream.options={'crf':'18','preset':'fast'}
 md=np.load(OLD/'runs/official_components_reprocess/sam3/masks.npz');masks=md['masks'];rows=[]
 # One fixed crop for every frame; the viewpoint is never refit per frame.
 points=hand['vertices_camera_m'][15:225:15].reshape(-1,3);lo,hi=np.percentile(points,[1,99],axis=0);center=(lo+hi)/2;radius=max(.14,float(np.max(hi-lo))*.75)
 for k,f in enumerate(ids):
  source=cv2.imread(str(OUT/f'inputs/all_frames/{f:06d}.png'));h=[mesh(hand['vertices_camera_m'][k,s],hand['faces_'+side],s) for s,side in enumerate(['left','right'])];o=base.copy();o.apply_transform(obj['object_T_camera'][k]);meshes=h+[o];rgb,depth=render(meshes,hand['camera_K'][k],renderer);visible=depth>0;overlay=source.copy();overlay[visible]=(.38*source[visible]+.62*rgb[visible]).astype(np.uint8)
  top1=label(cv2.resize(source,(640,360)),'Original video',f'Source frame {f} | {f/30:.3f}s | 30fps, 1x')
  top2=label(cv2.resize(overlay,(640,360)),'AdaDex HOI - RGB adaptation','WiLoR + Dyn-HaMR S1 | SAM3D + FoundationPose++')
  bottom1=label(render_meshes(meshes,view,yaw=28,center=center,radius=radius),'Fixed 3D view 1','Independent object motion | whole-object rigid assumption')
  bottom2=label(render_meshes(meshes,view,yaw=-45,center=center,radius=radius),'Fixed 3D view 2','Monocular inferred depth | no CAD or old object motion')
  panel=np.vstack([np.hstack([top1,top2]),np.hstack([bottom1,bottom2])])
  for packet in stream.encode(av.VideoFrame.from_ndarray(panel,format='bgr24')):c.mux(packet)
  _,od=render([o],hand['camera_K'][k],renderer);pred=od>0;obs=masks[k,2];rows.append({'source_frame':int(f),'object_visible_mask_iou':float((pred&obs).sum()/max(1,(pred|obs).sum())),'object_camera_z_m':float(obj['object_T_camera'][k,2,3])})
  if int(f) in [80,100,150,200,240,300,324]:cv2.imwrite(str(dest/f'adadex_frame_{f:06d}.jpg'),panel)
  if k%40==0:print('RENDER ADADEX',int(f),flush=True)
 for packet in stream.encode():c.mux(packet)
 c.close()
 (folder/'review_metrics.json').write_text(json.dumps({'frame_count':len(ids),'source_frame_range':[80,324],'fps':30,'object_visible_mask_iou_median':float(np.median([r['object_visible_mask_iou'] for r in rows])),'metrics_are_observation_agreement_not_3D_truth':True,'all_object_poses_from_actual_FoundationPose':True,'no_shared_old_object_track':True,'per_frame':rows,'fixed_3d_view':{'center':center.tolist(),'radius':radius}},indent=2))
 print('Standalone AdaDex reconstruction exported',flush=True)
if __name__=='__main__':main()
