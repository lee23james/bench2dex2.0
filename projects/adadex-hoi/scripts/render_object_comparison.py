"""Two anchor-frame object comparisons. Rotating views are inspection cameras,
not object motion reconstructed from video. Geometry is never image-generated.
"""
import os
os.environ.setdefault('PYOPENGL_PLATFORM','egl');os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
from pathlib import Path
import sys,json
import av,cv2,numpy as np,trimesh,pyrender
ROOT=Path(__file__).resolve().parents[1];OLD=Path('/home/guagua/bench2dex2');sys.path[:0]=[str(OLD/'scripts'),str(OLD/'src'),str(ROOT/'scripts')]
from compare_hoi_methods import geometry
from render_hand_object_meshes import object_parts
from bench2dex2.surface_reconstruction import render_meshes,label
from align_depth import render

def main():
 out=ROOT/'runs/object_review';out.mkdir(parents=True,exist_ok=True);tr,d,fk,parts=geometry();source_renderer=pyrender.OffscreenRenderer(960,540);view=pyrender.OffscreenRenderer(640,360)
 c=av.open(str(out/'sam3d_vs_cad.mp4'),'w');s=c.add_stream('libx264',rate=30);s.width=1280;s.height=844;s.pix_fmt='yuv420p';s.thread_count=4;s.options={'crf':'19','preset':'fast'}
 metrics={};md=np.load(OLD/'runs/official_components_reprocess/sam3/masks.npz')['masks']
 for f in [80,240]:
  p=ROOT/f'runs/sam3d/frame_{f:06d}';new=trimesh.load(p/'object_camera.obj',process=False);new=new.simplify_quadric_decimation(face_count=30000);new.visual.vertex_colors=np.tile([95,197,114,255],(len(new.vertices),1));old=[m for _,m in object_parts(tr,f,parts,fk,d)]
  image=cv2.imread(str(p/'source.png'));K=np.load(p/'layout.npz')['camera_K'];tops=[]
  for n,meshes in [('Previous measured-design CAD',old),('New SAM3D generated object',[new])]:
   rgb,D=render(meshes,K,source_renderer);overlay=image.copy();vis=D>0;overlay[vis]=(.4*image[vis]+.6*rgb[vis]).astype(np.uint8);tops.append(label(cv2.resize(overlay,(640,360)),n,f'Frozen source frame {f} | single-frame object shape'))
   target=md[f-80,2];metrics[str(f)+'/'+n]={'visible_mask_iou':float((vis&target).sum()/max(1,(vis|target).sum()))}
  allpts=np.concatenate([new.vertices]+[m.vertices for m in old]);lo,hi=np.percentile(allpts,[1,99],axis=0);center=(lo+hi)/2;radius=max(.10,float(np.max(hi-lo))*.78)
  for k in range(90):
   yaw=30*np.sin(2*np.pi*k/90);bottoms=[label(render_meshes(mm,view,yaw=yaw,center=center,radius=radius),'Rotating inspection camera','Frozen geometry; this rotation is NOT video-tracked object motion') for mm in [old,[new]]]
   panel=np.vstack([np.hstack(tops),np.hstack(bottoms)])
   for packet in s.encode(av.VideoFrame.from_ndarray(panel,format='bgr24')):c.mux(packet)
   if k==12:cv2.imwrite(str(out/f'object_comparison_{f:06d}.jpg'),panel)
 for packet in s.encode():c.mux(packet)
 c.close();(out/'report.json').write_text(json.dumps({'scope':'2 frozen anchor frames, 3 seconds each, rotating inspection views; no articulated motion tracking','source_frames':[80,240],'fps':30,'frames':180,'shape_postprocessing':'decimation to 30k faces only for preview','observation_agreement':metrics,'caution':'SAM3D generation used the same RGB/mask/depth; IoU is a fit residual, not independent 3D accuracy.'},indent=2))
if __name__=='__main__':main()
