"""Run FoundationPose++'s estimator on the SAM3D folded object (15 frames).
Full articulated tracking is deliberately not inferred from this rigid smoke test.
"""
from pathlib import Path
import sys,os,json,time,logging
ROOT=Path(__file__).resolve().parents[1];OLD=Path('/home/guagua/bench2dex2')
sys.path.insert(0,str(ROOT/'scripts'))
import torch,numpy as np,cv2,trimesh,av,pyrender
from estimater import FoundationPose,ScorePredictor,PoseRefinePredictor,dr
from align_depth import depth_at,render

def main():
 torch.set_num_threads(4);logging.getLogger().setLevel(logging.WARNING)
 out=ROOT/'runs/foundationpose_rigid_pilot';out.mkdir(parents=True,exist_ok=True)
 mesh=trimesh.load(ROOT/'runs/sam3d/frame_000080/object_camera.obj',process=False)
 # Simplification is for tracking cost, not regeneration or CAD substitution.
 mesh=mesh.simplify_quadric_decimation(face_count=20000)
 scorer=ScorePredictor();refiner=PoseRefinePredictor();ctx=dr.RasterizeCudaContext();est=FoundationPose(mesh.vertices,mesh.vertex_normals,mesh=mesh,scorer=scorer,refiner=refiner,glctx=ctx,debug=0,debug_dir=str(out/'debug'))
 md=np.load(OLD/'runs/official_components_reprocess/sam3/masks.npz');masks=md['masks'];K=np.load(ROOT/'runs/wilor/hands_raw.npz')['camera_K'][0]
 cap=cv2.VideoCapture(str(OLD/'data/raw/phone_stand_oblique.mov'));poses=[];start=time.time();renderer=pyrender.OffscreenRenderer(960,540);c=av.open(str(out/'rigid_pilot.mp4'),'w');stream=c.add_stream('libx264',rate=30);stream.width=960;stream.height=540;stream.pix_fmt='yuv420p';stream.thread_count=4;stream.options={'crf':'18'};rows=[]
 for f in range(80,95):
  cap.set(cv2.CAP_PROP_POS_FRAMES,f);ok,bgr=cap.read();assert ok;rgb=cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB);D,valid,*_=depth_at(f,K);D=np.where(valid,D,0).astype(np.float32);mask=masks[f-80,2]
  if f==80:pose=est.register(K=K,rgb=rgb,depth=D,ob_mask=mask,iteration=5)
  else:pose=est.track_one(rgb=rgb,depth=D,K=K,iteration=2)
  assert np.isfinite(pose).all();poses.append(pose);posed=mesh.copy();posed.apply_transform(pose);rr,rd=render([posed],K,renderer);visible=rd>0;overlay=bgr.copy();overlay[visible]=(.45*bgr[visible]+.55*rr[visible]).astype(np.uint8)
  cv2.putText(overlay,'SAM3D + FoundationPose++ core | rigid 15-frame pilot',(15,25),cv2.FONT_HERSHEY_SIMPLEX,.65,(20,60,230),2,cv2.LINE_AA)
  for packet in stream.encode(av.VideoFrame.from_ndarray(overlay,format='bgr24')):c.mux(packet)
  iou=(visible&mask).sum()/max(1,(visible|mask).sum());rows.append({'frame':f,'mask_iou':float(iou)});cv2.imwrite(str(out/f'frame_{f:06d}.jpg'),overlay);print('FP++ PILOT',f,'IoU',iou,flush=True)
 for packet in stream.encode():c.mux(packet)
 c.close();cap.release();np.savez_compressed(out/'poses_camera.npz',frame_indices=np.arange(80,95),object_T_camera=np.array(poses),camera_K=K)
 (out/'report.json').write_text(json.dumps({'scope':'15-frame rigid whole-object test only; no hinge motion or full-video success claimed','estimator':'FoundationPose core vendored in FoundationPose-plus-plus, original register/track_one','2d_tracking':'shared SAM3 masks, Cutie/Qwen/amodal modules not run','kalman_filter':False,'mesh':'actual SAM3D frame80, simplified to20k faces','depth':'monocular MoGe-2 interpolated; not sensor RGB-D','frame_range':[80,94],'fps':30,'seconds':time.time()-start,'metrics':rows},indent=2))
if __name__=='__main__':main()
