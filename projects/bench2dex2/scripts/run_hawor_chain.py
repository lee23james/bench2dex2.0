"""Execute pinned upstream HaWoR stages in a dedicated environment/run folder.

Uses actual detector, official independent MANO, upstream temporal network,
masked DROID/Metric3D and infiller. No substitutions for CUDA operators.
"""
import argparse, os, sys, json
from pathlib import Path
import cv2,numpy as np,torch
ROOT=Path(__file__).resolve().parents[1];REPO=ROOT/'third_party/do-as-i-do/reconstruction/modules/HaWoR';OUT=ROOT/'runs/articulated_temporal_reprocess/hawor'
# Chumpy's official MANO pickle depends on removed NumPy aliases.
for key,value in [('bool',bool),('int',int),('float',float),('complex',complex),('object',object),('str',str),('unicode',str)]:
 if key not in np.__dict__:setattr(np,key,value)
os.chdir(REPO);sys.path.insert(0,str(REPO));os.environ.setdefault('TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD','1')
torch.set_num_threads(4)

def main():
 global OUT
 p=argparse.ArgumentParser();p.add_argument('stage',choices=['detect','inference','slam','infiller','export']);p.add_argument('--output',type=Path,default=OUT);p.add_argument('--camera-config',type=Path);a=p.parse_args();OUT=a.output.resolve();OUT.mkdir(parents=True,exist_ok=True)
 camera=json.loads(a.camera_config.resolve().read_text()) if a.camera_config else None
 focal=float(camera['selected_constant_focal_px']) if camera else 757.166
 if camera:
  state_path=OUT/'camera_input.json'
  if state_path.exists():assert json.loads(state_path.read_text())==camera,'Refuse camera change in an existing HaWoR cache'
  else:state_path.write_text(json.dumps(camera,indent=2))
 if camera:torch.manual_seed(2026);np.random.seed(2026)
 frames=OUT/'extracted_images';frames.mkdir(exist_ok=True)
 if not (frames/'0409.png').exists():
  cap=cv2.VideoCapture(str(ROOT/'data/raw/phone_stand_oblique.mov'));i=0
  while True:
   ok,im=cap.read()
   if not ok:break
   cv2.imwrite(str(frames/f'{i:04d}.png'),im);i+=1
  cap.release();assert i==410,i
 args=argparse.Namespace(video_path=str(frames),checkpoint=str(REPO/'weights/hawor/checkpoints/hawor.ckpt'),infiller_weight=str(REPO/'weights/hawor/checkpoints/infiller.pt'),img_focal=focal,static_camera=False)
 start,end=0,410;trackdir=OUT/f'tracks_{start}_{end}'
 if a.stage=='detect':
  from scripts.scripts_test_video.detect_track_video import detect_track_video
  detect_track_video(args)
  original=trackdir/'upstream_model_tracks.npy'
  raw=np.load(original if original.exists() else trackdir/'model_tracks.npy',allow_pickle=True).item()
  if not original.exists():np.save(original,raw)
  # Upstream motion estimation groups tracklets by handedness. Supply dense,
  # stable IDs, preserving the raw detector output for auditing.
  from scipy.optimize import linear_sum_assignment
  byframe={f:[] for f in range(end)}
  for tid,trk in raw.items():
   for det in trk:byframe[int(det['frame'])].append(det)
  masks=np.load(ROOT/'runs/official_components_reprocess/sam3/masks.npz');mask_array=masks['masks'];mapping={int(f):k for k,f in enumerate(masks['frame_indices'])};canonical={0:[],1:[]};counts=[0,0]
  for f in range(end):
   dets=byframe[f];assign={}
   if dets:
    cost=np.zeros((2,len(dets)))
    for s in range(2):
     for k,det in enumerate(dets):
      box=det['det_box'][0,:4];same=int(det['det_handedness'][0])==s;score=.4*same
      if f in mapping:
       m=mask_array[mapping[f],s];x0,y0,x1,y1=np.rint(box).astype(int);x0,x1=np.clip([x0,x1],0,960);y0,y1=np.clip([y0,y1],0,540);intersection=m[y0:y1,x0:x1].sum();score+=intersection/max(1,m.sum()+(x1-x0)*(y1-y0)-intersection)
      cost[s,k]=-score
    rr,cc=linear_sum_assignment(cost)
    assign={int(s):dets[k] for s,k in zip(rr,cc) if cost[s,k]<-.15}
   for s in range(2):
    if s in assign:
     d=dict(assign[s]);d['det_handedness']=np.array([s]);counts[s]+=1
    else:d={'frame':f,'det':False,'det_box':np.zeros((1,5)),'det_handedness':np.array([s])}
    canonical[s].append(d)
  np.save(trackdir/'model_tracks.npy',canonical);(OUT/'detection_report.json').write_text(json.dumps({'source_frames':410,'detected_counts':counts,'method':'Upstream detector/track followed by stable anatomical IDs with SAM3 box overlap association; no substitution of detector boxes'},indent=2));print('DETECTED',counts,flush=True)
 elif a.stage=='inference':
  from scripts.scripts_test_video.hawor_video import hawor_motion_estimation
  chunks,focal=hawor_motion_estimation(args,start,end,str(OUT));np.save(trackdir/'mesh_model_masks.npy',np.load(trackdir/'model_masks.npy'));print('INFERENCE DONE',flush=True)
 elif a.stage=='slam':
  # Mask the articulated moving stand as well as hands so its motion does not
  # masquerade as camera motion in the background SLAM estimate.
  mask_path=trackdir/'model_masks.npy';original=trackdir/'upstream_model_masks.npy'
  if not mask_path.exists():
   # SAM3 enables camera estimation to run while the mesh renderer builds.
   mask=np.zeros((410,540,960),bool);dets=np.load(trackdir/'model_tracks.npy',allow_pickle=True).item()
   for trk in dets.values():
    for d in trk:
     if d['det']:
      x0,y0,x1,y1=np.rint(d['det_box'][0,:4]).astype(int);x0,x1=np.clip([x0,x1],0,960);y0,y1=np.clip([y0,y1],0,540);mask[d['frame'],y0:y1,x0:x1]=True
   np.save(mask_path,mask)
  mesh_source=trackdir/'mesh_model_masks.npy'
  mask=np.load(mesh_source if mesh_source.exists() else (original if original.exists() else mask_path))
  if not original.exists():np.save(original,mask)
  seg=np.load(ROOT/'runs/official_components_reprocess/sam3/masks.npz');mask[seg['frame_indices']] |= seg['masks'].any(1);np.save(mask_path,mask)
  from scripts.scripts_test_video.hawor_slam import hawor_slam
  hawor_slam(args,start,end);print('SLAM DONE',flush=True)
 elif a.stage=='infiller':
  import joblib
  from scripts.scripts_test_video.hawor_video import hawor_infiller
  chunks=joblib.load(trackdir/'frame_chunks_all.npy')
  result=hawor_infiller(args,start,end,chunks,static_camera=False)
  torch.save({'trans':result[0],'rot':result[1],'hand_pose':result[2],'betas':result[3],'valid':result[4]},OUT/'infiller_result.pt');print('INFILLER DONE',flush=True)
 else:
  from hawor.utils.process import run_mano,run_mano_left
  from hawor.utils.rotation import angle_axis_to_rotation_matrix
  from lib.eval_utils.custom_utils import load_slam_cam
  d=torch.load(OUT/'infiller_result.pt',map_location='cpu',weights_only=False)
  Rwc,twc,_,_=load_slam_cam(str(OUT/'SLAM/hawor_slam_w_scale_0_410.npz'))
  old=dict(np.load(ROOT/'runs/oblique_reconstruction/hawor_raw/hand_meshes_camera.npz'));ids=old['frame_indices'];vertices=[];joints=[]
  for s,name in enumerate(['left','right']):
   root=d['rot'][s,ids];pose=d['hand_pose'][s,ids];trans=d['trans'][s,ids];beta=d['betas'][s,ids]
   world=(run_mano_left if s==0 else run_mano)(trans[None],root[None],pose[None],betas=beta[None]);v=world['vertices'][0].cpu();j=world['joints'][0].cpu();v=torch.einsum('nij,nvj->nvi',Rwc[ids],v)+twc[ids,None];j=torch.einsum('nij,nvj->nvi',Rwc[ids],j)+twc[ids,None]
   rot=angle_axis_to_rotation_matrix(root.reshape(-1,3))[:,:3,:3];rot=Rwc[ids]@rot;hp=angle_axis_to_rotation_matrix(pose.reshape(-1,3))[:,:3,:3].reshape(len(ids),15,3,3);rots=torch.cat([rot[:,None],hp],1).numpy()
   # Convert independent-left MANO rotations to the canonical-right contract.
   if s==0:
    M=np.diag([-1.,1,1]);rots=M@rots@M
   old[f'{name}_rotmat_canonical_right']=rots.astype('float32');old[f'{name}_betas']=beta.numpy();old[f'{name}_vertices_camera_m']=v.numpy();old[f'{name}_joints_camera_m']=j.numpy();vertices.append(v.numpy());joints.append(j.numpy())
  # Export exact independently generated surfaces separately; conversion to the
  # optimizer contract is verified by the later canonical MANO roundtrip.
  old['vertices_camera_m']=np.stack(vertices,1);old['joints_camera_m']=np.stack(joints,1)
  if camera:
   common_K=np.array(camera['camera_K_opencv'],np.float32)
   old['camera_K']=np.broadcast_to(common_K,(len(ids),3,3)).copy()
   old['camera_K_used']=np.broadcast_to(common_K,(len(ids),2,3,3)).copy()
   camera_samples=np.load(camera['camera_estimates_npz'])
   raw=np.repeat(np.eye(3,dtype=np.float32)[None],len(ids),0)
   for r,c in [(0,0),(1,1),(0,2),(1,2)]:raw[:,r,c]=np.interp(ids,camera_samples['frame_indices'],camera_samples['intrinsics_opencv_px'][:,r,c])
   old['camera_K_interpolated_moge']=raw
   old['camera_estimator']=np.array(camera['model'])
   old['bundle_contract']=np.array('New camera-dependent HaWoR inference/SLAM/infiller and independent MANO export; detector/legacy auxiliary fields are not new 3D measurements.')
  K=old['camera_K']
  for s,name in enumerate(['left','right']):
   for kind in ['vertices','joints']:
    uv=np.einsum('nij,nvj->nvi',K,old[f'{name}_{kind}_camera_m']);old[f'{name}_{kind}_image_xy_px']=uv[...,:2]/uv[...,2:3]
  uv=np.einsum('nij,nsvj->nsvi',K,old['joints_camera_m']);old['joints_image_xy_px']=uv[...,:2]/uv[...,2:3]
  np.savez_compressed(OUT/'upstream_meshes_camera.npz',**old)
  # The optimizer uses a canonical right-hand LBS representation with mirrored
  # left geometry. Preserve independently generated upstream surfaces above,
  # and explicitly regenerate this separate adapter bundle with constant shape.
  sys.path.insert(0,str(ROOT/'scripts'))
  from infer_hawor_mesh import CheckpointMANO,load_official_state,project
  mano=CheckpointMANO(load_official_state(ROOT/'weights/hawor/hawor.ckpt')).cpu()
  differences={};vs=[];js=[]
  for s,name in enumerate(['left','right']):
   beta=np.repeat(np.median(old[f'{name}_betas'],axis=0)[None],len(ids),axis=0);rot=torch.tensor(old[f'{name}_rotmat_canonical_right']);shape=torch.tensor(beta,dtype=torch.float32)
   with torch.inference_mode():local=mano(global_orient=rot[:,:1],hand_pose=rot[:,1:],betas=shape)
   mirror=np.array([-1,1,1] if s==0 else [1,1,1]);v=local.vertices.numpy()*mirror;j=local.joints.numpy()*mirror
   trans=old[f'{name}_joints_camera_m'][:,0]-j[:,0];v+=trans[:,None];j+=trans[:,None]
   differences[name]=float(np.max(np.linalg.norm(v-old[f'{name}_vertices_camera_m'],axis=-1)))
   old[f'{name}_betas']=beta;old[f'{name}_translation_camera_m']=trans.astype('float32');old[f'{name}_vertices_camera_m']=v.astype('float32');old[f'{name}_joints_camera_m']=j.astype('float32');old[f'{name}_vertices_image_xy_px']=project(v,K);old[f'{name}_joints_image_xy_px']=project(j,K);vs.append(v);js.append(j)
  old['vertices_camera_m']=np.stack(vs,1).astype('float32');old['joints_camera_m']=np.stack(js,1).astype('float32');old['valid']=np.isfinite(old['vertices_camera_m']).all((2,3));old['joints_image_xy_px']=np.stack([old[f'{n}_joints_image_xy_px'] for n in ['left','right']],1)
  np.savez_compressed(OUT/'hand_meshes_camera.npz',**old)
  (OUT/'export_report.json').write_text(json.dumps({'source':'Upstream detector -> HaWoR motion estimation -> masked DROID/Metric3D -> infiller -> independent MANO','source_frame_indices':ids.tolist(),'canonical_adapter_max_vertex_difference_m':differences,'adapter':'Median shape per hand; canonical-right mirrored left; camera wrist aligned to upstream output','limitations':['Independent MANO surfaces are retained separately.','Adapter changes shape to enforce constant identity shape.','Filled hands outside observed frames are predictions.']},indent=2));print('EXPORTED independent MANO and canonical adapter',differences,flush=True)
if __name__=='__main__':main()
