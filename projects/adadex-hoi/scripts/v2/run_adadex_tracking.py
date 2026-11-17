"""Full AdaDex HOI object branch: real SAM3D mesh -> FoundationPose++.
RGB adaptation supplies inferred metric depth. No old CAD or motion is loaded.
SAM3 video masks supply the 2D tracker observation; original ++ Kalman is active.
"""
from common import *
import json,time,logging,importlib.util
import torch,numpy as np,cv2,trimesh
from scipy.spatial.transform import Rotation
sys.path.insert(0,str(ROOT/'scripts'))
from estimater import FoundationPose,ScorePredictor,PoseRefinePredictor,dr

spec=importlib.util.spec_from_file_location('fp_kalman',ROOT/'third_party/FoundationPose-plus-plus/src/utils/kalman_filter_6d.py');mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod);KalmanFilter6D=mod.KalmanFilter6D

def vec(M):return np.r_[M[:3,3],Rotation.from_matrix(M[:3,:3]).as_euler('xyz')]
def mat(v):
 M=np.eye(4);M[:3,3]=v[:3];M[:3,:3]=Rotation.from_euler('xyz',v[3:]).as_matrix();return M

def main():
 torch.set_num_threads(4);logging.getLogger().setLevel(logging.WARNING);torch.manual_seed(7)
 out=OUT/'adadex/object';out.mkdir(parents=True,exist_ok=True)
 mesh=trimesh.load(OUT/'adadex/sam3d_reference/object_camera.obj',process=False);mesh=mesh.simplify_quadric_decimation(face_count=20000);center=mesh.bounds.mean(0);mesh.vertices-=center;mesh.export(out/'mesh_metric_centered.obj')
 scorer=ScorePredictor();refiner=PoseRefinePredictor();est=FoundationPose(mesh.vertices,mesh.vertex_normals,mesh=mesh,scorer=scorer,refiner=refiner,glctx=dr.RasterizeCudaContext(),debug=0,debug_dir=str(out/'debug'))
 K=np.load(ROOT/'runs/wilor/hands_raw.npz')['camera_K'][0].astype(np.float32);md=np.load(OLD/'runs/official_components_reprocess/sam3/masks.npz');masks=md['masks'];ids=md['frame_indices'];kf=KalmanFilter6D(.05)
 poses=[];raw=[];rows=[];start=time.time()
 for k,f in enumerate(ids):
  bgr=cv2.imread(str(OUT/f'inputs/all_frames/{f:06d}.png'));rgb=cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB);D,valid=depth_metric(int(f));D=np.where(valid,D,0).astype(np.float32);mask=masks[k,2]
  if k==0:
   pose=est.register(K=K,rgb=rgb,depth=D,ob_mask=mask,iteration=10);mean,cov=kf.initiate(vec(pose));bbox=None
  else:
   # Same two-observation correction used in the ++ tracker; a SAM3 mask
   # replaces Cutie's bbox source. Coordinates refer to the centered mesh.
   last=est.pose_last.reshape(-1,4,4)[0]
   mean,cov=kf.update(mean,cov,vec(last.detach().cpu().numpy()))
   yy,xx=np.where(mask)
   if len(xx)>0:
    u=(xx.min()+xx.max())*.5;v=(yy.min()+yy.max())*.5;z=float(last[2,3]);xy=np.array([(u-K[0,2])*z/K[0,0],(v-K[1,2])*z/K[1,1]])
    mean,cov=kf.update_from_xy(mean,cov,xy)
   est.pose_last=torch.tensor(mat(mean[:6])[None],dtype=torch.float32,device='cuda')
   pose=est.track_one(rgb=rgb,depth=D,K=K,iteration=5);mean,cov=kf.predict(mean,cov)
  if not np.isfinite(pose).all():raise ValueError(f'Invalid pose at {f}')
  raw.append(pose.copy());poses.append(pose.copy());rows.append({'source_frame':int(f),'visible_mask_pixels':int(mask.sum()),'seconds_since_start':time.time()-start})
  np.savez_compressed(out/'progress.npz',frame_indices=ids[:k+1],object_T_camera=np.array(poses),camera_K=K)
  if k%20==0:print('ADADEX FP++',int(f),'elapsed',round(time.time()-start,2),flush=True)
 np.savez_compressed(out/'poses_camera.npz',frame_indices=ids,object_T_camera=np.array(poses),camera_K=K)
 (out/'report.json').write_text(json.dumps({'method':'SAM3D metric monocular mesh + FoundationPose++ core + original Kalman6D + SAM3 video-mask 2D observations','full_source_frame_range':[int(ids[0]),int(ids[-1])],'frame_count':len(ids),'mesh_origin_recentered_m':center.tolist(),'est_refine_iter':10,'track_refine_iter':5,'cutie':'replaced by provided SAM3 masks as paper already specifies object masks','no_CAD_or_old_object_trajectory':True,'depth':'MoGe-2 monocular inference, not RGB-D measurement','whole_object_rigid':True,'seconds':time.time()-start,'per_frame':rows},indent=2));print('ADADEX TRACKING DONE',len(ids),flush=True)
if __name__=='__main__':main()
