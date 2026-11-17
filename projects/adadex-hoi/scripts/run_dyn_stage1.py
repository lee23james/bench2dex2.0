"""Actual upstream Dyn-HaMR RootOptimizer on WiLoR initialization.
Static camera adapter supplies equivalent rigid root transforms of frozen MANO
surfaces. WiLoR's own projected keypoints are used as its 2D observations.
No Stage 2/3, HMP, SLAM, or finger-pose refinement is run.
"""
import os
os.environ.setdefault('PYOPENGL_PLATFORM','egl');os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
from pathlib import Path
import sys,json,time,types,contextlib
import numpy as np,torch
from scipy.spatial.transform import Rotation
from omegaconf import OmegaConf
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'third_party/Dyn-HaMR/dyn-hamr'))
from optim.optimizers import RootOptimizer
from geometry.rotation import batch_rodrigues
from util.logger import Logger

class Params(torch.nn.Module):
 def __init__(self,t,K):
  super().__init__();self.trans=torch.nn.Parameter(t.clone().contiguous());self.root_orient=torch.nn.Parameter(torch.zeros_like(t).contiguous());self.K=K
 def set_require_grads(self,names):
  for n,p in self.named_parameters():p.requires_grad=n in names
 def get_cameras(self):
  B,T=self.trans.shape[:2];R=torch.eye(3,device='cuda')[None,None].expand(B,T,3,3);t=torch.zeros_like(self.trans)
  return R,t,self.K[:,[0,1],[0,1]],self.K[:,:2,2]

class Scene(torch.nn.Module):
 def __init__(self,z):
  super().__init__();t=torch.tensor(z['translation'].transpose(1,0,2),device='cuda');self.params=Params(t,torch.tensor(z['camera_K'],device='cuda'))
  self.register_buffer('vlocal',torch.tensor(z['vertices_camera_m'].transpose(1,0,2,3),device='cuda')-t[:,:,None]);self.register_buffer('jlocal',torch.tensor(z['joints_camera_m'].transpose(1,0,2,3),device='cuda')-t[:,:,None]);self.body_model=types.SimpleNamespace(faces_tensor=torch.tensor(z['faces_right'].astype(np.int64),device='cuda'))
 def pred_params_mano(self,is_right):
  R=batch_rodrigues(self.params.root_orient.reshape(-1,3)).reshape(*self.params.root_orient.shape[:-1],3,3)
  v=torch.einsum('btij,btnj->btni',R,self.vlocal)+self.params.trans[:,:,None];j=torch.einsum('btij,btnj->btni',R,self.jlocal)+self.params.trans[:,:,None]
  return {'vertices':v,'verts3d':v,'joints3d':j,'joints3d_op':j}

def main():
 torch.set_num_threads(4);torch.manual_seed(7);out=ROOT/'runs/dyn_stage1';out.mkdir(parents=True,exist_ok=True)
 Logger.init(str(out/'upstream_optimizer.log'));z=dict(np.load(ROOT/'runs/wilor/hands_raw.npz'));model=Scene(z).cuda();j=model.pred_params_mano(None)['joints3d'].detach();K=model.params.K
 uv=j[...,:2]/j[...,2:3]*K[None,:,None,[0,1],[0,1]]+K[None,:,None,:2,2]
 obs={'is_right':torch.tensor([0,1],device='cuda')[:,None].expand(2,len(z['frame_indices'])),'joints2d':torch.cat([uv,torch.ones_like(uv[...,:1])],-1),'vis_mask':torch.ones(j.shape[:2],device='cuda')}
 cfg=OmegaConf.load(ROOT/'third_party/Dyn-HaMR/dyn-hamr/confs/optim.yaml')['optim'];weights=[{k:float(v[stage]) for k,v in cfg.loss_weights.items()} for stage in range(3)]
 optimizer=RootOptimizer(model,weights,**dict(cfg.options));start=time.time();history=[]
 for i in range(int(cfg.root.num_iters)):
  optimizer.cur_step=i;optimizer.optim_step(obs,i);history.append(float(optimizer.cur_loss))
  if i%10==0:print('DYN STAGE1',i,optimizer.cur_loss,flush=True)
 with torch.no_grad():
  pred=model.pred_params_mano(None);z['vertices_camera_m']=pred['vertices'].cpu().numpy().transpose(1,0,2,3);z['joints_camera_m']=pred['joints3d'].cpu().numpy().transpose(1,0,2,3);z['translation']=model.params.trans.cpu().numpy().transpose(1,0,2);delta=model.params.root_orient.cpu().numpy().transpose(1,0,2)
 D=Rotation.from_rotvec(delta.reshape(-1,3)).as_matrix().reshape(len(delta),2,3,3);S=np.diag([-1,1,1]);canon=D.copy();canon[:,0]=S@D[:,0]@S;z['global_orient']=canon[:,:,None]@z['global_orient'];z['stage1_root_rotation_delta_rad']=delta
 np.savez_compressed(out/'hands_stage1.npz',**z)
 np.testing.assert_array_equal(z['hand_pose'],np.load(ROOT/'runs/wilor/hands_raw.npz')['hand_pose'])
 (out/'report.json').write_text(json.dumps({'method':'Upstream Dyn-HaMR RootOptimizer + RootLoss, static-camera rigid root adapter','iterations':int(cfg.root.num_iters),'loss_weights':weights[0],'input':'official WiLoR output','keypoint_observations':'WiLoR own projected 3D keypoints (not independent ground truth or ViTPose); adapter variation from authors unpublished integration','finger_pose_and_shape_unchanged':True,'unused_BMC_constructor':'lazy initialization because official Stage 1 bio weight is zero; no loss objective change','root_rotation_delta_deg_median_p95':np.percentile(np.linalg.norm(delta,axis=-1)*180/np.pi,[50,95]).tolist(),'loss_history':history,'seconds':time.time()-start},indent=2))
if __name__=='__main__':main()
