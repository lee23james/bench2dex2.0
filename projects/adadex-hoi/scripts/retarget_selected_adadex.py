"""AdaDex Appendix D inspired interaction-mesh kinematic preview, not RL."""
import os
os.environ.setdefault('MUJOCO_GL','egl')
os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
import sys,json,hashlib,time
from pathlib import Path
import numpy as np
import mujoco
from scipy.spatial import Delaunay
from scipy.spatial.transform import Rotation
from scipy.optimize import least_squares
ROOT=Path('/home/guagua/adadex-hoi');OLD=Path('/home/guagua/bench2dex2');SNAP=ROOT/'runs/accepted_right_v1/snapshot';OUT=ROOT/'runs/accepted_right_v1/adadex_retarget'
sys.path[:0]=[str(OLD/'scripts'),str(OLD/'src')]
import phone_stand_contact as adapter
import importlib.util
import xml.etree.ElementTree as ET
import trimesh

def load_parts(asset):
 tree=ET.parse(asset/'generated/phone_stand.xml').getroot();meshes={x.get('name'):asset/'generated/meshes'/x.get('file') for x in tree.findall('asset/mesh')};parts=[]
 for b in tree.findall('.//body'):
  for g in b.findall('geom'):
   if g.get('type')!='mesh' or g.get('group','0')=='3':continue
   m=trimesh.load(meshes[g.get('mesh')],force='mesh',process=False)
   if g.get('pos'):m.apply_translation(np.fromstring(g.get('pos'),sep=' '))
   parts.append({'body':b.get('name'),'mesh':m})
 return parts

def object_parts(track,f,parts,fk,design):
 q=np.nan_to_num(track['object_joint_q_rad'][f]);local=fk.pose_transforms(design,[design['parameters']['pivot_x'],0,design['dimensions_m']['lower_pivot_height']],*np.rad2deg(q));B=np.eye(4);B[:3,:3]=Rotation.from_quat(track['base_pose_world'][f,3:]).as_matrix();B[:3,3]=track['base_pose_world'][f,:3];out=[]
 for p in parts:
  m=p['mesh'].copy();m.apply_transform(track['camera_T_world'][f]@B@local[p['body']]);out.append((p['body'],m))
 return out

def sha(p):return hashlib.file_digest(Path(p).open('rb'),'sha256').hexdigest()

def main():
 OUT.mkdir(parents=True,exist_ok=True);start=time.time()
 manifest=json.loads((SNAP/'manifest.json').read_text());assert all(sha(SNAP/x['file'])==x['sha256'] for x in manifest['files'])
 hands=dict(np.load(SNAP/'hands.npz'));track=dict(np.load(SNAP/'object_track.npz'));ids=hands['frame_indices'];W=np.linalg.inv(track['camera_T_world'][ids]);human=np.einsum('khjc,kdc->khjd',hands['joints_camera_m'],W[:,:3,:3])+W[:,None,None,:3,3]
 ref={'ids':ids,'time':np.arange(len(ids))/30,'joints':human,'S':np.eye(4),'base':track['base_pose_world'][ids],'object_q':track['object_joint_q_rad'][ids,:2]}
 # Reuse only the installed robot and articulated scene builder, not its old IK.
 adapter.SNAP=SNAP;adapter.OUT=OUT;adapter.read_reference=lambda:ref
 model=adapter.build_scene(False)
 contract=json.loads((OUT/'fixed.contract.json').read_text());contract.update({'physical_rollout':False,'object_qpos_runtime_writes':len(ids),'object_motion':'Prescribed original hinges for kinematic reference preview, not contact-driven'});(OUT/'fixed.contract.json').write_text(json.dumps(contract,indent=2))
 data=mujoco.MjData(model);mujoco.mj_forward(model,data)
 for side in adapter.SIDES:adapter.seed_wrist(model,data,ref,0,side)
 qa,va=adapter.joints_for_actuators(model);qa=np.asarray(qa);va=np.asarray(va)
 assert model.nq==model.nv and len(qa)==56
 jointids=model.actuator_trnid[:,0];bounds=model.jnt_range[jointids];lo,hi=bounds[:,0]+1e-7,bounds[:,1]-1e-7
 names=[[side+'_wrist']+[f'{side}_{finger}_{level}' for finger in adapter.FINGERS for level in ['mcp','pip','dip','tip']] for side in adapter.SIDES]
 sites=np.array([[model.site(n).id for n in row] for row in names]);objqa=[model.joint(n).qposadr[0] for n in ['lower_hinge','upper_hinge']]
 parts=load_parts(SNAP/'asset');design=json.loads((SNAP/'asset/design.json').read_text());spec=importlib.util.spec_from_file_location('retarget_fk',SNAP/'asset/mechanism.py');fk=importlib.util.module_from_spec(spec);spec.loader.exec_module(fk)
 # Fixed, spatially distributed original object vertices selected per body.
 anchor_ids={}
 for body in ['base','arm','tray']:
  meshes=[p['mesh'] for p in parts if p['body']==body];v=np.concatenate([m.vertices for m in meshes]);chosen=[int(np.argmax(v[:,2]))]
  for _ in range(19):
   dist=np.linalg.norm(v[:,None]-v[chosen][None],axis=-1).min(1);chosen.append(int(dist.argmax()))
  anchor_ids[body]=chosen
 q=np.clip(data.qpos[qa],lo,hi);scales=np.array([.1 if '_pos_' in model.joint(int(j)).name else 1. for j in jointids]);speed=np.array([.5 if '_pos_' in model.joint(int(j)).name else 4. if '_rot_' in model.joint(int(j)).name else 6. for j in jointids]);rows=[];trajectory=[];actuals=[];anchorlog=[]
 geoms=[g for g in range(model.ngeom) if model.geom_group[g]==1 and int(model.geom_type[g])==int(mujoco.mjtGeom.mjGEOM_MESH)]
 localverts=[];localfaces=[];geometry_side=[]
 for g in geoms:
  meshid=model.geom_dataid[g];vadr,nv=model.mesh_vertadr[meshid],model.mesh_vertnum[meshid];fadr,nf=model.mesh_faceadr[meshid],model.mesh_facenum[meshid]
  localverts.append(model.mesh_vert[vadr:vadr+nv].copy());localfaces.append(model.mesh_face[fadr:fadr+nf].copy());geometry_side.append(0 if model.geom(g).name.startswith('left') else 1)
 poses=[];sizes=[]
 for k,f in enumerate(ids):
  data.qpos[objqa]=ref['object_q'][k]
  objects=object_parts(track,int(f),parts,fk,design);anchors=[]
  for body,chosen in anchor_ids.items():
   v=np.concatenate([m.vertices for b,m in objects if b==body]);v=v@W[k,:3,:3].T+W[k,:3,3];anchors.extend(v[chosen])
  anchors=np.asarray(anchors);reference=np.vstack([human[k].reshape(42,3),anchors]);N=len(reference)
  tetra=Delaunay(reference,qhull_options='QJ').simplices;adj=np.zeros((N,N))
  for simplex in tetra:
   for a in simplex:
    for b in simplex:
     if a!=b:adj[a,b]=1/max(np.linalg.norm(reference[a]-reference[b]),.005)
  lap=np.eye(N)-adj/adj.sum(1,keepdims=True);targetlap=lap@reference
  weights=np.full((2,21),.45);weights[:,0]=2.5;weights[:,[4,8,12,16,20]]=1.5;weights=weights.reshape(42)
  previous=q.copy();cached=[None,None,None]
  def compute(x):
   if cached[0] is not None and np.array_equal(x,cached[0]):return cached[1],cached[2]
   data.qpos[qa]=x;mujoco.mj_forward(model,data);pos=data.site_xpos[sites.ravel()].copy();J=np.zeros((42,3,len(qa)))
   jp=np.zeros((3,model.nv));jr=np.zeros_like(jp)
   for i,s in enumerate(sites.ravel()):mujoco.mj_jacSite(model,data,jp,jr,int(s));J[i]=jp[:,va]
   P=np.vstack([pos,anchors]);res=np.concatenate([((lap@P-targetlap)*140).ravel(),((pos-human[k].reshape(42,3))*weights[:,None]*100).ravel(),.04*(x-previous)/scales])
   jac=np.concatenate([(np.einsum('ij,jcv->icv',lap[:,:42],J)*140).reshape(-1,len(qa)),(J*weights[:,None,None]*100).reshape(-1,len(qa)),np.diag(.04/scales)],axis=0)
   cached[:]=[x.copy(),res,jac];return res,jac
  frame_lo=lo if k==0 else np.maximum(lo,previous-speed/30)
  frame_hi=hi if k==0 else np.minimum(hi,previous+speed/30)
  solution=least_squares(lambda x:compute(x)[0],q,jac=lambda x:compute(x)[1],bounds=(frame_lo,frame_hi),max_nfev=240 if k==0 else 120,ftol=1e-6,xtol=1e-6,gtol=1e-5)
  q=solution.x;data.qpos[qa]=q;mujoco.mj_forward(model,data);actual=data.site_xpos[sites].copy();actuals.append(actual);trajectory.append(data.qpos.copy());anchorlog.append(anchors)
  pose=np.tile(np.eye(4),(len(geoms),1,1));pose[:,:3,:3]=data.geom_xmat[geoms].reshape(-1,3,3);pose[:,:3,3]=data.geom_xpos[geoms];poses.append(pose)
  # Proxy contact distances are logged, never used to fabricate object motion.
  depths=[-float(c.dist)*1000 for c in data.contact if (int(model.geom_contype[c.geom1])==2 and int(model.geom_contype[c.geom2]) in [4,8]) or (int(model.geom_contype[c.geom2])==2 and int(model.geom_contype[c.geom1]) in [4,8])]
  rows.append({'source_frame':int(f),'nfev':int(solution.nfev),'solver_success':bool(solution.success),'tip_error_mm_by_hand':(np.linalg.norm(actual[:,[4,8,12,16,20]]-human[k,:, [4,8,12,16,20],:].reshape(2,5,3),axis=-1)*1000).tolist(),'all_link_error_mm_mean':float(np.linalg.norm(actual-human[k],axis=-1).mean()*1000),'mesh_laplacian_error_mm_rms':float(np.sqrt(np.mean((lap@np.vstack([actual.reshape(42,3),anchors])-targetlap)**2))*1000),'robot_object_proxy_overlap_mm':max([0.]+depths)})
  if k%25==0:print('INTERACTION RETARGET',int(f),rows[-1]['all_link_error_mm_mean'],flush=True)
 actuals=np.asarray(actuals);trajectory=np.asarray(trajectory);error=np.linalg.norm(actuals-human,axis=-1)*1000
 # The explicit index operation avoids NumPy mixed advanced-index ordering.
 for k,row in enumerate(rows):row['tip_error_mm_by_hand']=error[k][:,[4,8,12,16,20]].tolist()
 np.savez_compressed(OUT/'retarget.npz',frame_indices=ids,qpos=trajectory,human_links_world_m=human,robot_links_world_m=actuals,object_anchors_world_m=np.asarray(anchorlog),robot_qpos_indices=qa,object_q=ref['object_q'])
 robot={'poses_world':np.asarray(poses),'geom_sides':np.array(geometry_side)}
 for i,(v,f) in enumerate(zip(localverts,localfaces)):robot[f'vertices_{i}']=v;robot[f'faces_{i}']=f
 np.savez_compressed(OUT/'robot_geometry.npz',**robot)
 ratio=float((np.abs(np.diff(trajectory[:,qa],axis=0))*30/speed).max());assert ratio<=1.00001
 assert np.isfinite(trajectory).all() and (trajectory[:,qa]>=lo-1e-8).all() and (trajectory[:,qa]<=hi+1e-8).all()
 report={'method':'AdaDex Appendix D interaction-mesh-inspired kinematic retargeting implementation','robot':'existing Sharpa bimanual floating hands,56 controlled DoFs; no arms','frames':len(ids),'source_hands_sha256':sha(SNAP/'hands.npz'),'source_snapshot':str(SNAP),'geometry_changed':False,'official_author_implementation':False,'policy_trained':False,'physical_rollout':False,'object_motion':'original reference hinges prescribed only for kinematic preview; not robot-contact-driven','mapping':names,'objective':{'interaction_mesh':'Delaunay on42 MANO nodes+60 fixed object surface anchors; inverse-distance normalized graph Laplacian, weight140/m','position':'21 mapped robot landmarks/hand; weight45/m, wrist250/m,tips150/m','temporal':'0.04 joint residual; translation scale0.1m, other joints1rad','bounds':'original robot joint ranges'},'tip_error_mm_median_by_hand':np.median(error[:,:,[4,8,12,16,20]],axis=(0,2)).tolist(),'tip_error_mm_p95_by_hand':np.percentile(error[:,:,[4,8,12,16,20]],95,axis=(0,2)).tolist(),'max_robot_object_proxy_overlap_mm':max(r['robot_object_proxy_overlap_mm'] for r in rows),'joint_limits_passed':True,'seconds':time.time()-start,'records':rows,'limitations':['Paper Appendix D does not publish objective weights/solver; graph weighting and regularization here are explicit implementation choices.','This kinematic motion is reference initialization, not AdaDex TrackEnv/GenEnv policy execution.','Collision-free tracking and stand manipulation success have not been established.']}
 report.update({'speed_limits':{'translation_m_s':.5,'wrist_rad_s':4,'finger_rad_s':6,'maximum_limit_ratio':ratio,'passed':True},'solver_nonconverged_frames':sum(not r['solver_success'] for r in rows),'solver_max_nfev_per_frame':120,'solver_first_frame_max_nfev':240})
 (OUT/'report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2));assert all(sha(SNAP/x['file'])==x['sha256'] for x in manifest['files']);print(json.dumps({k:v for k,v in report.items() if k not in ['records','mapping']},ensure_ascii=False,indent=2))

if __name__=='__main__':main()
