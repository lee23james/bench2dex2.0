"""Associate visible BootsTAPIR queries with CAD links and fit 2 hinges/contact.

Fixed camera/base gauge, robust image tracks, weak initial-angle prior, temporal
acceleration and hypothesized contact. Association is model based, not truth.
"""
import argparse, importlib.util, json, sys
from pathlib import Path
import cv2, numpy as np, torch, trimesh
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'scripts'))
from render_asset_mesh import load_parts, base_transform

def run():
 p=argparse.ArgumentParser();p.add_argument('--hands',type=Path,default=ROOT/'runs/official_components_reprocess/refined_collision/hand_meshes_camera.npz');p.add_argument('--object-track',type=Path,default=ROOT/'runs/oblique_reconstruction/object/object_track.npz');p.add_argument('--output',type=Path,default=ROOT/'runs/articulated_temporal_reprocess/object');a=p.parse_args();a.output.mkdir(parents=True,exist_ok=True)
 torch.set_num_threads(4);torch.manual_seed(2026)
 old=dict(np.load(a.object_track));tracks=np.load(ROOT/'runs/official_components_reprocess/bootstapir/tracks.npz');masks=np.load(ROOT/'runs/official_components_reprocess/sam3/masks.npz');hands=np.load(a.hands)
 np.testing.assert_allclose(hands['camera_K'],np.broadcast_to(old['camera_K'],hands['camera_K'].shape),atol=1e-4)
 ids=tracks['frame_indices'];assert np.array_equal(ids,hands['frame_indices'])
 des=json.loads((ROOT/'assets/phone_stand_v5/design.json').read_text());spec=importlib.util.spec_from_file_location('fk',ROOT/'assets/phone_stand_v5/mechanism.py');fk=importlib.util.module_from_spec(spec);spec.loader.exec_module(fk)
 parts=load_parts(ROOT/'assets/phone_stand_v5');names=['base','arm','tray'];meshes={n:trimesh.util.concatenate([p['mesh'] for p in parts if p['body']==n]) for n in names}
 pivot=np.array([des['parameters']['pivot_x'],0,des['dimensions_m']['lower_pivot_height']]);anchor=int(tracks['anchor_source_frame']);ak=int(np.flatnonzero(ids==anchor)[0]);K=old['camera_K'];K=K if K.ndim==2 else K[anchor]
 def poses(frame):
  local=fk.pose_transforms(des,pivot,*np.rad2deg(np.nan_to_num(old['object_joint_q_rad'][frame])))
  B=old['camera_T_world'][frame]@base_transform(old['base_pose_world'][frame]);return {n:B@local[n] for n in names}
 mats=poses(anchor);records=[];camera_meshes={}
 for n in names:
  mesh=meshes[n].copy();mesh.apply_transform(mats[n]);camera_meshes[n]=mesh
 for point in np.flatnonzero(tracks['point_class']==2):
  xy=tracks['tracks_xy'][point,ak];hits=[]
  for dx,dy in [(0,0),(-3,0),(3,0),(0,-3),(0,3),(-6,0),(6,0),(0,-6),(0,6)]:
   ray=np.linalg.inv(K)@np.r_[xy+[dx,dy],1.]
   for b,n in enumerate(names):
    loc,_,_=camera_meshes[n].ray.intersects_location(np.zeros((1,3)),ray[None],multiple_hits=True)
    if len(loc):
     hit=loc[np.argmin(loc[:,2])];hits.append((abs(dx)+abs(dy),hit[2],b,hit))
  if not hits:records.append({'point':int(point),'accepted':False,'reason':'no CAD ray hit within 6 pixels'});continue
  off,depth,b,hit=min(hits,key=lambda x:(x[0],x[1]));local=(np.linalg.inv(mats[names[b]])@np.r_[hit,1])[:3]
  records.append({'point':int(point),'accepted':True,'body':names[b],'body_index':b,'local_xyz_m':local.tolist(),'anchor_pixel_offset':off})
 valid=[r for r in records if r['accepted']];assert len(valid)>=4,'Not enough CAD-associated points'
 print('CAD associations:',{n:sum(r['body']==n for r in valid) for n in names},flush=True)
 (a.output/'associations.json').write_text(json.dumps(records,indent=2))
 oldq=old['object_joint_q_rad'][ids,:2];q=torch.nn.Parameter(torch.tensor(oldq,dtype=torch.float32));shift=torch.nn.Parameter(torch.zeros((len(ids),2,3)))
 T=torch.tensor(np.stack([old['camera_T_world'][f]@base_transform(old['base_pose_world'][f]) for f in ids]),dtype=torch.float32)
 def ry(v):
  c,s=torch.cos(v),torch.sin(v);z=torch.zeros_like(v);o=torch.ones_like(v);return torch.stack([c,z,s,z,o,z,-s,z,c],-1).reshape(-1,3,3)
 def transform(q):
  Ra=ry(-q[:,0]-np.deg2rad(des['kinematics']['lower_fold_elevation_deg']));Rt=Ra@ry(np.pi-q[:,1]);zero=torch.zeros((len(ids),3));pa=torch.tensor(pivot,dtype=torch.float32).expand(len(ids),3);pt=pa+Ra@torch.tensor([des['dimensions_m']['axis_distance'],0,0],dtype=torch.float32)
  return [torch.eye(3).expand(len(ids),3,3),Ra,Rt],[zero,pa,pt]
 def camera(local,b,q):
  R,P=transform(q);x=(R[b]@local[...,None]).squeeze(-1)+P[b];return (T[:,:3,:3]@x[...,None]).squeeze(-1)+T[:,:3,3]
 # Check that the differentiable mechanism agrees with the supplied CAD FK.
 with torch.no_grad():
  for b,n in enumerate(names):
   x=camera(torch.zeros((len(ids),3)),b,q).numpy();expected=np.array([poses(int(f))[n][:3,3] for f in ids]);assert np.max(np.abs(x-expected))<1e-6,n
 contacts=[]
 for k,f in enumerate(ids):
  for s,b in [(0,0),(1,2)]:
   if not (85<=f<=309 if s==0 else 95<=f<=309):continue
   tips=hands['joints_camera_m'][k,s,[4,8,12,16,20] if s==0 else [4,8]]
   mat=poses(int(f))[names[b]];inv=np.linalg.inv(mat);localtips=trimesh.transform_points(tips,inv);localnear,distance,_=trimesh.proximity.closest_point(meshes[names[b]],localtips);near=trimesh.transform_points(localnear,mat)
   selections=[int(np.argmin(distance))] if s==0 else range(2)
   for j in selections:
    if distance[j]<.025:contacts.append((k,s,b,tips[j],(np.linalg.inv(mat)@np.r_[near[j],1])[:3]))
 def tensor(x):return torch.tensor(x,dtype=torch.float32)
 obs=tensor(tracks['tracks_xy']);confidence=tensor(tracks['confidence']);good=tracks['visibility'].copy();mask_array=masks['masks']
 for t in range(len(ids)):
  xy=np.rint(tracks['tracks_xy'][:,t]).astype(int);inside=(xy[:,0]>=0)&(xy[:,0]<960)&(xy[:,1]>=0)&(xy[:,1]<540);hit=np.zeros(len(xy),bool);hit[inside]=mask_array[t,2,xy[inside,1],xy[inside,0]];good[:,t]&=hit
 weights=confidence*tensor(good);Ktorch=tensor(K);opt=torch.optim.Adam([q,shift],lr=.002);prior=tensor(oldq);history=[]
 def evaluate():
  residual=[];ws=[]
  for r in valid:
   xyz=camera(tensor(r['local_xyz_m']).expand(len(ids),3),r['body_index'],q);uvw=xyz@Ktorch.T;uv=uvw[:,:2]/uvw[:,2:3].clamp_min(.05);residual.append((uv-obs[r['point']])/5);ws.append(weights[r['point']])
  residual=torch.stack(residual);ws=torch.stack(ws);repro=(torch.nn.functional.smooth_l1_loss(residual,torch.zeros_like(residual),reduction='none').sum(-1)*ws).sum()/ws.sum().clamp_min(1)
  contact=q.sum()*0
  for b in [0,2]:
   group=[c for c in contacts if c[2]==b]
   ks=torch.tensor([c[0] for c in group]);ss=torch.tensor([c[1] for c in group])
   # Compute just selected per-frame points with the same batched FK.
   R,P=transform(q);lp=tensor([c[4] for c in group]);xyz=(R[b][ks]@lp[...,None]).squeeze(-1)+P[b][ks];xyz=(T[ks,:3,:3]@xyz[...,None]).squeeze(-1)+T[ks,:3,3]
   diff=tensor([c[3] for c in group])+shift[ks,ss]-xyz;contact=contact+(diff/.005).square().mean()
  acceleration=(q[2:]-2*q[1:-1]+q[:-2]).square().mean()/np.deg2rad(.4)**2
  edge=((q[[0,-1]]-prior[[0,-1]])/np.deg2rad(2)).square().mean()
  loss=repro+.2*((q-prior)/np.deg2rad(12)).square().mean()+.5*acceleration+.5*edge+.25*contact+.2*(shift/.003).square().mean()+.2*((shift[2:]-2*shift[1:-1]+shift[:-2])/.001).square().mean()
  return loss,repro,contact
 best=float('inf');bestq=None;bests=None
 for it in range(501):
  loss,repro,contact=evaluate()
  if not torch.isfinite(loss):raise ValueError('Nonfinite articulated fit')
  if float(loss.detach())<best:best=float(loss.detach());bestq=q.detach().clone();bests=shift.detach().clone()
  if it%100==0:history.append({'iteration':it,'loss':float(loss),'track_loss':float(repro),'contact_loss':float(contact)});print(history[-1],flush=True)
  if it<500:
   opt.zero_grad();loss.backward();opt.step()
   with torch.no_grad():
    q[:,0].clamp_(0,np.deg2rad(des['kinematics']['lower_opening_limit_deg']));q[:,1].clamp_(0,np.deg2rad(des['kinematics']['upper_opening_limit_deg']));shift.clamp_(-.005,.005)
 with torch.no_grad():q.copy_(bestq);shift.copy_(bests)
 def diagnostics(qvalues):
  result={}
  with torch.no_grad():
   for b,n in enumerate(names):
    errors=[]
    for r in valid:
     if r['body_index']!=b:continue
     xyz=camera(tensor(r['local_xyz_m']).expand(len(ids),3),b,qvalues);uvw=xyz@Ktorch.T;uv=uvw[:,:2]/uvw[:,2:3].clamp_min(.05);e=(uv-obs[r['point']]).norm(dim=-1).numpy();errors.extend(e[good[r['point']]].tolist())
    result[n]={'visible_residual_count':len(errors),'median_p95_error_px':np.percentile(errors,[50,95]).tolist() if errors else None}
  return result
 track_diagnostics={'initial':diagnostics(prior),'fitted':diagnostics(q)}
 xyz_all=[];uv_all=[]
 with torch.no_grad():
  for r in valid:
   xyz=camera(tensor(r['local_xyz_m']).expand(len(ids),3),r['body_index'],q);uvw=xyz@Ktorch.T;xyz_all.append(xyz.numpy());uv_all.append((uvw[:,:2]/uvw[:,2:3].clamp_min(.05)).numpy())
 selected=np.array([r['point'] for r in valid])
 np.savez_compressed(a.output/'cad_projected_tracks.npz',points_camera_m=np.array(xyz_all),projected_xy_px=np.array(uv_all),observed_xy_px=tracks['tracks_xy'][selected],visibility=good[selected],confidence=tracks['confidence'][selected],frame_indices=ids,source_point_ids=selected,body_names=np.array([r['body'] for r in valid]),local_xyz_m=np.array([r['local_xyz_m'] for r in valid]))
 fitted=q.detach().numpy();out=dict(old);out['object_joint_q_rad']=old['object_joint_q_rad'].copy();out['object_joint_q_rad'][ids,:2]=fitted
 out['tapir_optimized_frames']=ids;out['tapir_observation_counts']=np.array([int(good[[r['point'] for r in valid],t].sum()) for t in range(len(ids))]);out['tapir_inferred']=out['tapir_observation_counts']<2
 # The legacy evidence/errors remain explicitly source evidence, not fit diagnostics.
 np.savez_compressed(a.output/'object_track.npz',**out)
 np.savez_compressed(a.output/'contact_translation_proposal.npz',frame_indices=ids,hand_translation_delta_m=shift.detach().numpy())
 report={'association':records,'history':history,'track_diagnostics':track_diagnostics,'body_counts':{n:sum(r['body']==n for r in valid) for n in names},'median_joint_change_deg':np.median(np.abs(np.rad2deg(fitted-oldq)),axis=0).tolist(),'max_joint_change_deg':np.max(np.abs(np.rad2deg(fitted-oldq)),axis=0).tolist(),'contact_pairs':len(contacts),'limitations':['Fixed estimated camera/base and CAD dimensions.','Correspondences inferred from anchor-frame CAD ray intersections.','Hooks excluded.','Contact nearest surfaces and phase labels are hypotheses.','Sparse visibility cannot prove hidden articulation.','Legacy feature diagnostics refer to source track; no claim of held-out accuracy.']}
 (a.output/'report.json').write_text(json.dumps(report,indent=2));print('DONE',a.output,flush=True)
if __name__=='__main__':run()
