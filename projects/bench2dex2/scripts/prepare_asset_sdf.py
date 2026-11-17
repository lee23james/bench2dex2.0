"""Coarse differentiable collision fields from explicit closed asset triangles."""
from __future__ import annotations
import argparse,importlib.util,json
from pathlib import Path
import numpy as np,trimesh
from render_asset_mesh import load_parts,base_transform
from mesh_scene_config import add_scene_args,load_scene,scene_path,provenance,print_dry_run

def run(a):
 scene=load_scene(a.scene_config);asset=scene_path(scene,'asset',a.asset)
 track_path=scene_path(scene,'object_track',a.object);hands_path=scene_path(scene,'mano_raw',a.hands);out=scene_path(scene,'asset_sdf',a.output)
 if a.dry_run:return print_dry_run(scene,dict(asset=asset,object_track=track_path,mano_raw=hands_path,output=out),spacing_m=a.spacing,padding_m=a.padding)
 if a.spacing<=0 or a.padding<0:raise ValueError('spacing must be positive and padding nonnegative')
 parts=load_parts(asset);design=json.loads((asset/'design.json').read_text())
 spec=importlib.util.spec_from_file_location('sdf_fk',asset/'mechanism.py');fk=importlib.util.module_from_spec(spec);spec.loader.exec_module(fk)
 track=np.load(track_path);hands=np.load(hands_path);out.mkdir(parents=True,exist_ok=True);excluded=[]
 for part in parts:
  part['mesh'].merge_vertices()
  if not part['mesh'].is_volume:excluded.append(part['name'])
 names=list(fk.BODY_NAMES)
 for name in names:
  solids=[p['mesh'] for p in parts if p['body']==name and p['mesh'].is_volume]
  if not solids:raise ValueError(f'No closed visual components for SDF body {name!r}')
  joined=trimesh.util.concatenate(solids);lo,hi=joined.bounds+np.array([[-a.padding],[a.padding]])
  count=np.ceil((hi-lo)/a.spacing).astype(int)+1
  z,y,x=np.meshgrid(np.linspace(lo[2],hi[2],count[2]),np.linspace(lo[1],hi[1],count[1]),np.linspace(lo[0],hi[0],count[0]),indexing='ij')
  queries=np.stack([x,y,z],-1).reshape(-1,3);sdf=np.full(len(queries),-.1)
  for mesh in solids:
   lower,upper=mesh.bounds;near=((queries>=lower-.01)&(queries<=upper+.01)).all(1);rows=np.flatnonzero(near);q=queries[near]
   _,distance,_=trimesh.proximity.closest_point(mesh,q)
   within=((q>=lower)&(q<=upper)).all(1);inside=np.zeros(len(q),bool);inside[within]=mesh.contains(q[within])
   sdf[rows]=np.maximum(sdf[rows],np.where(inside,distance,-distance))
  np.savez_compressed(out/f'{name}.npz',sdf_m=sdf.reshape(z.shape).astype(np.float32),lo=lo,hi=hi)
  print(name,'grid',z.shape,'inside cells',int((sdf>0).sum()),flush=True)
 transforms=[];pivot=[design['parameters']['pivot_x'],0,design['dimensions_m']['lower_pivot_height']]
 for idx in hands['frame_indices']:
  if not 0<=idx<len(track['timestamp_s']):raise ValueError(f'Object track missing frame {idx}')
  poses=fk.pose_transforms(design,pivot,*np.rad2deg(np.nan_to_num(track['object_joint_q_rad'][idx])))
  camera=track['camera_T_world'][idx];base=base_transform(track['base_pose_world'][idx])
  transforms.append([np.linalg.inv(camera@base@poses[name]) for name in names])
 np.savez_compressed(out/'transforms.npz',body_T_camera=np.array(transforms),body_names=np.array(names),
  world_T_camera=np.linalg.inv(track['camera_T_world'][hands['frame_indices']]),frame_indices=hands['frame_indices'])
 report={'spacing_target_m':a.spacing,'padding_m':a.padding,'positive_inside':True,'excluded_nonvolume_parts':excluded,
  'method':'Maximum closed-component signed triangle distances in body-local coordinates; negative outside',
  'limitations':['Grid may miss thin details; use exact triangle checks after fitting.','Unknown hooks use nominal zero for collision geometry.'],
  **provenance(scene,dict(hands=hands_path,object_track=track_path,design=asset/'design.json',mechanism=asset/'mechanism.py'),__file__)}
 (out/'report.json').write_text(json.dumps(report,indent=2))

if __name__=='__main__':
 p=argparse.ArgumentParser(description=__doc__);add_scene_args(p)
 p.add_argument('--asset',type=Path);p.add_argument('--object',type=Path);p.add_argument('--hands',type=Path);p.add_argument('--output',type=Path)
 p.add_argument('--spacing',type=float,default=.002);p.add_argument('--padding',type=float,default=.008)
 run(p.parse_args())
