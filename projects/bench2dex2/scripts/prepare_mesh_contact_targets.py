"""Sample real asset triangles for explicitly configured contact hypotheses."""
from __future__ import annotations
import argparse,importlib.util,json
from pathlib import Path
import numpy as np,trimesh
from render_hand_object_meshes import object_parts
from render_asset_mesh import load_parts
from mesh_scene_config import add_scene_args,load_scene,scene_path,contact_phase,provenance,print_dry_run

def run(a):
 scene=load_scene(a.scene_config);asset=scene_path(scene,'asset',a.asset);hands=scene_path(scene,'mano_raw',a.hands)
 track=scene_path(scene,'object_track',a.object);out=scene_path(scene,'contact_targets',a.output)
 paths=dict(asset=asset,mano_raw=hands,object_track=track,output=out)
 if a.dry_run:return print_dry_run(scene,paths,samples=a.samples,seed=a.seed)
 if a.samples<1:raise ValueError('samples must be positive')
 spec=importlib.util.spec_from_file_location('fk_targets',asset/'mechanism.py');fk=importlib.util.module_from_spec(spec);spec.loader.exec_module(fk)
 des=json.loads((asset/'design.json').read_text());parts=load_parts(asset);z=np.load(hands);obj=np.load(track)
 points=[];normals=[];active=[];body_names=[]
 for i in z['frame_indices']:
  if not 0<=i<len(obj['timestamp_s']):raise ValueError(f'Object track missing frame {i}')
  meshes=object_parts(obj,int(i),parts,fk,des);ps=[];ns=[];names=[];flags=[]
  for side in range(2):
   phase=contact_phase(scene,i,side);flags.append(phase is not None)
   if phase is None:
    ps.append(np.zeros((a.samples,3)));ns.append(np.zeros((a.samples,3)));names.append('');continue
   name=phase['body'];selected=[m for body,m in meshes if body==name]
   if not selected:raise ValueError(f'Contact body {name!r} absent from asset')
   mesh=trimesh.util.concatenate(selected);p,f=trimesh.sample.sample_surface(mesh,a.samples,seed=a.seed)
   ps.append(p);ns.append(mesh.face_normals[f]);names.append(name)
  points.append(ps);normals.append(ns);body_names.append(names);active.append(flags)
 out.parent.mkdir(parents=True,exist_ok=True)
 np.savez_compressed(out,frame_indices=z['frame_indices'],points_camera_m=np.array(points,np.float32),
  normals_camera=np.array(normals,np.float32),active=np.array(active,bool),body_names=np.array(body_names))
 report={'method':'Deterministic samples of supplied visual asset triangles in object-track camera space',
  'contact_semantics':'Configured hand/body/frame phases are hypotheses, not observations',
  'inactive_slots':'Zero placeholders, active=false, empty body_name; not contact evidence',
  'samples_per_hand_frame':a.samples,'seed':a.seed,'frames':len(points),
  **provenance(scene,dict(hands=hands,object_track=track,design=asset/'design.json',mechanism=asset/'mechanism.py'),__file__)}
 out.with_suffix('.json').write_text(json.dumps(report,indent=2));print(out)

if __name__=='__main__':
 p=argparse.ArgumentParser(description=__doc__);add_scene_args(p)
 p.add_argument('--asset',type=Path);p.add_argument('--hands',type=Path);p.add_argument('--object',type=Path)
 p.add_argument('--output',type=Path);p.add_argument('--samples',type=int,default=1536);p.add_argument('--seed',type=int,default=2026)
 run(p.parse_args())
