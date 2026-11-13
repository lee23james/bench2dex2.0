"""Compare supplied raw/refined frames using actual asset triangle distances.

Contact phases are explicit hypotheses. Closed-component ray containment is a
partial penetration diagnostic, not collision-free or force validation.
"""
from __future__ import annotations
import argparse,importlib.util,json
from pathlib import Path
import numpy as np,trimesh
from render_hand_object_meshes import object_parts
from render_asset_mesh import load_parts
from mesh_scene_config import add_scene_args,load_scene,scene_path,contact_phase,frame_list,selected_frames,provenance,print_dry_run

def run(a):
 scene=load_scene(a.scene_config);asset=scene_path(scene,'asset',a.asset)
 raw_path=scene_path(scene,'mano_raw',a.raw);fitted_path=scene_path(scene,'mano_fitted',a.fitted)
 track_path=scene_path(scene,'object_track',a.object)
 output=Path(a.output).resolve() if a.output is not None else fitted_path.parent/'alignment_validation.json'
 interval=scene.get('validation_frame_range')
 start=a.start_frame if a.start_frame is not None else (interval[0] if interval else None)
 end=a.end_frame if a.end_frame is not None else (interval[1] if interval else None)
 requested=frame_list(a.frames)
 if a.dry_run:return print_dry_run(scene,dict(asset=asset,raw=raw_path,fitted=fitted_path,object_track=track_path,output=output),start_frame=start,end_frame=end,stride=a.stride,frames=requested)
 design=json.loads((asset/'design.json').read_text())
 spec=importlib.util.spec_from_file_location('alignment_fk',asset/'mechanism.py');fk=importlib.util.module_from_spec(spec);spec.loader.exec_module(fk)
 parts=load_parts(asset);excluded=[]
 for part in parts:
  part['mesh'].merge_vertices()
  if not part['mesh'].is_volume:excluded.append(part['name'])
 track=np.load(track_path);bundles={'raw':np.load(raw_path),'fitted':np.load(fitted_path)}
 common=np.intersect1d(bundles['raw']['frame_indices'],bundles['fitted']['frame_indices'])
 sample=selected_frames(common,frames=requested,start=start,end=end,stride=1 if requested is not None else a.stride)
 indexes={version:{int(frame):i for i,frame in enumerate(z['frame_indices'])} for version,z in bundles.items()}
 records=[];table_z=float(scene.get('table_z_m',0.))
 for idx in sample:
  if not 0<=idx<len(track['timestamp_s']):raise ValueError(f'Object track missing source frame {idx}')
  obj=object_parts(track,int(idx),parts,fk,design);row={'frame_index':int(idx)};inv=np.linalg.inv(track['camera_T_world'][idx])
  for version,z in bundles.items():
   k=indexes[version][int(idx)];row[version]={}
   for side,name in enumerate(['left','right']):
    if not z['valid'][k,side]:row[version][name]={'valid':False};continue
    verts=z['vertices_camera_m'][k,side];j=z['joints_camera_m'][k,side];phase=contact_phase(scene,idx,side)
    faces=z['faces'] if 'faces' in z else bundles['fitted']['faces']
    edges=np.unique(np.sort(np.concatenate([faces[:,[0,1]],faces[:,[1,2]],faces[:,[2,0]]]),axis=1),axis=0)
    verts=np.concatenate([verts,verts[faces].mean(1),verts[edges].mean(1)])
    contact={'contact_hypothesis_active':phase is not None,'contact_hypothesis_body':phase['body'] if phase else None,
             'tip_distances_mm':None,'hypothesis_contact_mm':None}
    if phase is not None:
     chosen=[m for body,m in obj if body==phase['body']]
     if not chosen:raise ValueError(f"Contact body {phase['body']!r} absent from supplied asset")
     target=trimesh.util.concatenate(chosen);_,dist,_=trimesh.proximity.closest_point(target,j[[4,8,12,16,20]])
     contact.update(tip_distances_mm=(dist*1000).tolist(),hypothesis_contact_mm=float((dist.min() if side==0 else dist[:2].mean())*1000))
    penetration=np.zeros(len(verts))
    for (_,mesh),part in zip(obj,parts):
     if not part['mesh'].is_volume:continue
     lo,hi=mesh.bounds;candidate=np.flatnonzero(((verts>=lo)&(verts<=hi)).all(1))
     if not len(candidate):continue
     inside=mesh.contains(verts[candidate]);inside_ids=candidate[inside]
     if len(inside_ids):
      _,depth,_=trimesh.proximity.closest_point(mesh,verts[inside_ids]);penetration[inside_ids]=np.maximum(penetration[inside_ids],depth)
    world=verts@inv[:3,:3].T+inv[:3,3]
    row[version][name]={'valid':True,**contact,
      'surface_samples_inside_closed_asset_parts_gt_1mm':int((penetration>.001).sum()),
      'max_component_penetration_mm':float(penetration.max()*1000),
      'max_below_assumed_table_mm':float(max(0,table_z-world[:,2].min())*1000)}
  records.append(row)
  if len(records)%10==0:print('checked',int(idx),flush=True)
 summary={}
 for version in bundles:
  summary[version]={}
  for name in ['left','right']:
   rows=[r[version][name] for r in records if r[version][name].get('valid')]
   contacts=[r['hypothesis_contact_mm'] for r in rows if r['contact_hypothesis_active']]
   summary[version][name]={'valid_sample_frames':len(rows),'contact_hypothesis_sample_frames':len(contacts),
     'hypothesis_contact_distance_mm_median':float(np.median(contacts)) if contacts else None,
     'max_component_penetration_mm':float(max(r['max_component_penetration_mm'] for r in rows)) if rows else None,
     'sampled_frames_with_gt_3mm_penetration':sum(r['max_component_penetration_mm']>3 for r in rows),
     'max_below_assumed_table_mm':float(max(r['max_below_assumed_table_mm'] for r in rows)) if rows else None}
 report={'sample_frames':len(records),'sample_source_frame_indices':sample.tolist(),'sampling':'Hand vertices + all face centroids + unique edge midpoints; all requested source frames',
  'summary':summary,'records':records,'table_z_m':table_z,
  'inside_test':'Triangle ray containment in each closed welded visual part; maximum component depth, not exact union SDF',
  'closed_parts':len(parts)-len(excluded),'excluded_open_parts':excluded,
  'contact_metric':'Configured phase body; left nearest of five MANO tip locations, right mean thumb/index tip locations; exact nearest triangle surface. These tip entries are mesh-tip vertices in the CheckpointMANO representation, not generic interior joint centres.',
  'limitations':['Dense finite surface sampling on supplied frames; may still miss triangle intersections.','Camera/object/hand scale not independently calibrated.',
    'No self-collision or hand-hand collision test.','Distances do not validate measured contact or forces.','Unknown hook angles use nominal zero for audit geometry.'],
  **provenance(scene,dict(raw=raw_path,fitted=fitted_path,object_track=track_path,design=asset/'design.json',mechanism=asset/'mechanism.py'),__file__)}
 output.parent.mkdir(parents=True,exist_ok=True);output.write_text(json.dumps(report,indent=2));print(json.dumps(summary,indent=2))

if __name__=='__main__':
 p=argparse.ArgumentParser(description=__doc__);add_scene_args(p)
 p.add_argument('--raw',type=Path);p.add_argument('--fitted',type=Path);p.add_argument('--object',type=Path);p.add_argument('--asset',type=Path);p.add_argument('--output',type=Path)
 p.add_argument('--frames',help='Comma-separated source frame indices, all must exist in both bundles')
 p.add_argument('--start-frame',type=int);p.add_argument('--end-frame',type=int);p.add_argument('--stride',type=int,default=3)
 run(p.parse_args())
