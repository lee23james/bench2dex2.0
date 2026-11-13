"""Independent SAM2 mask agreement on reviewed frames; masks are not ground truth."""
import os;os.environ.setdefault('PYOPENGL_PLATFORM','egl')
import json,sys,importlib.util
from pathlib import Path
import numpy as np,trimesh,pyrender
from render_hand_object_meshes import source_render,object_parts
from render_asset_mesh import load_parts
root=Path(__file__).resolve().parents[1];os.chdir(root)
after_path=sys.argv[1] if len(sys.argv)>1 else 'runs/left_hand_stability/temporal/hand_meshes_camera.npz'
output_path=sys.argv[2] if len(sys.argv)>2 else 'runs/left_hand_stability/silhouette_check.json'
track=np.load('runs/oblique_reconstruction/object/object_track.npz');asset=root/'assets/phone_stand_v5';design=json.loads((asset/'design.json').read_text());spec=importlib.util.spec_from_file_location('fk',asset/'mechanism.py');fk=importlib.util.module_from_spec(spec);spec.loader.exec_module(fk);parts=load_parts(asset)
a=np.load('runs/group_meeting_20261112/oblique/masks.npz');print(a.files,flush=True);masks=a['masks'];renderer=pyrender.OffscreenRenderer(960,540);records=[]
for frame in [100,112,116,122,140,170,220,230,234,240,270,300]:
 row={'frame':frame}
 for label,path in [('before','runs/api_collision_repair/contact_refined/hand_meshes_camera.npz'),('after',after_path)]:
  z=np.load(path);k=int(np.flatnonzero(z['frame_indices']==frame)[0]);hands=[trimesh.Trimesh(z['vertices_camera_m'][k,s],z['faces_'+name],process=False) for s,name in enumerate(['left','right'])];obj=[m for _,m in object_parts(track,frame,parts,fk,design)];_,depth=source_render(hands+obj,z['camera_K'][k],renderer);_,leftdepth=source_render(hands[:1],z['camera_K'][k],renderer);pred=(leftdepth>0)&(leftdepth<=depth+1e-5);target=masks[frame,0];row[label]=float((pred&target).sum()/max(1,(pred|target).sum()))
 records.append(row)
renderer.delete();out={'metric':'Visible rendered left-hand silhouette IoU against propagated SAM2 (not annotated ground truth)','records':records,'mean_before':float(np.mean([r['before'] for r in records])),'mean_after':float(np.mean([r['after'] for r in records]))};Path(output_path).write_text(json.dumps(out,indent=2));print(out)
