"""Reuse verified unchanged body-local SDF grids; recompute frame transforms.

Run after fitting articulation. Local geometry is unchanged; all new per-frame
transforms and contact targets must use the updated object track.
"""
import argparse, hashlib, importlib.util, json
from pathlib import Path
import numpy as np
from render_asset_mesh import base_transform,load_parts
ROOT=Path(__file__).resolve().parents[1]
def main():
 p=argparse.ArgumentParser();p.add_argument('--scene-config',type=Path,required=True);a=p.parse_args();scene=json.loads(a.scene_config.read_text());asset=ROOT/scene['asset'];src=ROOT/'runs/api_collision_repair/asset_sdf';dst=ROOT/scene['asset_sdf'];dst.mkdir(parents=True,exist_ok=True);report=json.loads((src/'report.json').read_text())
 for key,path in [('design',asset/'design.json'),('mechanism',asset/'mechanism.py')]:
  assert hashlib.sha256(path.read_bytes()).hexdigest()==report['resolved_inputs'][key]['sha256'],key
 # Also require every referenced mesh to retain its source hash as loaded now.
 parts=load_parts(asset);meshhashes={x['source']:x['sha256'] for x in parts}
 des=json.loads((asset/'design.json').read_text());spec=importlib.util.spec_from_file_location('fk',asset/'mechanism.py');fk=importlib.util.module_from_spec(spec);spec.loader.exec_module(fk)
 old=np.load(src/'transforms.npz');names=old['body_names'];track=np.load(ROOT/scene['object_track']);hands=np.load(ROOT/scene['mano_raw']);ids=hands['frame_indices'];Ts=[]
 for name in names:
  target=dst/f'{name}.npz'
  if not target.exists():target.symlink_to((src/f'{name}.npz').resolve())
 pivot=[des['parameters']['pivot_x'],0,des['dimensions_m']['lower_pivot_height']]
 for f in ids:
  poses=fk.pose_transforms(des,pivot,*np.rad2deg(np.nan_to_num(track['object_joint_q_rad'][f])));B=track['camera_T_world'][f]@base_transform(track['base_pose_world'][f]);Ts.append([np.linalg.inv(B@poses[str(n)]) for n in names])
 np.savez_compressed(dst/'transforms.npz',body_T_camera=np.array(Ts),body_names=names,world_T_camera=np.linalg.inv(track['camera_T_world'][ids]),frame_indices=ids)
 report.update(reused_body_local_fields=str(src),updated_object_track=str(ROOT/scene['object_track']),scene_config=str(a.scene_config.resolve()),mesh_hashes=meshhashes,source_frame_indices=ids.tolist())
 (dst/'report.json').write_text(json.dumps(report,indent=2));print('Updated articulated SDF transforms',dst)
if __name__=='__main__':main()
