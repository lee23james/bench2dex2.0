"""Run actual official layout conversion and hand-anchored scale CLI.
The old object pose/mesh is never used by the new FastSAM3D object branch.
Old hand meshes remain fixed to isolate the requested object replacement.
"""
from common import *
import argparse,subprocess,json,numpy as np
p=argparse.ArgumentParser();p.add_argument('--tracking',type=Path,default=OUT/'fastsam3d');a=p.parse_args();a.tracking=a.tracking.resolve()
combined=a.tracking/'combined_visualization';raw=combined/'layout.json';camera=combined/'layout_camera_frame.json';optimized=combined/'layout_camera_frame_optimized.json';official=OLD/'third_party/do-as-i-do/reconstruction/scripts'
subprocess.run([sys.executable,str(official/'convert_layout_to_camera_frame.py'),'--input',str(raw),'--output',str(camera)],check=True)
# Preserve original source-frame slots. The upstream CLI indexes by source ID.
hands=np.load(OLD/'runs/phone_stand_task_v1/snapshot/hands.npz');data={}
for h,side in enumerate(['left','right']):
 v=np.full((410,778,3),np.nan,np.float32);v[hands['frame_indices']]=hands['vertices_camera_m'][:,h];data[side+'_vertices']=v;data[side+'_faces']=hands['faces_'+side]
np.savez_compressed(OUT/'inputs/frozen_hands_source_indexed.npz',**data)
for f in range(80,325):
 d=OUT/f'inputs/video_segmentation/masks/frame_{f:06d}_masks'
 for side in ['left','right']:
  dst=d/(side+'_hand_0.png')
  if not dst.exists():dst.symlink_to(d/(side+'_hand.png'))
layout=json.loads((OUT/'inputs/video_segmentation/masks/frame_000080_masks/layout.json').read_text());scale=float(layout['objects'][0]['local_to_scene']['scale'][0])
cmd=[sys.executable,str(official/'optimize_translation_scale.py'),'--layout-json',str(camera),'--mesh',str(OUT/'inputs/video_segmentation/masks/frame_000080_masks/stand/stand.obj'),'--scale',str(scale),'--pointmap-dir',str(OUT/'inputs/all_frames'),'--mask-dir',str(OUT/'inputs/video_segmentation/masks'),'--mask-name','stand','--hand-meshes',str(OUT/'inputs/frozen_hands_source_indexed.npz'),'--anchor-hand','left','--ref-frame','80','--output',str(optimized)]
subprocess.run(cmd,check=True)
result=json.loads(optimized.read_text());s=result['translation_scale_optimization']['mesh_scale'];ids=[];poses=[]
from scipy.spatial.transform import Rotation
for entry in result['objects']:
 if 'frame_idx' in entry:f=int(entry['frame_idx'])
 elif 'frame_index' in entry:f=int(entry['frame_index'])
 else:continue
 l=entry['local_to_scene'];q=l['quat_wxyz_camera_frame'];M=np.eye(4);M[:3,:3]=Rotation.from_quat([q[1],q[2],q[3],q[0]]).as_matrix();M[:3,3]=l['translation_camera_frame'];ids.append(f);poses.append(M)
order=np.argsort(ids);np.savez_compressed(a.tracking/'poses_camera.npz',frame_indices=np.array(ids)[order],camera_T_object=np.array(poses)[order],mesh_scale=np.array(s))
(a.tracking/'object_branch_report.json').write_text(json.dumps({'scope':'Real SAM3D generation + FastSAM3D guided pose prediction + official camera conversion and hand-anchored scale alignment','frame_count':len(ids),'source_range':[min(ids),max(ids)],'mesh_scale':s,'anchor_hand':'left','reference_frame':80,'hand_input':'frozen previous hand fit, retained for controlled object-only replacement','no_old_object_geometry_or_motion_used':True,'official_alignment_cmd':cmd,'alignment_records':result['translation_scale_optimization']},indent=2));print('Official FastSAM3D output converted/aligned',len(ids),flush=True)
