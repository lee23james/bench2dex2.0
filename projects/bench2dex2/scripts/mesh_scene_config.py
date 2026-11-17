"""Shared explicit mesh-stage scene config; source frame ranges are inclusive.

Flat JSON keys: video, tracker, object_track, annotations, asset, mano_raw,
output_root, contact_phases=[{hand,body,start_frame,end_frame}], keyframes.
Optional outputs: contact_targets, asset_sdf, mano_fitted, render_output.
Relative paths use repository root, or JSON parent when path_base="config".
A new scene config never inherits side-video inputs/phases/frame ranges.
No config preserves the historical side-video defaults in this one place.
"""
from __future__ import annotations
import copy,hashlib,json
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
SIDE_DEFAULTS={
 'video':'data/raw/phone_stand_side.qt','tracker':'outputs/phone_stand_side/hands_temporal.npz',
 'object_track':'runs/reconstruction_components/shared_camera/object_track.npz',
 'annotations':'configs/phone_stand_side_annotations.json','asset':'assets/phone_stand_v5',
 'mano_raw':'runs/hawor_dense150_450/hand_meshes_camera.npz','checkpoint':'weights/hawor/hawor.ckpt',
 'output_root':'runs/reconstruction_components',
 'contact_targets':'runs/reconstruction_components/shared_camera/contact_targets.npz',
 'asset_sdf':'runs/reconstruction_components/shared_camera/asset_sdf',
 'mano_fitted':'runs/reconstruction_components/mano_fitted_data/hand_meshes_camera.npz',
 'render_output':'runs/reconstruction_components/mano_render',
 'contact_phases':[{'hand':'left','body':'base','start_frame':150,'end_frame':426},
                   {'hand':'right','body':'arm','start_frame':189,'end_frame':314},
                   {'hand':'right','body':'tray','start_frame':315,'end_frame':429}],
 'validation_frame_range':[189,429],
 'keyframes':[150,173,210,240,270,300,330,345,360,390,420,450],
 'camera_mismatch':'refit','table_z_m':0.0}

def add_scene_args(parser):
 parser.add_argument('--scene-config',type=Path,help='Explicit scene JSON; replaces side-video inputs and contact phases')
 parser.add_argument('--dry-run',action='store_true',help='Print resolved configuration without reconstruction')

def load_scene(path=None):
 if path is None:
  scene=copy.deepcopy(SIDE_DEFAULTS);scene['_path_base']=str(ROOT);scene['_config_path']=None
 else:
  path=Path(path).resolve();payload=json.loads(path.read_text())
  if not isinstance(payload,dict):raise ValueError('Scene config must be a JSON object')
  scene={'asset':'assets/phone_stand_v5','checkpoint':'weights/hawor/hawor.ckpt',
         'contact_phases':[],'validation_frame_range':None,'keyframes':None,
         'camera_mismatch':'error','table_z_m':0.0}
  scene.update(payload);base=payload.get('path_base','repo')
  if base not in ('repo','config'):raise ValueError('path_base must be repo or config')
  scene['_path_base']=str(ROOT if base=='repo' else path.parent);scene['_config_path']=str(path)
 phases=scene.get('contact_phases',[])
 if not isinstance(phases,list):raise ValueError('contact_phases must be a list; [] disables hypotheses')
 for phase in phases:
  if phase.get('hand') not in ('left','right') or not phase.get('body'):raise ValueError('Contact phase needs hand=left/right and body')
  start,end=phase.get('start_frame'),phase.get('end_frame')
  if not isinstance(start,int) or not isinstance(end,int) or start<0 or end<start:raise ValueError('Inclusive contact start/end must be nonnegative and ordered')
 for i,a in enumerate(phases):
  for b in phases[i+1:]:
   if a['hand']==b['hand'] and max(a['start_frame'],b['start_frame'])<=min(a['end_frame'],b['end_frame']):raise ValueError('Overlapping phases for one hand')
 if scene.get('camera_mismatch') not in ('error','refit'):raise ValueError('camera_mismatch must be error or refit')
 return scene

def scene_path(scene,key,override=None):
 value=override if override is not None else scene.get(key)
 if value is None and key in ('contact_targets','asset_sdf','mano_fitted','render_output'):
  value=scene_path(scene,'output_root')/{'contact_targets':'contact_targets.npz','asset_sdf':'asset_sdf',
        'mano_fitted':'mano_fitted/hand_meshes_camera.npz','render_output':'mano_render'}[key]
 if value is None:raise ValueError(f'Explicit {key!r} path required in scene config or CLI')
 path=Path(value).expanduser()
 return path.resolve() if path.is_absolute() else (Path(scene['_path_base'])/path).resolve()

def contact_phase(scene,frame,side):
 hand=('left','right')[side] if isinstance(side,(int,np.integer)) else side
 return next((p for p in scene.get('contact_phases',[]) if p['hand']==hand and p['start_frame']<=int(frame)<=p['end_frame']),None)

def frame_list(value):
 return None if value is None else [int(f) for f in value.split(',') if f.strip()]

def keypoint_observation_masks(observation,image_size_wh,identity_ambiguous=None,hand_valid=None):
 """Inside-image is necessary for 2D fitting, not proof of physical visibility."""
 observation=np.asarray(observation);width,height=np.asarray(image_size_wh,dtype=float).reshape(2)
 if min(width,height)<=0:raise ValueError('Positive source image_size_wh required')
 if observation.shape[-1]!=2:raise ValueError('Expected (...,keypoints,2) image observations')
 in_frame=np.isfinite(observation).all(-1)&(observation[...,0]>=0)&(observation[...,0]<width)&(observation[...,1]>=0)&(observation[...,1]<height)
 used=in_frame.copy()
 for flag,invert in ((identity_ambiguous,True),(hand_valid,False)):
  if flag is not None:
   flag=np.asarray(flag,bool)
   flag=flag.reshape(flag.shape+(1,)*(used.ndim-flag.ndim))
   used &= ~flag if invert else flag
 return in_frame,used

def visible_mask_gate(xy,mask,tolerance_px=8):
 """Predicted visible-skin support; finite image bounds precede quantization."""
 import cv2
 xy=np.asarray(xy,float);mask=np.asarray(mask,bool);h,w=mask.shape
 if tolerance_px<0:raise ValueError('Nonnegative mask tolerance required')
 support=cv2.dilate(mask.astype(np.uint8),np.ones((2*tolerance_px+1,2*tolerance_px+1),np.uint8))
 inside=np.isfinite(xy).all(-1)&(xy[...,0]>=0)&(xy[...,0]<w)&(xy[...,1]>=0)&(xy[...,1]<h)
 pixels=np.rint(np.nan_to_num(xy,nan=0,posinf=0,neginf=0)).clip(0,max(h,w)).astype(int)
 x=pixels[...,0].clip(0,w-1);y=pixels[...,1].clip(0,h-1)
 return inside&(support[y,x]>0)

def selected_frames(available,*,frames=None,start=None,end=None,stride=1):
 if stride<1:raise ValueError('stride must be positive')
 available=np.asarray(available,dtype=np.int64)
 if len(np.unique(available))!=len(available):raise ValueError('Duplicate input frame indices')
 result=np.sort(available)
 if frames is not None:
  missing=np.setdiff1d(frames,result)
  if len(missing):raise ValueError(f'Requested source frames absent from input: {missing.tolist()}')
  result=result[np.isin(result,frames)]
 if start is not None:result=result[result>=start]
 if end is not None:result=result[result<=end]
 result=result[::stride]
 if not len(result):raise ValueError('No input frames remain after selection')
 return result

def review_frames(available,requested=None,count=7):
 available=np.asarray(available,dtype=np.int64)
 if requested is not None:
  chosen=available[np.isin(available,requested)]
  if len(chosen):return set(map(int,chosen))
 if count<1:return set()
 return set(map(int,available[np.unique(np.rint(np.linspace(0,len(available)-1,min(count,len(available)))).astype(int))]))

def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def provenance(scene,inputs,code):
 return {'scene_config':scene.get('_config_path'),
         'scene_config_sha256':sha(scene['_config_path']) if scene.get('_config_path') else None,
         'resolved_inputs':{k:{'path':str(Path(p).resolve()),'sha256':sha(p)} for k,p in inputs.items() if p is not None and Path(p).is_file()},
         'code':str(Path(code).resolve()),'code_sha256':sha(code),'scene_helper_sha256':sha(__file__),
         'contact_phases':scene.get('contact_phases',[])}

def print_dry_run(scene,paths,**parameters):
 print(json.dumps({'dry_run':True,'scene_config':scene.get('_config_path'),
  'paths':{k:str(v) for k,v in paths.items()},'contact_phases':scene.get('contact_phases',[]),**parameters},indent=2))
