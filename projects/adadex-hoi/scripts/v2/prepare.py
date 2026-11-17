from common import *
import numpy as np,cv2,json,os
from PIL import Image
OUT.mkdir(parents=True,exist_ok=True);vid=OUT/'inputs';frames=vid/'all_frames';frames.mkdir(parents=True,exist_ok=True);mroot=vid/'video_segmentation/masks';mroot.mkdir(parents=True,exist_ok=True)
z=np.load(OLD/'runs/official_components_reprocess/sam3/masks.npz');masks=z['masks'];ids=z['frame_indices']
for k,f in enumerate(ids):
 source=OLD/f'runs/hoi_method_comparison/pointmaps/{f:06d}.png';dest=frames/f'{f:06d}.png'
 if not dest.exists():dest.symlink_to(source)
 folder=mroot/f'frame_{f:06d}_masks';folder.mkdir(exist_ok=True)
 for h,name in enumerate(['left_hand','right_hand','stand']):
  path=folder/(name+'.png')
  if not path.exists():Image.fromarray(masks[k,h].astype(np.uint8)*255).save(path)
 # Store plain camera-coordinate MoGe-v1 pointmaps with original names.
 for suffix in ['_pointmap.npy','_intrinsics.npy']:
  p=frames/f'{f:06d}{suffix}'
  if not p.exists():p.symlink_to(OLD/f'runs/hoi_method_comparison/pointmaps/{f:06d}{suffix}')
# Use the already executed official BootsTAPIR observations to compute its SVD velocity.
t=np.load(OLD/'runs/official_components_reprocess/bootstapir/tracks.npz');print('TAPIR FIELDS',[(k,t[k].shape) for k in t.files])
(OUT/'input_manifest.json').write_text(json.dumps({'video':str(OLD/'data/raw/phone_stand_oblique.mov'),'frames':ids.tolist(),'masks':'shared previously executed SAM3 masks','depth_fast':'actual cached official MoGe-v1 per frame, no CAD scaling','depth_adadex':'MoGe-2 monocular metric prediction, linear interpolation of 3-frame cache','rigid_assumption':'whole object, no articulated CAD or reference motion supplied','intrinsics':'shared fixed monocular estimate for AdaDex; per-frame MoGe intrinsics retained for official FastSAM3D'},indent=2))
print('Prepared',len(ids),'source frames',flush=True)
