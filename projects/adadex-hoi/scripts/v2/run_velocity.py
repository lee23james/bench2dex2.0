from common import *
import json,importlib.util
import imageio_ffmpeg,mediapy
mediapy.set_ffmpeg(imageio_ffmpeg.get_ffmpeg_exe())
import torch,numpy as np
sys.path.insert(0,str(OLD/'third_party/do-as-i-do/reconstruction/modules/tapnet'))
spec=importlib.util.spec_from_file_location('official_tapir_velocity',OLD/'third_party/do-as-i-do/reconstruction/scripts/tapir_velocity_tracking.py');m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
import av
def decode_video(path):
 with av.open(path) as c:return np.stack([f.to_ndarray(format='rgb24') for f in c.decode(video=0)])
m.media.read_video=decode_video
torch.set_num_threads(4);torch.manual_seed(7);np.random.seed(7)
model=m.load_model(str(OLD/'weights/remaining_hoi/bootstapir_checkpoint_v2.pt'),torch.device('cuda'))
stats=m.compute_perframe_motion_stats(str(OLD/'data/raw/phone_stand_oblique.mov'),str(OUT/'inputs/video_segmentation/masks'),'stand.png',model,torch.device('cuda'),num_points=20,resize_hw=(256,256),threshold=.5,min_visible=5,save_dir=None)
print('KEYS',stats.keys(),flush=True)
rows=[]
for f in range(80,324):
 r=stats['rotation_vel'][f];rows.append({'frame':f,'rotation_deg':float(np.degrees(r)) if np.isfinite(r) else 0.,'num_visible':int(stats['num_visible'][f]),'valid':bool(np.isfinite(r))})
(OUT/'inputs/motion_stats.json').write_text(json.dumps(rows,indent=2));np.savez_compressed(OUT/'inputs/velocity_arrays.npz',**stats);print('Official pairwise resampled BootsTAPIR velocity complete',len(rows),flush=True)
