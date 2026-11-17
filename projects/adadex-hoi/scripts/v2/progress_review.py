"""Visual QA on actual completed Fast frames; never substituted into final run."""
from common import *
import torch,trimesh
os.environ['CONDA_PREFIX']='/home/guagua/bench2dex2/.cuda-build';sys.path.insert(0,str(ROOT/'third_party/Fast-SAM3D'))
import track_object as t
folder=OUT/'progress_review';folder.mkdir(exist_ok=True);mroot=str(OUT/'inputs/video_segmentation/masks');results={80:t.load_frame_result_from_layout(mroot,'stand',80)}
for f in [100,150,160,240]:
 p=OUT/f'fastsam3d/per_frame/{f:06d}.pt'
 if p.exists():results[f]=torch.load(p,map_location='cpu',weights_only=False)
mp=OUT/'inputs/video_segmentation/masks/frame_000080_masks/stand/stand.obj';mesh=trimesh.load(mp,process=False)
t.save_combined_visualization(str(folder),str(mp),'stand',results,list(results),mesh)
print('Actual progress QA frames',list(results),flush=True)
