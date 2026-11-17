"""Execute the pinned Do As I Do Fast-SAM3D tracker with cached real MoGe maps.
Network, guidance, candidate clustering and SS cache use upstream code; full clip defaults to 3 candidates and 25 diffusion steps.
"""
from common import *
import argparse,json,time,types,hashlib
import torch,numpy as np
from omegaconf import OmegaConf
p=argparse.ArgumentParser();p.add_argument('--end',type=int,default=325);p.add_argument('--samples',type=int,default=3);p.add_argument('--output',type=Path,default=OUT/'fastsam3d');a=p.parse_args()
os.environ['CONDA_PREFIX']='/home/guagua/bench2dex2/.cuda-build';os.environ['LIDRA_SKIP_INIT']='true'
repo=ROOT/'third_party/Fast-SAM3D';sys.path.insert(0,str(repo));setup_dino();torch.set_num_threads(4);torch.manual_seed(7)
import track_object as official
current=[80];load=official.load_image

def image(path):
 try:current[0]=int(Path(path).stem)
 except ValueError:pass
 return load(path)
official.load_image=image
OldInference=official.Inference
class Inference(OldInference):
 def __init__(self,config,*args,**kwargs):
  config.depth_model=None;config.compile_model=False
  super().__init__(config,*args,**kwargs)
  pipeline=self._pipeline;original=pipeline.compute_pointmap
  from sam3d_objects.pipeline.inference_pipeline_pointmap import camera_to_pytorch3d_camera
  def maps(self,image,pointmap=None):
   f=current[0]
   xyz=torch.as_tensor(np.load(OUT/f'inputs/all_frames/{f:06d}_pointmap.npy'),dtype=torch.float32,device='cuda')
   xyz=xyz@camera_to_pytorch3d_camera('cuda').rotation[0]
   result=original(image,pointmap=xyz)
   K=np.load(OUT/f'inputs/all_frames/{f:06d}_intrinsics.npy').copy();K[0]/=960;K[1]/=540
   result['intrinsics']=torch.as_tensor(K,dtype=torch.float32,device='cuda')
   return result
  pipeline.compute_pointmap=types.MethodType(maps,pipeline)
official.Inference=Inference
# Use the exact CLI defaults, followed by official pipeline's tracking parameters.
sys.argv=['track_object.py','--config','checkpoints/hf/pipeline.yaml','--vid_dir',str(OUT/'inputs'),'--object_name','stand','--init_frame','80','--frames',f'80:{a.end}','--output_dir',str(a.output),'--guidance_strength','1','--save_layout','--fix_scale_to_init_frame','--pose_guidance_strength','0.5','--num_pose_samples',str(a.samples),'--scoring_metric','render_iou','--pose_selection','cluster','--cluster_dist_thresh','0.3','--cluster_min_size','3','--cluster_w_rot','1.5','--chain_poses','--post_optimize','--no-enable_shape_icp','--chain_on_diffusion','--enable_ss_cache','--torch_compile','--euler_steps','25','--batch_chunk_size',str(min(a.samples,5)),'--seed','7']
velocity=OUT/'inputs/motion_stats.json'
if velocity.exists():sys.argv+=['--rotvel_json',str(velocity)]
a.output.mkdir(parents=True,exist_ok=True)
identity_paths={'reference_mesh':OUT/'inputs/video_segmentation/masks/frame_000080_masks/stand/stand.obj','reference_layout':OUT/'inputs/video_segmentation/masks/frame_000080_masks/layout.json','velocity':OUT/'inputs/motion_stats.json','tracker_source':repo/'track_object.py'}
identity={'argv':sys.argv,'hashes':{k:hashlib.file_digest(p.open('rb'),'sha256').hexdigest() for k,p in identity_paths.items()}}
identity_file=a.output/'execution_identity.json'
if identity_file.exists() and json.loads(identity_file.read_text())!=identity:
 raise RuntimeError('Resumable output belongs to different inputs/configuration; choose a new output directory.')
identity_file.write_text(json.dumps(identity,indent=2))
(a.output/'execution.json').write_text(json.dumps({'argv':sys.argv,'source':'malik-group/Fast-SAM3D pinned 823d478','pointmaps':'cached actual MoGe-v1 inference; no CAD scaling/poses','torch_compile':True,'camera_fix':'Explicit cached MoGe K: upstream provided-pointmap path inferred focal from already flipped points and swapped focal/shift for installed MoGe API','compile_note':'compile affects execution only; SS acceleration cache enabled','whole_object_rigid':True,'num_pose_samples':a.samples,'sampling_steps':25,'render_mesh_proxy_faces':60000,'shape_guidance_uses_full_mesh':True,'reference_source_frame':80},indent=2))
official.main()
