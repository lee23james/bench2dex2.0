from common import *
import torch,numpy as np,json,trimesh
from omegaconf import OmegaConf
from hydra.utils import instantiate
from PIL import Image
setup_dino();torch.set_num_threads(4)
# Actual Do As I Do SAM3D generator, with its MoGe-v1 pointmap input.
from sam3d_objects.pipeline.inference_pipeline_pointmap import camera_to_pytorch3d_camera
cfgpath=ROOT/'third_party/sam-3d-objects/checkpoints/hf/pipeline.yaml';cfg=OmegaConf.load(cfgpath);cfg.workspace_dir=str(cfgpath.parent);cfg.depth_model=None;cfg.compile_model=False;cfg.rendering_engine='pytorch3d'
pipeline=instantiate(cfg)
f=80;folder=OUT/'inputs/video_segmentation/masks'/f'frame_{f:06d}_masks';target=folder/'stand';target.mkdir(exist_ok=True)
image=np.array(Image.open(OUT/f'inputs/all_frames/{f:06d}.png').convert('RGB'));mask=np.array(Image.open(folder/'stand.png'))>0
xyz=torch.tensor(np.load(OUT/f'inputs/all_frames/{f:06d}_pointmap.npy'),device='cuda',dtype=torch.float32);xyz=xyz@camera_to_pytorch3d_camera('cuda').rotation[0]
rgba=np.concatenate([image,mask[...,None].astype(np.uint8)*255],-1)
with torch.inference_mode():r=pipeline.run(rgba,None,7,with_mesh_postprocess=False,with_texture_baking=False,with_layout_postprocess=True,use_vertex_color=True,pointmap=xyz)
r['glb'].export(target/'stand.obj');r['glb'].export(target/'stand.glb')
K=np.load(OUT/f'inputs/all_frames/{f:06d}_intrinsics.npy');Kn=K.copy();Kn[0]/=960;Kn[1]/=540
layout={'objects':[{'mesh_obj':'stand.obj','local_to_scene':{'translation':r['translation'][0].cpu().tolist(),'quat_wxyz':r['rotation'][0].cpu().tolist(),'scale':r['scale'][0].cpu().tolist()}}],'intrinsics_normalized':{'fx_norm':float(Kn[0,0]),'fy_norm':float(Kn[1,1]),'cx_norm':float(Kn[0,2]),'cy_norm':float(Kn[1,2])}}
(folder/'layout.json').write_text(json.dumps(layout,indent=2));torch.save({k:r[k].cpu() for k in ['translation','rotation','scale']},target/'layout_params.pt')
print('Reference SAM3D mesh exported',target,flush=True)
