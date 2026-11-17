"""Run the actual SAM3D object generator, with supplied monocular geometry.
A whole-stand single-frame shape is a rigid diagnostic, not an articulated track.
"""
import os
os.environ['LIDRA_SKIP_INIT']='true';os.environ['ATTN_BACKEND']='sdpa';os.environ['SPARSE_ATTN_BACKEND']='sdpa'
from pathlib import Path
import sys,json,argparse,time
ROOT=Path(__file__).resolve().parents[1];OLD=Path('/home/guagua/bench2dex2')
sys.path[:0]=[str(ROOT/'third_party/sam-3d-objects'),str(ROOT/'scripts')]
import torch,numpy as np,cv2,trimesh
from omegaconf import OmegaConf
from hydra.utils import instantiate
from pytorch3d.transforms import quaternion_to_matrix
from sam3d_objects.data.dataset.tdfy.transforms_3d import compose_transform
from sam3d_objects.pipeline.inference_pipeline_pointmap import camera_to_pytorch3d_camera

def main():
 p=argparse.ArgumentParser();p.add_argument('--frame',type=int,default=80);p.add_argument('--seed',type=int,default=7);p.add_argument('--output',type=Path,default=None);a=p.parse_args()
 torch.set_num_threads(4);out=a.output if a.output is not None else ROOT/f'runs/sam3d/frame_{a.frame:06d}';out.mkdir(parents=True,exist_ok=True)
 original_hub=torch.hub.load
 def local_dino(repo_or_dir,model,*args,**kwargs):
  if 'dinov2' in repo_or_dir:
   kwargs.pop('source',None);kwargs['pretrained']=False
   net=original_hub(str(ROOT/'third_party/dinov2'),model,*args,source='local',**kwargs)
   state=torch.load(ROOT/'weights/dinov2/dinov2_vitl14_reg4_pretrain.pth',map_location='cpu',weights_only=True,mmap=True);net.load_state_dict(state);return net
  return original_hub(repo_or_dir,model,*args,**kwargs)
 torch.hub.load=local_dino
 config=ROOT/'third_party/sam-3d-objects/checkpoints/hf/pipeline.yaml';cfg=OmegaConf.load(config);cfg.compile_model=False;cfg.workspace_dir=str(config.parent);cfg.rendering_engine='pytorch3d';cfg.depth_model=None
 # No texture bake or mesh cleanup needed for geometric comparison; shape inference unchanged.
 cfg.decode_formats=['gaussian','mesh'];OmegaConf.save(cfg,out/'pipeline_resolved.yaml')
 start=time.time();pipeline=instantiate(cfg);print('SAM3D model loaded',time.time()-start,flush=True)
 source=cv2.VideoCapture(str(OLD/'data/raw/phone_stand_oblique.mov'));source.set(cv2.CAP_PROP_POS_FRAMES,a.frame);ok,image=source.read();assert ok;source.release();rgb=cv2.cvtColor(image,cv2.COLOR_BGR2RGB)
 md=np.load(OLD/'runs/official_components_reprocess/sam3/masks.npz');k=np.where(md['frame_indices']==a.frame)[0][0];mask=md['masks'][k,2]
 cv2.imwrite(str(out/'source.png'),image);cv2.imwrite(str(out/'mask.png'),mask.astype(np.uint8)*255)
 # Recompute pointmap from supplied z and shared camera. No CAD geometry is fed to generator.
 from align_depth import depth_at
 z=np.load(OLD/'runs/phone_stand_task_v1/snapshot/hands.npz');K=z['camera_K'][0];D,valid,src,alpha=depth_at(a.frame,K)
 yy,xx=np.mgrid[:D.shape[0],:D.shape[1]];xyz=(np.stack([xx,yy,np.ones_like(xx)],axis=-1)@np.linalg.inv(K).T)*D[...,None]
 xyz[~valid]=np.nan;xyz=torch.as_tensor(xyz,dtype=torch.float32,device='cuda')
 cam=camera_to_pytorch3d_camera('cuda');xyz=xyz@cam.rotation[0]
 rgba=np.concatenate([rgb,mask[...,None].astype(np.uint8)*255],-1)
 with torch.inference_mode():
  result=pipeline.run(rgba,None,a.seed,stage1_only=False,with_mesh_postprocess=False,with_texture_baking=False,with_layout_postprocess=True,use_vertex_color=True,pointmap=xyz)
 mesh=result['glb'];mesh.export(out/'object_canonical.glb')
 # Canonical GLB is exported Y-up. Undo that export rotation before learned layout.
 Rzup_to_yup=np.array([[1,0,0],[0,0,-1],[0,1,0]],np.float32)
 verts=mesh.vertices.astype(np.float32)@Rzup_to_yup.T
 transform=compose_transform(scale=result['scale'],rotation=quaternion_to_matrix(result['rotation']),translation=result['translation'])
 v=transform.transform_points(torch.tensor(verts,device='cuda')[None])[0]
 # Row-vector inverse of the camera convention rotation.
 vc=(v@cam.rotation[0].T).cpu().numpy();camera_mesh=trimesh.Trimesh(vc,mesh.faces,process=False);camera_mesh.export(out/'object_camera.obj')
 params={k:result[k].detach().cpu().numpy() for k in ['scale','rotation','translation']};params['camera_K']=K;np.savez_compressed(out/'layout.npz',**params)
 (out/'report.json').write_text(json.dumps({'method':'actual SAM3D generation with externally supplied pointmap','frame':a.frame,'seed':a.seed,'seconds':time.time()-start,'depth':'MoGe-2 monocular prediction; shared intrinsics; no sensor depth','depth_frames':src,'depth_weight_hi':alpha,'mesh_vertices':len(mesh.vertices),'mesh_faces':len(mesh.faces),'scope':'Single-frame rigid whole stand. No hinge recovery or FoundationPose motion is claimed.','mesh_postprocess':False,'texture_baking':False,'checkpoint_root':str(config.parent)},indent=2));print('SAM3D exported',out,flush=True)
if __name__=='__main__':main()
