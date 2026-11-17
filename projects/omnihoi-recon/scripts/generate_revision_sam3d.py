"""Actual new SAM3D generation from this run's MoGe-3 and explicit mask control."""
import os
os.environ.setdefault('LIDRA_SKIP_INIT','true')
os.environ.setdefault('ATTN_BACKEND','sdpa')
os.environ.setdefault('SPARSE_ATTN_BACKEND','sdpa')
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'src'),str(ROOT/'third_party/sam-3d-objects')]
import argparse,json,time
import cv2
import numpy as np
import torch
import trimesh
from hydra.utils import instantiate
from omegaconf import OmegaConf
from pytorch3d.transforms import quaternion_to_matrix
from sam3d_objects.data.dataset.tdfy.transforms_3d import compose_transform
from sam3d_objects.pipeline.inference_pipeline_pointmap import camera_to_pytorch3d_camera
from omnihoi_recon.common import config,save_json,sha256

CHECKPOINT=Path('/home/guagua/adadex-hoi/third_party/sam-3d-objects/checkpoints/hf')
DINO=Path('/home/guagua/adadex-hoi/weights/dinov2/dinov2_vitl14_reg4_pretrain.pth')


def aligned_depth(run,f):
    pm=np.load(run/'pointmaps'/f'{f:06d}.npz')
    align=json.loads((run/'scene_alignment.json').read_text())
    rec=next(r for r in align['table_alignment'] if r['source_frame_idx']==f)
    T=np.asarray(rec['T_ref_frame']);G=np.asarray(align['T_camera_ref_map'])
    points=rec['scale']*pm['points']@T[:3,:3].T+T[:3,3]
    points=align['pointmap_metric_scale']*points@G[:3,:3].T+G[:3,3]
    valid=pm['valid']&np.isfinite(points).all(-1)&(points[...,2]>.01)
    return np.where(valid,points[...,2],0).astype(np.float32),valid


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run',default='adaptive_contact_v2_sam3_control')
    p.add_argument('--parts',nargs='+',choices=['whole','base','arm','tray'],default=['tray'])
    p.add_argument('--whole-frame',type=int,default=80)
    p.add_argument('--seed',type=int,default=7)
    a=p.parse_args();run=ROOT/'runs'/a.run
    torch.set_num_threads(4)
    hub=torch.hub.load
    def local_dino(repo_or_dir,model,*args,**kwargs):
        if 'dinov2' in repo_or_dir:
            kwargs.pop('source',None);kwargs['pretrained']=False
            net=hub(str(ROOT/'third_party/dinov2'),model,*args,source='local',**kwargs)
            net.load_state_dict(torch.load(DINO,map_location='cpu',weights_only=True,mmap=True))
            return net
        return hub(repo_or_dir,model,*args,**kwargs)
    torch.hub.load=local_dino
    cfg=OmegaConf.load(CHECKPOINT/'pipeline.yaml')
    cfg.compile_model=False;cfg.workspace_dir=str(CHECKPOINT);cfg.rendering_engine='pytorch3d'
    cfg.depth_model=None;cfg.decode_formats=['gaussian','mesh']
    pipeline=instantiate(cfg)
    masks=np.load(run/'object_diagnostics/part_masks.npz')
    observations=json.loads((run/'object_diagnostics/observations.json').read_text())
    md=np.load(config()['observation_masks'])
    K=np.load(run/'initialization/wilor_raw.npz')['camera_K']
    for part in a.parts:
        start=time.time()
        f=a.whole_frame if part=='whole' else observations['selection'][part]['source_frame_idx']
        out=run/'object_diagnostics/sam3d'/part
        out.mkdir(parents=True,exist_ok=False)
        if part=='whole':
            mask=md['masks'][np.flatnonzero(md['frame_indices']==f)[0],2]
        else:
            mask=masks['masks'][np.flatnonzero(masks['source_frame_idx']==f)[0],list(masks['part_names']).index(part)]
        image=cv2.imread(str(run/'frames'/f'{f:06d}.png'));rgb=cv2.cvtColor(image,cv2.COLOR_BGR2RGB)
        depth,valid=aligned_depth(run,f)
        yy,xx=np.mgrid[:depth.shape[0],:depth.shape[1]]
        xyz=(np.stack([xx,yy,np.ones_like(xx)],-1)@np.linalg.inv(K).T)*depth[...,None]
        xyz[~valid]=np.nan
        cam=camera_to_pytorch3d_camera('cuda')
        xyz=torch.tensor(xyz,dtype=torch.float32,device='cuda')@cam.rotation[0]
        rgba=np.concatenate([rgb,mask[...,None].astype(np.uint8)*255],-1)
        cv2.imwrite(str(out/'source.png'),image);cv2.imwrite(str(out/'mask.png'),mask.astype('uint8')*255)
        OmegaConf.save(cfg,out/'pipeline_resolved.yaml')
        with torch.inference_mode():
            result=pipeline.run(rgba,None,a.seed,stage1_only=False,with_mesh_postprocess=False,
                with_texture_baking=False,with_layout_postprocess=True,use_vertex_color=True,pointmap=xyz)
        mesh=result['glb'];mesh.export(out/'object_canonical.glb')
        Rexport=np.array([[1,0,0],[0,0,-1],[0,1,0]],np.float32)
        verts=mesh.vertices.astype(np.float32)@Rexport.T
        T=compose_transform(scale=result['scale'],rotation=quaternion_to_matrix(result['rotation']),translation=result['translation'])
        v=T.transform_points(torch.tensor(verts,device='cuda')[None])[0]
        vc=(v@cam.rotation[0].T).cpu().numpy()
        mesh_camera=trimesh.Trimesh(vc,mesh.faces,process=False)
        mesh_camera.export(out/'object_camera.obj')
        tracking=mesh_camera.simplify_quadric_decimation(face_count=min(40000,len(mesh_camera.faces)))
        tracking.export(out/'tracking_mesh.obj')
        params={k:result[k].cpu().numpy() for k in ['scale','rotation','translation']}
        np.savez_compressed(out/'layout.npz',**params,camera_K=K)
        save_json(out/'report.json',{'method':'actual newly executed SAM3D with external MoGe-3 pointmap',
            'source_frame_idx':f,'part':part,'seed':a.seed,'seconds':time.time()-start,
            'rgb_sha256':sha256(run/'frames'/f'{f:06d}.png'),'pointmap_sha256':sha256(run/'pointmaps'/f'{f:06d}.npz'),
            'mask':'old SAM3 whole mask' if part=='whole' else 'CAD-assisted rigid-part mask intersected with old SAM3',
            'depth':'cached new-project MoGe-3, table-aligned and known-asset gauge; pinhole xyz regenerated from aligned z',
            'mesh_vertices':len(mesh.vertices),'mesh_faces':len(mesh.faces),'tracking_faces':len(tracking.faces),
            'scope':'rigid diagnostic, NOT recovered articulated whole object',
            'checkpoint_root':str(CHECKPOINT),'SAM3_1_used':False,'postprocess':False,'texture_baking':False,
            'checkpoint_revision_reference':'2e73555018d2741ccd486e56c24fac41155a1dc6'})
        print('Generated actual SAM3D',part,f,out,flush=True)

if __name__=='__main__':main()
