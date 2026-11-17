"""Three separate SAM 3D Objects generations on a clear source frame."""
import json
from pathlib import Path
import cv2
import numpy as np
import torch
from hydra.utils import instantiate
from omegaconf import OmegaConf
from pytorch3d.transforms import quaternion_to_matrix
from sam3d_objects.data.dataset.tdfy.transforms_3d import compose_transform
from sam3d_objects.pipeline.inference_pipeline_pointmap import camera_to_pytorch3d_camera
import trimesh
from common import setup_dino

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT/'runs/asset_source_ablation/visual'
config = Path('/home/guagua/adadex-hoi/third_party/sam-3d-objects/checkpoints/hf/pipeline.yaml')

def main():
    setup_dino()
    torch.set_num_threads(4)
    prompts = json.loads(Path(__file__).with_name('part_prompts.json').read_text())
    frame = prompts.pop('frame')
    cap = cv2.VideoCapture(str(ROOT/'data/raw/phone_stand_oblique.mov'))
    cap.set(1,frame)
    ok, image = cap.read()
    assert ok
    cap.release()
    rgb = cv2.cvtColor(image,cv2.COLOR_BGR2RGB)
    depth = np.load(ROOT/f'runs/oblique_reconstruction/depth/frame_{frame:06d}.npz')
    hand = np.load(ROOT/'runs/articulated_temporal_reprocess/hawor/upstream_meshes_camera.npz')
    K = hand['camera_K'][0].astype(float)
    yy,xx = np.mgrid[:540,:960]
    xyz = (np.stack([xx,yy,np.ones_like(xx)],-1) @ np.linalg.inv(K).T)*depth['depth_m'][...,None]
    xyz[~depth['mask']] = np.nan
    cam = camera_to_pytorch3d_camera('cuda').rotation[0]
    pointmap = torch.tensor(xyz,device='cuda',dtype=torch.float32) @ cam
    cfg = OmegaConf.load(config)
    cfg.workspace_dir = str(config.parent)
    cfg.depth_model = None
    cfg.compile_model = False
    cfg.rendering_engine = 'pytorch3d'
    pipeline = instantiate(cfg)
    for name,polygon in prompts.items():
        target = OUT/name
        target.mkdir(parents=True,exist_ok=True)
        mask = np.zeros(rgb.shape[:2],np.uint8)
        cv2.fillPoly(mask,[np.array(polygon,np.int32)],255)
        cv2.imwrite(str(target/'mask.png'),mask)
        with torch.inference_mode():
            result = pipeline.run(np.dstack([rgb,mask]),None,7,with_mesh_postprocess=False,
                                  with_texture_baking=False,with_layout_postprocess=True,
                                  use_vertex_color=True,pointmap=pointmap)
        mesh = result['glb']
        mesh.export(target/'canonical.glb')
        verts = mesh.vertices.astype(np.float32) @ np.array([[1,0,0],[0,0,-1],[0,1,0]],np.float32).T
        transform = compose_transform(scale=result['scale'],rotation=quaternion_to_matrix(result['rotation']),
                                      translation=result['translation'])
        vc = transform.transform_points(torch.tensor(verts,device='cuda')[None])[0] @ cam.T
        trimesh.Trimesh(vc.cpu().numpy(),mesh.faces,process=False).export(target/'camera.ply')
        print('exported',name,flush=True)

if __name__ == '__main__':
    main()
