"""CAD-assisted rigid-part mask CONTROL, not learned SAM3.1 part segmentation."""
import argparse
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
import cv2
import numpy as np
import torch
from omnihoi_recon.common import config,save_json,sha256
from omnihoi_recon.geometry import Asset
from omnihoi_recon.rasterize import Rasterizer


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run',default='adaptive_contact_v2_sam3_control')
    a=p.parse_args();run=ROOT/'runs'/a.run
    out=run/'object_diagnostics';out.mkdir(exist_ok=False)
    md=np.load(config()['observation_masks']);mmap={int(f):k for k,f in enumerate(md['frame_indices'])}
    obj=np.load(run/'objects/articulated_initial.npz')
    raster=Rasterizer();asset=Asset();torch.set_num_threads(4)
    tensor=lambda x:torch.as_tensor(x,dtype=torch.float32,device='cuda')
    masks=[];records=[]
    names=['base','arm','tray']
    for k,f in enumerate(obj['source_frame_idx']):
        parts=asset.posed(obj['object_joint_q_rad'][k],obj['T_camera_base'][k])
        depths=[]
        with torch.no_grad():
            for name in names+['hook_left','hook_right']:
                mesh=parts[name]
                r=raster(tensor(mesh.vertices),torch.tensor(mesh.faces,dtype=torch.int32,device='cuda'),tensor(obj['K_px']))
                depth=r['depth'][0].cpu().numpy()
                depths.append(np.where(depth>0,depth,np.inf))
        nearest=np.min(depths,axis=0)
        observed=md['masks'][mmap[int(f)],2]
        frame=[]
        for j,name in enumerate(names):
            projected=np.isfinite(depths[j])
            visible=projected&(depths[j]<=nearest+1e-5)&observed
            frame.append(visible)
            records.append({'source_frame_idx':int(f),'part':name,'visible_pixels':int(visible.sum()),
                'projected_pixels':int(projected.sum()),'occlusion_proxy':float(1-visible.sum()/max(projected.sum(),1))})
        masks.append(frame)
    mask=np.asarray(masks)
    np.savez_compressed(out/'part_masks.npz',source_frame_idx=obj['source_frame_idx'],part_names=names,masks=mask)
    selection={}
    for j,name in enumerate(names):
        rr=[r for r in records if r['part']==name]
        feasible=[r for r in rr if r['occlusion_proxy']<=.05 and r['visible_pixels']>100]
        chosen=max(feasible,key=lambda r:r['visible_pixels']) if feasible else max(rr,key=lambda r:r['visible_pixels'])
        chosen=dict(chosen);chosen['paper_5percent_proxy_satisfied']=bool(feasible)
        selection[name]=chosen
        k=np.flatnonzero(obj['source_frame_idx']==chosen['source_frame_idx'])[0]
        cv2.imwrite(str(out/f'{name}_selected_mask.png'),mask[k,j].astype('uint8')*255)
        rgb=cv2.imread(str(run/'frames'/f"{chosen['source_frame_idx']:06d}.png"))
        rgb[~mask[k,j]]=(rgb[~mask[k,j]]*.3).astype('uint8')
        cv2.imwrite(str(out/f'{name}_selected_overlay.jpg'),rgb)
    save_json(out/'observations.json',{'segmentation':'CAD-rendered rigid-part assignment intersected with old SAM3 object visibility mask',
        'SAM3_1_used':False,'independent_of_CAD':False,'mask_sha256':sha256(config()['observation_masks']),
        'selection':selection,'per_frame':records,
        'limitations':['occlusion measured against predicted CAD silhouette, not ground truth',
                       'empty/poorly aligned masks retained, not silently fabricated',
                       'no articulation joint constraints inferred from these masks']})
    print(selection,flush=True)

if __name__=='__main__':main()
