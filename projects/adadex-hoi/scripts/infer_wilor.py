"""Official WiLoR network; separate weights, environment and output from HaWoR.
Shared SAM3 observations supply identity and explicit fallback boxes, never poses.
"""
import os
os.environ.setdefault('PYOPENGL_PLATFORM','egl')
os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
import sys, inspect, argparse, json, hashlib, time
from pathlib import Path
import numpy as np
for name, value in [('bool',bool),('int',int),('float',float),('complex',complex),('object',object),('str',str),('unicode',str)]:
    if name not in np.__dict__: setattr(np,name,value)
if not hasattr(inspect,'getargspec'): inspect.getargspec=inspect.getfullargspec
import cv2, torch
ROOT=Path(__file__).resolve().parents[1]
OLD=Path('/home/guagua/bench2dex2')
sys.path.insert(0,str(ROOT/'third_party/WiLoR'))
from wilor.configs import get_config
from wilor.models import WiLoR
from wilor.datasets.vitdet_dataset import ViTDetDataset
from wilor.utils import recursive_to
from wilor.utils.renderer import cam_crop_to_full
from ultralytics import YOLO

def main():
    p=argparse.ArgumentParser();p.add_argument('--first',type=int,default=80);p.add_argument('--last',type=int,default=324);a=p.parse_args()
    torch.set_num_threads(4);torch.manual_seed(7)
    outdir=ROOT/'runs/wilor';outdir.mkdir(parents=True,exist_ok=True)
    repo=ROOT/'third_party/WiLoR'
    cfg=get_config(str(repo/'pretrained_models/model_config.yaml'),update_cachedir=False)
    cfg.defrost();cfg.MODEL.BBOX_SHAPE=[192,256];cfg.MODEL.BACKBONE.pop('PRETRAINED_WEIGHTS',None)
    cfg.MANO.DATA_DIR=str(repo/'mano_data');cfg.MANO.MODEL_PATH=str(OLD/'weights/manual_downloads/mano');cfg.MANO.MEAN_PARAMS=str(repo/'mano_data/mano_mean_params.npz');cfg.freeze()
    model=WiLoR(cfg,init_renderer=False)
    checkpoint=torch.load(ROOT/'weights/wilor/wilor_final.ckpt',map_location='cpu',weights_only=False)
    state=checkpoint['state_dict'];missing,unexpected=model.load_state_dict(state,strict=False)
    if missing or unexpected: raise RuntimeError((missing,unexpected))
    model=model.eval().cuda()
    # Ultralytics 8.1.34 predates torch's weights_only default.
    original_load=torch.load
    def trusted_detector_load(*args,**kwargs):
        kwargs.setdefault('weights_only',False);return original_load(*args,**kwargs)
    torch.load=trusted_detector_load
    detector=YOLO(str(ROOT/'weights/wilor/detector.pt')).to('cuda');torch.load=original_load
    masksdata=np.load(OLD/'runs/official_components_reprocess/sam3/masks.npz');masks=masksdata['masks'];names=masksdata['class_names'].tolist();print('MASK CLASSES',names,flush=True)
    ids=masksdata['frame_indices'];lookup={int(f):i for i,f in enumerate(ids)}
    baseline=np.load(OLD/'runs/phone_stand_task_v1/snapshot/hands.npz');K=baseline['camera_K'][0]
    video=cv2.VideoCapture(str(OLD/'data/raw/phone_stand_oblique.mov'))
    records=[];start=time.time()
    for f in range(a.first,a.last+1):
        video.set(cv2.CAP_PROP_POS_FRAMES,f);ok,image=video.read();assert ok
        mi=lookup[f];detections=detector(image,conf=.3,verbose=False)[0].boxes.data.detach().cpu().numpy()
        boxes=[];sources=[];scores=[]
        for side in ['left','right']:
            mask=masks[mi,names.index(side+'_hand') if side+'_hand' in names else names.index(side)]
            yy,xx=np.where(mask);assert len(xx)>0
            mb=np.array([xx.min(),yy.min(),xx.max(),yy.max()],float)
            candidates=[]
            for d in detections:
                b=d[:4];lo=np.maximum(b[:2],mb[:2]);hi=np.minimum(b[2:],mb[2:]);inter=np.prod(np.maximum(hi-lo,0));iou=inter/(np.prod(b[2:]-b[:2])+np.prod(mb[2:]-mb[:2])-inter+1e-9)
                candidates.append(iou)
            best=int(np.argmax(candidates)) if candidates else -1
            if best>=0 and candidates[best]>.15:
                boxes.append(detections[best,:4]);sources.append('wilor_detector_sam3_identity');scores.append(float(detections[best,4]))
            else:boxes.append(mb);sources.append('sam3_bbox_fallback');scores.append(0.)
        dataset=ViTDetDataset(cfg,image,np.array(boxes),np.array([0,1]),rescale_factor=2.,fp16=False)
        batch=recursive_to(next(iter(torch.utils.data.DataLoader(dataset,batch_size=2,shuffle=False,num_workers=0))),'cuda')
        with torch.inference_mode():pred=model(batch)
        cam=pred['pred_cam'].clone();cam[:,1]*=(2*batch['right']-1)
        trans=cam_crop_to_full(cam,batch['box_center'].float(),batch['box_size'].float(),batch['img_size'].float(),float(K[0,0]))
        verts=pred['pred_vertices'].cpu().numpy();joints=pred['pred_keypoints_3d'].cpu().numpy()
        verts[0,:,0]*=-1;joints[0,:,0]*=-1
        params=pred['pred_mano_params']
        records.append(dict(vertices=verts+trans.cpu().numpy()[:,None],joints=joints+trans.cpu().numpy()[:,None],translation=trans.cpu().numpy(),global_orient=params['global_orient'].cpu().numpy(),hand_pose=params['hand_pose'].cpu().numpy(),betas=params['betas'].cpu().numpy(),bbox=boxes,bbox_source=sources,detector_score=scores))
        if (f-a.first)%20==0:print('WILOR',f,'elapsed',round(time.time()-start,1),flush=True)
    video.release()
    z={k:np.array([r[k] for r in records]) for k in records[0]}
    z.update(frame_indices=np.arange(a.first,a.last+1),camera_K=np.repeat(K[None],len(records),axis=0),faces_right=model.mano.faces.copy(),faces_left=model.mano.faces[:,::-1].copy(),hand_order=np.array(['left','right']))
    z['vertices_camera_m']=z.pop('vertices');z['joints_camera_m']=z.pop('joints')
    np.savez_compressed(outdir/'hands_raw.npz',**z)
    (outdir/'provenance.json').write_text(json.dumps({'network':'Official rolpotamias/WiLoR FP32, no layer dropping','checkpoint_sha256':hashlib.sha256((ROOT/'weights/wilor/wilor_final.ckpt').read_bytes()).hexdigest(),'source_video':str(OLD/'data/raw/phone_stand_oblique.mov'),'frame_range':[a.first,a.last],'intrinsics':'Shared frozen camera for controlled comparison; not measured calibration','identity':'shared SAM3 masks; detection and fallback boxes logged','missing_state_keys':missing,'unexpected_state_keys':unexpected,'seconds':time.time()-start},indent=2))
if __name__=='__main__':main()
