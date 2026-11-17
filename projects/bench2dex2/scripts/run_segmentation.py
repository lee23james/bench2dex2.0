"""SAM2.1 tiny prompt-conditioned RGB masks for the phone-stand pilot.

Image predictor runs on sampled original frames. This is not SAM3 and does not
claim temporal video propagation. Hand identity comes from the recorded hand
tracker. Object prompts are derived from the known-asset trajectory and a
white-plastic pixel heuristic, excluding estimated hands where available.
"""
from __future__ import annotations
import argparse
import hashlib
import importlib.util
import xml.etree.ElementTree as ET
import json
import subprocess
import sys
import time
from pathlib import Path
import cv2
import numpy as np
import torch
import trimesh
from scipy.spatial.transform import Rotation

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from bench2dex2.object_tracking import model_points
from sam2.build_sam import build_sam2
from sam2.sam2_image_predictor import SAM2ImagePredictor


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def project(points,T,K):
    p=np.asarray(points)@T[:3,:3].T+T[:3,3]
    uv=p@K.T
    return uv[:,:2]/uv[:,2:3]


def load_geometry(asset_path):
    asset=asset_path.parent
    tree=ET.parse(asset/'generated/phone_stand.xml').getroot()
    meshpaths={e.attrib['name']:asset/'generated/meshes'/e.attrib['file'] for e in tree.findall('./asset/mesh')}
    vertices={}
    for body in tree.findall('.//body'):
        chunks=[]
        for g in body.findall('./geom'):
            if g.attrib.get('type')=='mesh' and g.attrib.get('group','0')!='3':
                mesh=trimesh.load(meshpaths[g.attrib['mesh']],force='mesh',process=False)
                xyz=np.asarray(mesh.vertices)
                if 'pos' in g.attrib:xyz=xyz+np.fromstring(g.attrib['pos'],sep=' ')
                chunks.append(xyz)
        if chunks:vertices[body.attrib['name']]=np.concatenate(chunks)
    spec=importlib.util.spec_from_file_location('seg_asset_mechanism',asset/'mechanism.py')
    mechanism=importlib.util.module_from_spec(spec);spec.loader.exec_module(mechanism)
    return vertices,mechanism


def object_candidates(frame,idx,objects,design,geometry,hand_masks=None,hand_points=None):
    q=objects['object_joint_q_rad'][idx]
    if not np.isfinite(q[:2]).all():
        return np.empty((0,2),np.float32),np.array([0,0,frame.shape[1]-1,frame.shape[0]-1]),np.zeros(frame.shape[:2],bool)
    T=objects['camera_T_world'][idx]
    K=objects['camera_K'];K=K[idx] if K.ndim==3 else K
    B=np.eye(4)
    if 'base_pose_world' in objects:
        bp=objects['base_pose_world'][idx]
        B[:3,3]=bp[:3];B[:3,:3]=Rotation.from_quat(bp[3:7]).as_matrix()
    camera_from_base=T@B
    endpoints=project(model_points(q[:2],design),camera_from_base,K)
    l,w,h=design['dimensions_m']['base']
    base=project(np.array([[0,-w/2,h],[l,-w/2,h],[l,w/2,h],[0,w/2,h]]),camera_from_base,K)
    vertices,mechanism=geometry
    prm=design['parameters'];pivot=np.array([prm['pivot_x'],0,design['dimensions_m']['lower_pivot_height']])
    render_q=np.nan_to_num(np.rad2deg(q),nan=0.)
    poses=mechanism.pose_transforms(design,pivot,*render_q)
    height,width=frame.shape[:2]
    roi=np.zeros((height,width),np.uint8);projected=[]
    for body,xyz in vertices.items():
        uv=project(xyz,camera_from_base@poses[body],K)
        uv=uv[np.isfinite(uv).all(1)]
        if len(uv)<3:continue
        projected.append(uv)
        hull=cv2.convexHull(np.clip(uv,-10000,10000).astype(np.float32)).astype(np.int32)
        cv2.fillConvexPoly(roi,hull,1)
    # Nominal unknown hooks are only an ROI hint; add room around the tray end.
    cv2.ellipse(roi,tuple(endpoints[3].astype(int)),(35,30),0,0,360,1,-1)
    roi=cv2.dilate(roi,np.ones((17,17),np.uint8))>0
    candidates=[]
    for a,b in [(endpoints[0],endpoints[1]),(endpoints[2],endpoints[3])]:
        for t in np.linspace(0,1,14):candidates.append((1-t)*a+t*b)
    for a in np.linspace(.15,.85,5):
        for b in [.25,.5,.75]:
            candidates.append((1-b)*((1-a)*base[0]+a*base[1])+b*((1-a)*base[3]+a*base[2]))
    # A full tray-face grid avoids the narrow side-view line assumption.
    tray_xyz=np.array([[x,y,prm['tray_hinge_offset']] for x in np.linspace(-prm['tray_hinge_from_top']+.005,design['dimensions_m']['tray'][0]-prm['tray_hinge_from_top']-.005,7) for y in np.linspace(-design['dimensions_m']['tray'][1]/2+.005,design['dimensions_m']['tray'][1]/2-.005,5)])
    candidates.extend(project(tray_xyz,camera_from_base@poses['tray'],K))
    if 'feature_xy_px' in objects:
        for point in objects['feature_xy_px'][idx]:
            if np.isfinite(point).all():candidates.append(point)
    hsv=cv2.cvtColor(frame,cv2.COLOR_BGR2HSV)
    neutral=(hsv[:,:,1]<65)&(hsv[:,:,2]>155)&roi
    if hand_masks is not None:
        covered=cv2.dilate(hand_masks.any(0).astype(np.uint8),np.ones((3,3),np.uint8))>0
        neutral&=~covered
    if hand_points is not None:
        wrist_exclusion=np.zeros(frame.shape[:2],np.uint8)
        for pts in hand_points:
            if not np.isfinite(pts[[0,5,9,13,17]]).all():continue
            wrist=pts[0];direction=wrist-pts[[5,9,13,17]].mean(0)
            centre=wrist+.55*direction
            angle=float(np.rad2deg(np.arctan2(direction[1],direction[0])))
            cv2.ellipse(wrist_exclusion,tuple(centre.astype(int)),(max(45,int(np.linalg.norm(direction)*.8)),55),angle,0,360,1,-1)
        neutral&=wrist_exclusion==0
    seeds=[]
    for point in candidates:
        x,y=np.rint(point).astype(int)
        x0=max(0,x-10);x1=min(width,x+11);y0=max(0,y-10);y1=min(height,y+11)
        if x0>=x1 or y0>=y1:continue
        ys,xs=np.nonzero(neutral[y0:y1,x0:x1])
        if not len(xs):continue
        xs=xs+x0;ys=ys+y0
        choice=np.argmin((xs-point[0])**2+(ys-point[1])**2)
        candidate=np.array([xs[choice],ys[choice]])
        if not seeds or min(np.linalg.norm(candidate-np.asarray(seed),axis=-1) for seed in seeds)>8:seeds.append(candidate.tolist())
    polygon=np.concatenate(projected) if projected else np.concatenate([endpoints,base])
    box=np.r_[polygon.min(0)-25,polygon.max(0)+25]
    box[[0,2]]=np.clip(box[[0,2]],0,width-1);box[[1,3]]=np.clip(box[[1,3]],0,height-1)
    return np.asarray(seeds,dtype=np.float32).reshape(-1,2),box,roi


def hand_prompts(points,other,object_seeds,width,height):
    positive=points[np.isfinite(points).all(1)]
    if len(positive)<4:return None
    palm=positive[[i for i in [0,5,9,13,17] if i<len(positive)]].mean(0)
    p=np.concatenate([positive,palm[None]])
    negative=[]
    if other is not None:
        negative.extend(other[np.isfinite(other).all(1)][::3])
    # Forearm negatives extend away from the MCP centre through the wrist.
    if np.isfinite(points[[0,5,9,13,17]]).all():
        wrist=points[0];direction=wrist-points[[5,9,13,17]].mean(0)
        for scale in [1.,2.,3.]:
            v=wrist+direction*scale
            if 0<=v[0]<width and 0<=v[1]<height:negative.append(v)
    # Only use plastic points well clear of the positive landmarks.
    for v in object_seeds:
        if np.linalg.norm(p-v,axis=1).min()>18:negative.append(v)
    negative=np.asarray(negative,dtype=np.float32).reshape(-1,2)
    if len(negative):negative=negative[np.min(np.linalg.norm(negative[:,None]-p[None],axis=-1),axis=1)>6]
    box=np.r_[positive.min(0)-18,positive.max(0)+18]
    box[[0,2]]=np.clip(box[[0,2]],0,width-1);box[[1,3]]=np.clip(box[[1,3]],0,height-1)
    coords=np.concatenate([p,negative]);labels=np.r_[np.ones(len(p)),np.zeros(len(negative))].astype(np.int32)
    return coords,labels,box


def predict(predictor,points,labels,box):
    masks,scores,logits=predictor.predict(point_coords=points,point_labels=labels,box=box,multimask_output=True)
    i=int(np.argmax(scores))
    return masks[i].astype(bool),float(scores[i])


def overlay(frame,masks,idx,t,valid,prompt_counts):
    colors=[(30,150,255),(255,80,60),(70,220,80)] # BGR
    out=frame.copy()
    for j,mask in enumerate(masks):
        color=np.asarray(colors[j]);out[mask]=(out[mask]*.50+color*.50).astype(np.uint8)
        contours,_=cv2.findContours(mask.astype(np.uint8),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(out,contours,-1,colors[j],1,cv2.LINE_AA)
    cv2.rectangle(out,(0,0),(out.shape[1],60),(15,15,15),-1)
    cv2.putText(out,f'SAM2.1 tiny | frame {idx} | {t:.2f}s | RGB prompt masks',(10,22),cv2.FONT_HERSHEY_SIMPLEX,.60,(245,245,245),1,cv2.LINE_AA)
    cv2.putText(out,f'L orange / R blue / stand green | prompts {prompt_counts} | available {valid.astype(int).tolist()}',(10,47),cv2.FONT_HERSHEY_SIMPLEX,.48,(245,245,245),1,cv2.LINE_AA)
    return out


def run(args):
    start=time.time();out=args.output;out.mkdir(parents=True,exist_ok=True)
    hands=np.load(args.hands);objects=np.load(args.objects)
    design=json.loads(args.asset.read_text());geometry=load_geometry(args.asset)
    cap=cv2.VideoCapture(str(args.video));n=int(cap.get(cv2.CAP_PROP_FRAME_COUNT));fps=cap.get(cv2.CAP_PROP_FPS)
    width=int(cap.get(3));height=int(cap.get(4))
    extra=[int(v) for v in args.extra_frames.split(',') if v]
    if args.stride<1:raise ValueError('stride must be positive')
    if len(hands['timestamp_s'])!=n or len(objects['timestamp_s'])!=n:raise ValueError('Video, hand and object frame counts must match; independent videos cannot be mixed')
    if not np.allclose(hands['timestamp_s'],objects['timestamp_s'],atol=.5/fps):raise ValueError('Hand/object timestamps do not align')
    indices=np.unique(np.r_[np.arange(0,n,args.stride),n-1,extra]).astype(int)
    if args.frames:indices=np.unique(np.asarray([int(x) for x in args.frames.split(',')]))
    if np.any(indices<0) or np.any(indices>=n):raise ValueError('Requested frame index outside source video')
    torch.cuda.set_per_process_memory_fraction(min(0.15,7*1024**3/torch.cuda.get_device_properties(0).total_memory))
    torch.cuda.reset_peak_memory_stats()
    model=build_sam2('configs/sam2.1/sam2.1_hiera_t.yaml',str(args.checkpoint),device='cuda',apply_postprocessing=False)
    predictor=SAM2ImagePredictor(model,max_hole_area=0,max_sprinkle_area=0)
    masks_out=[];raw_out=[];valid_out=[];scores_out=[];counts_out=[];prompts=[];timestamp=[];key_images=[]
    writer=cv2.VideoWriter(str(out/'overlay.mp4'),cv2.VideoWriter_fourcc(*'mp4v'),fps/args.stride,(width,height))
    with torch.inference_mode(),torch.autocast('cuda',dtype=torch.bfloat16):
        for pos,idx in enumerate(indices):
            cap.set(cv2.CAP_PROP_POS_FRAMES,int(idx));ok,frame=cap.read()
            if not ok:raise RuntimeError(f'Failed decoding frame {idx}')
            predictor.set_image(cv2.cvtColor(frame,cv2.COLOR_BGR2RGB))
            masks=np.zeros((3,height,width),bool);valid=np.zeros(3,bool);scores=np.full(3,np.nan,np.float32)
            raw=np.zeros_like(masks);entry={'frame_index':int(idx),'prompts':{}}
            obj_seeds,_,_=object_candidates(frame,idx,objects,design,geometry)
            counts=[]
            for j in range(2):
                if not hands['detected'][idx,j]:counts.append(0);continue
                hp=hand_prompts(hands['image_xy_px'][idx,j],hands['image_xy_px'][idx,1-j],obj_seeds,width,height)
                if hp is None:counts.append(0);continue
                coords,labels,box=hp
                mask,score=predict(predictor,coords,labels,box)
                raw[j]=mask
                # A hand-only ROI keeps the prompted skin segment from extending up the arm.
                keep=np.zeros_like(mask);x0,y0,x1,y1=np.rint(box).astype(int);keep[y0:y1+1,x0:x1+1]=True
                clipped=mask&keep
                cc,cl,stats,_=cv2.connectedComponentsWithStats(clipped.astype(np.uint8),8)
                for component in range(1,cc):
                    if stats[component,cv2.CC_STAT_AREA]>=100:masks[j]|=cl==component
                valid[j]=masks[j].sum()>100;scores[j]=score;counts.append(int((labels==1).sum()))
                entry['prompts'][['left','right'][j]]={'xy_px':coords.tolist(),'labels':labels.tolist(),'box_xyxy':box.tolist(),'hand_identity_ambiguous':bool(hands['hand_identity_ambiguous'][idx]) if 'hand_identity_ambiguous' in hands else False}
            # Resolve any two-hand overlap by distance to each detected palm centroid.
            overlap=masks[0]&masks[1]
            if overlap.any():
                yy,xx=np.nonzero(overlap);pix=np.c_[xx,yy]
                centres=np.nanmean(hands['image_xy_px'][idx],axis=1)
                d=np.linalg.norm(pix[:,None]-centres[None],axis=-1);winner=d.argmin(1)
                masks[0,yy,xx]=winner==0;masks[1,yy,xx]=winner==1
            positive,box,object_roi=object_candidates(frame,idx,objects,design,geometry,masks[:2],hands['image_xy_px'][idx])
            negative=[]
            for j in range(2):
                pts=hands['image_xy_px'][idx,j];pts=pts[np.isfinite(pts).all(1)]
                for p in pts[::3]:
                    if len(positive) and np.linalg.norm(positive-p,axis=1).min()>8:negative.append(p)
            # Background negatives outside the estimated object box, scaled to this image.
            for x,y in [[max(0,box[0]-30),max(0,box[1]-30)],[min(width-1,box[2]+30),max(0,box[1]-30)],[max(0,box[0]-30),min(height-1,box[3]+30)],[min(width-1,box[2]+30),min(height-1,box[3]+30)]]:
                point=np.array([x,y])
                if not len(positive) or np.linalg.norm(positive-point,axis=1).min()>20:negative.append(point)
            negative=np.asarray(negative,dtype=np.float32).reshape(-1,2)
            if len(positive):
                coords=np.concatenate([positive,negative]);labels=np.r_[np.ones(len(positive)),np.zeros(len(negative))].astype(np.int32)
                raw[2],scores[2]=predict(predictor,coords,labels,box)
                candidate=raw[2]&~masks[:2].any(0)&object_roi
                component_count,component_labels,stats,_=cv2.connectedComponentsWithStats(candidate.astype(np.uint8),8)
                seed_area=np.zeros((height,width),np.uint8)
                for pt in positive:cv2.circle(seed_area,tuple(pt.astype(int)),5,1,-1)
                for component in range(1,component_count):
                    region=component_labels==component
                    hsv_region=cv2.cvtColor(frame,cv2.COLOR_BGR2HSV)[region]
                    plastic_appearance=len(hsv_region)>0 and np.median(hsv_region[:,2])>=145 and (hsv_region[:,2]>155).mean()>=.4
                    if stats[component,cv2.CC_STAT_AREA]>=20 and np.any(region&(seed_area>0)) and plastic_appearance:
                        masks[2]|=region
                valid[2]=masks[2].sum()>30
                entry['prompts']['stand']={'xy_px':coords.tolist(),'labels':labels.tolist(),'box_xyxy':box.tolist()}
            counts.append(len(positive));counts_out.append(counts)
            img=overlay(frame,masks,int(idx),float(hands['timestamp_s'][idx]),valid,counts)
            writer.write(img)
            if idx in [0,150,173,180,210,240,300,330,360,420,450,500,590] or args.frames:
                cv2.imwrite(str(out/f'overlay_{idx:04d}.jpg'),img)
                key_images.append((int(idx),img))
            masks_out.append(masks);raw_out.append(raw);valid_out.append(valid);scores_out.append(scores);prompts.append(entry);timestamp.append(hands['timestamp_s'][idx])
            if pos%10==0:print(f'{pos+1}/{len(indices)} frame={idx} pixels={masks.sum((1,2)).tolist()} peak_cuda_gb={torch.cuda.max_memory_allocated()/1024**3:.3f}',flush=True)
    writer.release();cap.release()
    masks_out=np.asarray(masks_out);raw_out=np.asarray(raw_out)
    np.savez_compressed(out/'masks.npz',frame_indices=indices,timestamp_s=np.asarray(timestamp),masks=masks_out,raw_sam_masks=raw_out,valid=np.asarray(valid_out),predicted_iou_scores=np.asarray(scores_out),positive_prompt_count=np.asarray(counts_out),class_names=np.asarray(['left_hand','right_hand','stand']),hand_identity_ambiguous=hands['hand_identity_ambiguous'][indices] if 'hand_identity_ambiguous' in hands else np.zeros(len(indices),bool))
    (out/'prompts.json').write_text(json.dumps(prompts,indent=2))
    cols=3;rows=(len(key_images)+cols-1)//cols
    if key_images:
        sheet=np.zeros((rows*270,cols*480,3),np.uint8)
        for k,(_,im) in enumerate(key_images):sheet[k//cols*270:(k//cols+1)*270,k%cols*480:(k%cols+1)*480]=cv2.resize(im,(480,270))
        cv2.imwrite(str(out/'contact_sheet.jpg'),sheet)
    report={'backend':'SAM2.1 Hiera tiny (official image predictor)','not_sam3':True,'temporal_propagation':False,'stride':args.stride,'frame_count_processed':len(indices),'source_frame_count':n,'source_video':str(args.video.resolve()),'source_hands':str(args.hands.resolve()),'source_objects':str(args.objects.resolve()),'mask_shape':list(masks_out.shape),'class_order':['left_hand','right_hand','stand'],'valid_counts':np.asarray(valid_out).sum(0).tolist(),'source_repo':'https://github.com/facebookresearch/sam2','source_commit':subprocess.check_output(['git','-C',str(ROOT/'third_party/sam2'),'rev-parse','HEAD'],text=True).strip(),'checkpoint_url':'https://dl.fbaipublicfiles.com/segment_anything_2/092824/sam2.1_hiera_tiny.pt','checkpoint_sha256':sha(args.checkpoint),'video_sha256':sha(args.video),'hands_sha256':sha(args.hands),'objects_sha256':sha(args.objects),'code_sha256':sha(__file__),'cuda_peak_allocated_gb':torch.cuda.max_memory_allocated()/1024**3,'elapsed_s':time.time()-start,'versions':{'torch':torch.__version__,'numpy':np.__version__,'opencv':cv2.__version__},'method':['Hand positives use all available 21 landmarks plus palm centre; negatives use other hand, forearm-extension points and clear plastic candidates.','Hand masks are constrained to landmark box +18 px to avoid including forearms; components smaller than 100 pixels removed.','Stand positives use known-asset projected arm/tray face grid/base and tracked feature neighbourhoods, selecting nearby low-saturation bright plastic pixels and excluding hand masks.','Object components with median V<145 or less than 40% pixels V>155 are rejected as unlikely light plastic (avoids dark watch false positives). Object mask removes estimated hand overlap, clips to an expanded five-body STL projected-convex-hull ROI (unknown hook angles nominal zero only for ROI), and keeps prompt-supported connected components >=20 pixels. Wrist/forearm regions are excluded from object seed selection to avoid the watch. Two-hand overlap assigned to nearest palm centroid. Raw SAM masks are also saved.'],'limitations':['Masks are prompt-dependent estimates, not annotated segmentation ground truth.','Missing hand detections produce zero mask with valid=false; this does not mean the hand is absent.','Hand keypoints can be on occluded surfaces; no 3D visibility solver is used.','White-plastic prompt heuristic is specific to this stand; object may be partially missed under strong occlusion.','SAM predicted IoU is a model score, not measured mask IoU.','Sampled image predictions do not imply masks at unprocessed frames.']}
    (out/'report.json').write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2))


def run_manual_prompts(args):
    """Independent image-prompt mask diagnostic; never accesses object geometry."""
    start=time.time();out=args.output;out.mkdir(parents=True,exist_ok=True)
    annotation=json.loads(args.manual_object_prompts.read_text())
    hands=np.load(args.hands);cap=cv2.VideoCapture(str(args.video))
    n=int(cap.get(cv2.CAP_PROP_FRAME_COUNT));width=int(cap.get(3));height=int(cap.get(4))
    if len(hands['timestamp_s'])!=n:raise ValueError('Hand tracker/video frame count mismatch')
    torch.cuda.set_per_process_memory_fraction(min(.15,7*1024**3/torch.cuda.get_device_properties(0).total_memory));torch.cuda.reset_peak_memory_stats()
    model=build_sam2('configs/sam2.1/sam2.1_hiera_t.yaml',str(args.checkpoint),device='cuda',apply_postprocessing=False)
    predictor=SAM2ImagePredictor(model,max_hole_area=0,max_sprinkle_area=0)
    frames=[];masks_out=[];raw_out=[];scores_out=[];valid_out=[];times=[];prompt_log=[];images=[]
    with torch.inference_mode(),torch.autocast('cuda',dtype=torch.bfloat16):
        for item in annotation['keyframes']:
            idx=int(item['frame']);cap.set(cv2.CAP_PROP_POS_FRAMES,idx);ok,frame=cap.read()
            if not ok:raise RuntimeError(f'Failed frame {idx}')
            predictor.set_image(cv2.cvtColor(frame,cv2.COLOR_BGR2RGB))
            masks=np.zeros((3,height,width),bool);scores=np.full(3,np.nan);valid=np.zeros(3,bool)
            positive=np.asarray(item['positive_xy_px'],np.float32)
            entry={'frame_index':idx,'hand_prompts':{},'object_source':'manual RGB positives + manual background negatives + eroded estimated hand-mask negatives'}
            for j in range(2):
                if not hands['detected'][idx,j]:continue
                hp=hand_prompts(hands['image_xy_px'][idx,j],hands['image_xy_px'][idx,1-j],positive,width,height)
                if hp is None:continue
                coords,labels,box=hp;mask,scores[j]=predict(predictor,coords,labels,box)
                keep=np.zeros((height,width),bool);x0,y0,x1,y1=np.rint(box).astype(int);keep[y0:y1+1,x0:x1+1]=True
                masks[j]=mask&keep;valid[j]=masks[j].sum()>100
                entry['hand_prompts'][['left','right'][j]]={'xy_px':coords.tolist(),'labels':labels.tolist(),'box_xyxy':box.tolist()}
            negative=list(item['negative_xy_px'])
            for mask in masks[:2]:
                inner=cv2.erode(mask.astype(np.uint8),np.ones((21,21),np.uint8))>0
                yy,xx=np.nonzero(inner);points=np.c_[xx,yy]
                if not len(points):continue
                # Interior samples spread across the mask; avoid manually positive object points.
                for pt in points[np.linspace(0,len(points)-1,min(10,len(points))).astype(int)]:
                    if np.linalg.norm(positive-pt,axis=1).min()>20:negative.append(pt.tolist())
            negative=np.asarray(negative,np.float32);coords=np.concatenate([positive,negative]);labels=np.r_[np.ones(len(positive)),np.zeros(len(negative))].astype(np.int32)
            masks[2],scores[2]=predict(predictor,coords,labels,np.asarray(item['box_xyxy'],np.float32))
            if 'base_positive_xy_px' in item:
                base_positive=np.asarray(item['base_positive_xy_px'],np.float32)
                base_negative=negative[np.min(np.linalg.norm(negative[:,None]-base_positive[None],axis=-1),axis=1)>20]
                base_coords=np.concatenate([base_positive,base_negative]);base_labels=np.r_[np.ones(len(base_positive)),np.zeros(len(base_negative))].astype(np.int32)
                base_mask,base_score=predict(predictor,base_coords,base_labels,np.asarray(item['base_box_xyxy'],np.float32))
                masks[2]|=base_mask
                entry['base_component_prompts']={'xy_px':base_coords.tolist(),'labels':base_labels.tolist(),'box_xyxy':item['base_box_xyxy'],'score':base_score}
                positive=np.concatenate([positive,base_positive])
            raw=masks.copy()
            cc,components,stats,_=cv2.connectedComponentsWithStats(masks[2].astype(np.uint8),8)
            seed_area=np.zeros((height,width),np.uint8)
            for pt in positive:cv2.circle(seed_area,tuple(pt.astype(int)),5,1,-1)
            clean=np.zeros((height,width),bool)
            for component in range(1,cc):
                region=components==component
                if stats[component,cv2.CC_STAT_AREA]>=30 and np.any(region&(seed_area>0)):clean|=region
            # Fill tiny holes only; preserve large visible gaps between stand parts.
            cc,components,stats,_=cv2.connectedComponentsWithStats((~clean).astype(np.uint8),8)
            for component in range(1,cc):
                x,y,w,h,area=stats[component]
                if area<=80 and x>0 and y>0 and x+w<width and y+h<height:clean|=components==component
            masks[2]=clean;valid[2]=masks[2].sum()>30
            entry['object_prompts']={'xy_px':coords.tolist(),'labels':labels.tolist(),'box_xyxy':item['box_xyxy']};prompt_log.append(entry)
            im=overlay(frame,masks,idx,float(hands['timestamp_s'][idx]),valid,[int(x) for x in [21 if valid[0] else 0,21 if valid[1] else 0,len(positive)]])
            cv2.rectangle(im,(0,height-30),(width,height),(15,15,15),-1)
            cv2.putText(im,'Independent manual RGB prompts; NO trajectory or mesh-ROI clipping; masks are estimates',(10,height-10),cv2.FONT_HERSHEY_SIMPLEX,.49,(245,245,245),1,cv2.LINE_AA)
            cv2.imwrite(str(out/f'overlay_{idx:04d}.jpg'),im);cv2.imwrite(str(out/f'object_mask_{idx:04d}.png'),masks[2].astype(np.uint8)*255)
            frames.append(idx);masks_out.append(masks);raw_out.append(raw);scores_out.append(scores);valid_out.append(valid);times.append(hands['timestamp_s'][idx]);images.append(im)
    cap.release()
    np.savez_compressed(out/'masks.npz',frame_indices=np.asarray(frames),timestamp_s=np.asarray(times),masks=np.asarray(masks_out),raw_sam_masks=np.asarray(raw_out),valid=np.asarray(valid_out),predicted_iou_scores=np.asarray(scores_out),class_names=np.asarray(['left_hand','right_hand','stand']))
    (out/'prompts.json').write_text(json.dumps(prompt_log,indent=2))
    cols=3;rows=(len(images)+cols-1)//cols;sheet=np.zeros((rows*270,cols*480,3),np.uint8)
    for k,im in enumerate(images):sheet[k//cols*270:(k//cols+1)*270,k%cols*480:(k%cols+1)*480]=cv2.resize(im,(480,270))
    cv2.imwrite(str(out/'contact_sheet.jpg'),sheet)
    report={'backend':'official SAM2.1 Hiera tiny image predictor','independent_of_object_trajectory':True,'object_geometry_ROI_used':False,'manual_box_only':True,'object_mask_postprocessing':'Independent RGB base-component SAM pass unioned with whole-stand pass; image-only: keep positive-prompt-supported connected components >=30 pixels and fill isolated holes <=80 pixels; raw object SAM mask also retained. No mesh ROI or hand-mask subtraction.','purpose':'Independent visible silhouette diagnostic, not manually annotated pixel ground truth','frames':frames,'source_video':str(args.video.resolve()),'source_hands':str(args.hands.resolve()),'manual_prompts_sha256':sha(args.manual_object_prompts),'video_sha256':sha(args.video),'hands_sha256':sha(args.hands),'checkpoint_sha256':sha(args.checkpoint),'source_repo_commit':subprocess.check_output(['git','-C',str(ROOT/'third_party/sam2'),'rev-parse','HEAD'],text=True).strip(),'code_sha256':sha(__file__),'cuda_peak_allocated_gb':torch.cuda.max_memory_allocated()/1024**3,'elapsed_s':time.time()-start,'limitations':['Hand-mask negatives inherit hand detection and segmentation errors.','Manual boxes/points constrain SAM estimates; no mask IoU ground truth.','Tray and hand portions clipped by the image border remain unobserved.','Independently segmented classes can overlap; no forced partitioning or geometry-based cropping is used.']}
    (out/'report.json').write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2))

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--video',type=Path,required=True)
    p.add_argument('--hands',type=Path,required=True)
    p.add_argument('--objects',type=Path,help='required unless --manual-object-prompts is supplied')
    p.add_argument('--asset',type=Path,default=ROOT/'assets/phone_stand_v5/design.json')
    p.add_argument('--checkpoint',type=Path,default=ROOT/'weights/sam2/sam2.1_hiera_tiny.pt')
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--stride',type=int,default=15)
    p.add_argument('--manual-object-prompts',type=Path,help='independent manual RGB prompt JSON, bypassing object model')
    p.add_argument('--extra-frames',default='',help='additional original frames for depth alignment')
    p.add_argument('--frames',help='optional comma-separated source frame indices')
    args=p.parse_args()
    if args.manual_object_prompts:run_manual_prompts(args)
    elif args.objects:run(args)
    else:p.error('--objects or --manual-object-prompts is required')
