"""Manual-assisted articulated reference, with explicit unobserved-state masks.

This is a known-asset prototype, not Do As I Do's learned reconstruction backend.
The pinhole camera is fitted under a static-base/camera and assumed-focal prior.
Only kinematically constrained main-joint references are estimated; no forces,
contact truth or robot executability are inferred.
"""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import cv2
import numpy as np
from scipy.optimize import least_squares
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.transform import Rotation

NAMES = ('lower', 'upper', 'tray_top', 'hook')


def ry(a):
    c,s=np.cos(a),np.sin(a)
    return np.array([[c,0,s],[0,1,0],[-s,0,c]])


def model_points(q, design):
    a,b=q
    p=np.array([design['parameters']['pivot_x'],0,design['dimensions_m']['lower_pivot_height']])
    u=p+ry(-a)@np.array([design['dimensions_m']['axis_distance'],0,0])
    rt=ry(-a)@ry(np.pi-b)
    prm=design['parameters']
    return np.array([p+[0,-prm['lower_hinge_width']/2,0],
                     u+[0,-prm['upper_hinge_width']/2,0],
                     u+rt@np.array([-prm['tray_hinge_from_top'],-design['dimensions_m']['tray'][1]/2,prm['tray_hinge_offset']]),
                     u+rt@np.array([design['dimensions_m']['tray'][0]-prm['tray_hinge_from_top']-.004,-prm['hook_center_spacing']/2,prm['tray_hinge_offset']-prm['hook_pivot_setback']])])


def project(points, extrinsic, K):
    return cv2.projectPoints(np.asarray(points,dtype=float),extrinsic[:3],extrinsic[3:6],K,None)[0].reshape(-1,2)


def fit_camera(annotation, design):
    prior=annotation['camera_prior']
    K=np.array([[prior['fx_px'],0,prior['cx_px']],[0,prior['fy_px'],prior['cy_px']],[0,0,1.]])
    byframe={x['frame']:x for x in annotation['keyframes']}
    initial=byframe[annotation['calibration']['initial_frame']]['points']
    final=byframe[annotation['calibration']['final_frame']]['points']
    l,w,h=design['dimensions_m']['base']
    base=np.array([[0,-w/2,h],[l,-w/2,h],[l,w/2,h],[0,w/2,h]])
    e=.2
    r=np.array([[1,0,0],[0,-np.sin(e),-np.cos(e)],[0,np.cos(e),-np.sin(e)]])
    x0=np.r_[Rotation.from_matrix(r).as_rotvec(),[-.06,.05,.6],np.deg2rad([66,60])]
    def residual(x):
        out=[]
        for q,ann in [(np.zeros(2),initial),(x[6:8],final)]:
            pred=project(model_points(q,design),x,K)
            for k,v in ann.items():out.extend(pred[NAMES.index(k)]-v)
        out.extend((project(base,x,K)-annotation['calibration']['base_top_corners_px']).ravel())
        return np.asarray(out)
    fit=least_squares(residual,x0,loss='soft_l1',f_scale=4,max_nfev=1000)
    return fit.x[:6], K, float(np.sqrt(np.mean(residual(fit.x)**2))), fit.x[6:8]


def track_points(frames, annotation, radius=12):
    """Local LK tracks around manual anchors; reject forward/backward drift.

    Reinitialization prevents a lost point from traversing an entire occlusion.
    LK consistency does not prove a feature is on the correct object.
    """
    n=len(frames)
    xy=np.full((n,4,2),np.nan); fb=np.full((n,4),np.nan)
    source=np.zeros((n,4),np.uint8) # 0 missing, 1 manual, 2 local LK
    best=np.full((n,4),np.inf)
    gray=[cv2.cvtColor(f,cv2.COLOR_BGR2GRAY) for f in frames]
    for key in annotation['keyframes']:
        anchor=key['frame']
        for name,point in key['points'].items():
            j=NAMES.index(name)
            xy[anchor,j]=point;fb[anchor,j]=0;source[anchor,j]=1;best[anchor,j]=0
            for direction in [-1,1]:
                prev=np.array(point,dtype=np.float32).reshape(1,1,2)
                for step in range(1,radius+1):
                    t=anchor+direction*step; before=t-direction
                    if not 0<=t<n:break
                    nxt,status,error=cv2.calcOpticalFlowPyrLK(gray[before],gray[t],prev,None,winSize=(21,21),maxLevel=3)
                    if nxt is None or not status[0,0]:break
                    back,status2,_=cv2.calcOpticalFlowPyrLK(gray[t],gray[before],nxt,None,winSize=(21,21),maxLevel=3)
                    err=float(np.linalg.norm(back-prev)) if back is not None else np.inf
                    if not status2[0,0] or err>1.5 or float(error[0,0])>22:break
                    p=nxt[0,0]
                    if not (0<=p[0]<frames[t].shape[1] and 0<=p[1]<frames[t].shape[0]):break
                    if step<best[t,j]:
                        xy[t,j]=p;fb[t,j]=err;source[t,j]=2;best[t,j]=step
                    prev=nxt
    return xy,fb,source


def estimate_joints(xy, ext, K, design, annotation):
    n=len(xy); raw=np.full((n,2),np.nan); rmse=np.full(n,np.nan)
    direct=np.zeros((n,2),bool)
    # A named visible folded pose is a human prior, not a point-derived observation.
    for key in annotation['keyframes']:
        if 'main_pose_prior_deg' in key:raw[key['frame']]=np.deg2rad(key['main_pose_prior_deg'])
    guess=np.zeros(2)
    for t in range(n):
        obs=xy[t];good=np.isfinite(obs).all(1)
        if not good[1]:continue
        # q1 uses the upper hinge centre. q2 uses tray edge orientation only:
        # this avoids treating uncertain tray dimensions as exact scale evidence.
        has_edge=good[2] and good[3]
        def residual(q):
            pred=project(model_points(q,design),ext,K)
            out=list(pred[1]-obs[1])
            if has_edge:
                v=pred[3]-pred[2];v/=np.linalg.norm(v)
                vobs=obs[3]-obs[2];vobs/=np.linalg.norm(vobs)
                out.extend(100*(v-vobs))
            return out
        fit=least_squares(residual,np.clip(guess,1e-8,np.deg2rad(100)-1e-8),bounds=(np.zeros(2),np.deg2rad([100,100])),max_nfev=70)
        guess=fit.x
        pixel_error=float(np.linalg.norm(project(model_points(guess,design),ext,K)[1]-obs[1]))
        rmse[t]=pixel_error
        if pixel_error<18:
            raw[t,0]=guess[0];direct[t,0]=True
            if has_edge:
                raw[t,1]=guess[1];direct[t,1]=True
    # Folded pose prior takes precedence over poorly conditioned folded geometry.
    for key in annotation['keyframes']:
        if 'main_pose_prior_deg' in key:
            raw[key['frame']]=np.deg2rad(key['main_pose_prior_deg']);direct[key['frame']]=False
    for segment in annotation.get("folded_prior_intervals", []):
        span=slice(segment["start_frame"],segment["end_frame"]+1)
        raw[span]=np.deg2rad(segment["main_pose_prior_deg"]);direct[span]=False
    q=np.full((n,4),np.nan)
    for j in range(2):
        ok=np.isfinite(raw[:,j]);idx=np.flatnonzero(ok)
        if len(idx)<2:raise RuntimeError(f'Not enough evidence for main joint {j}')
        q[:,j]=gaussian_filter1d(np.interp(np.arange(n),idx,raw[ok,j]),1.2,mode="nearest")
    return q,raw,direct,rmse


def run(video, asset, annotations, output):
    annotation=json.loads(annotations.read_text());design=json.loads((asset/'design.json').read_text())
    cap=cv2.VideoCapture(str(video));fps=cap.get(cv2.CAP_PROP_FPS)
    frames=[];timestamps=[]
    while True:
        ok,im=cap.read()
        if not ok:break
        frames.append(im);timestamps.append(cap.get(cv2.CAP_PROP_POS_MSEC)/1000)
    cap.release()
    if not frames:raise RuntimeError(f'Cannot decode {video}')
    timestamps=np.asarray(timestamps);timestamp_source='OpenCV decoder POS_MSEC'
    if np.any(np.diff(timestamps)<=0):
        timestamps=np.arange(len(frames))/fps;timestamp_source='nominal FPS fallback; not original PTS'
    ext,K,calib_error,final=fit_camera(annotation,design)
    xy,fb,source=track_points(frames,annotation)
    q,raw,direct,err=estimate_joints(xy,ext,K,design,annotation)
    valid=direct.all(1);inferred=~valid
    feature_error=np.full((len(frames),4),np.nan)
    for t in range(len(frames)):
        pred=project(model_points(q[t,:2],design),ext,K)
        good=np.isfinite(xy[t]).all(1)
        feature_error[t,good]=np.linalg.norm(pred[good]-xy[t,good],axis=1)
    reprojection=np.full(len(frames),np.nan)
    any_feature=np.isfinite(feature_error).any(1)
    reprojection[any_feature]=np.sqrt(np.nanmean(feature_error[any_feature]**2,axis=1))
    holdout=[]
    for key in annotation.get('heldout_validation_keyframes',[]):
        pred=project(model_points(q[key['frame'],:2],design),ext,K)
        errors={name:float(np.linalg.norm(pred[NAMES.index(name)]-point)) for name,point in key['points'].items()}
        holdout.append({'frame':key['frame'],'point_error_px':errors})
    T=np.eye(4);T[:3,:3]=cv2.Rodrigues(ext[:3])[0];T[:3,3]=ext[3:6]
    poses=np.zeros((len(frames),7));poses[:,6]=1
    output.parent.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(output,timestamp_s=timestamps,object_joint_q_rad=q,
        main_joint_observed_q_rad=raw,main_joint_observed=direct,
        base_pose_world=poses,base_pose_observed=np.zeros(len(frames),bool),
        camera_K=K,camera_T_world=np.repeat(T[None],len(frames),0),
        valid=valid,inferred=inferred,reprojection_error_px=reprojection,
        upper_hinge_reprojection_error_px=err,feature_reprojection_error_px=feature_error,
        feature_xy_px=xy,feature_source=source,feature_fb_error_px=fb,
        hook_joint_observed=np.zeros((len(frames),2),bool))
    writer=cv2.VideoWriter(str(output.with_name('object_overlay.mp4')),cv2.VideoWriter_fourcc(*'mp4v'),fps,(frames[0].shape[1],frames[0].shape[0]))
    for t,im in enumerate(frames):
        im=im.copy();pred=project(model_points(q[t,:2],design),ext,K)
        colour=(40,210,40) if valid[t] else (0,170,255)
        cv2.line(im,tuple(pred[0].astype(int)),tuple(pred[1].astype(int)),colour,3)
        cv2.line(im,tuple(pred[2].astype(int)),tuple(pred[3].astype(int)),colour,3)
        for j,p in enumerate(xy[t]):
            if np.isfinite(p).all():cv2.circle(im,tuple(p.round().astype(int)),4,(255,80,80),-1)
        label='POINT-ASSISTED ESTIMATE' if valid[t] else 'INFERRED / PARTIAL EVIDENCE'
        cv2.rectangle(im,(0,0),(im.shape[1],63),(20,20,20),-1)
        cv2.putText(im,f'{t:04d} {timestamps[t]:.2f}s  q={np.rad2deg(q[t,0]):.1f},{np.rad2deg(q[t,1]):.1f} deg  {label}',(10,24),cv2.FONT_HERSHEY_SIMPLEX,.56,colour,1,cv2.LINE_AA)
        cv2.putText(im,'Known-asset pinhole fit; assumed focal/static base; hooks unknown; NOT physical execution',(10,49),cv2.FONT_HERSHEY_SIMPLEX,.48,(240,240,240),1,cv2.LINE_AA)
        writer.write(im)
        if t in [0,210,240,330,440,500]:cv2.imwrite(str(output.with_name(f'object_overlay_{t:04d}.jpg')),im)
    writer.release()
    report={
        'method':'manual keyframe-assisted local LK + pinhole articulated two-axis fit',
        'status':'uncalibrated geometric prototype; not ground truth or physical trajectory',
        'frame_count':len(frames),'timestamp_source':timestamp_source,
        'joint_order':['lower_hinge','upper_hinge','hook_left_hinge','hook_right_hinge'],
        'coordinates':{'world':'asset base frame: X base rear->front, Y across width, Z up; m, radians','base_pose_world':'xyz + xyzw quaternion; fixed identity ASSUMPTION','camera_T_world':'4x4 world-to-camera transform: p_camera = R @ p_world + t; camera X right Y down Z forward','camera_K':'fixed pinhole K, assumed fx=fy=1200 px'},
        'camera_calibration_rms_coordinate_px':calib_error,
        'upper_hinge_reprojection_median_px':float(np.nanmedian(err)),
        'upper_hinge_reprojection_p95_px':float(np.nanpercentile(err,95)),
        'frames_with_both_main_joints_point_assisted':int(valid.sum()),
        'frames_with_inferred_or_partial_main_joints':int(inferred.sum()),
        'main_joint_min_deg':np.rad2deg(q[:,:2].min(0)).tolist(),
        'main_joint_max_deg':np.rad2deg(q[:,:2].max(0)).tolist(),
        'main_joint_final_deg':np.rad2deg(q[-1,:2]).tolist(),
        'manual_keyframes':len(annotation['keyframes']),
        'heldout_2d_validation':holdout,
        'feature_reprojection_median_px':float(np.nanmedian(reprojection)),
        'temporal_filter':'Gaussian sigma=1.2 frames applied after missing-angle linear interpolation; raw angle estimates also stored',
        'max_frame_delta_deg':np.rad2deg(abs(np.diff(q[:,:2],axis=0)).max(0)).tolist(),
        'feature_source_encoding':{'0':'missing','1':'manual','2':'local LK with FB rejection'},
        'valid_definition':'both main joint angles supported by image point tracks and upper-hinge residual <18 px; NOT calibrated 3D validity or collision validity',
        'inferred_definition':'at least one main joint obtained by interpolation/hold or folded pose prior',
        'hook_state':'NaN for both hook angles: not observed; nominal rendering pose must be separate',
        'limitations':annotation['limitations']+['Local LK can track an occluder despite passing forward/backward test; no segmentation used.','Fitting residual is supplemented by three held-out manual 2D frames; no held-out 3D ground truth validation.'],
        'video_sha256':hashlib.sha256(video.read_bytes()).hexdigest(),
        'asset_design_sha256':hashlib.sha256((asset/'design.json').read_bytes()).hexdigest(),
        'annotations_sha256':hashlib.sha256(annotations.read_bytes()).hexdigest()}
    output.with_suffix('.json').write_text(json.dumps(report,indent=2,ensure_ascii=False))
    print(json.dumps(report,indent=2,ensure_ascii=False))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--video',type=Path,required=True)
    p.add_argument('--asset',type=Path,required=True)
    p.add_argument('--annotations',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    args=p.parse_args();run(args.video,args.asset,args.annotations,args.output)

if __name__=='__main__':main()
