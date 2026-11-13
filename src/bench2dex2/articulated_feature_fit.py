"""Fit a known articulated asset from view-specific visible local features.

Unlike the early side-view tracker, this does not require a visible upper hinge.
All correspondences, pose priors and calibration assumptions are serialized.
"""
from __future__ import annotations
import argparse,hashlib,json
from pathlib import Path
import av,cv2,numpy as np
from scipy.optimize import least_squares
from scipy.ndimage import gaussian_filter1d
from .object_tracking import ry,project


def feature_points(q,design,features):
    p=np.array([design['parameters']['pivot_x'],0,design['dimensions_m']['lower_pivot_height']])
    R=ry(-q[0]);u=p+R@np.array([design['dimensions_m']['axis_distance'],0,0]);Rt=R@ry(np.pi-q[1])
    result=[]
    for item in features.values():
        x=np.asarray(item['local_xyz_m'])
        if item['body']=='base':result.append(x)
        elif item['body']=='arm':result.append(p+R@x)
        elif item['body']=='tray':result.append(u+Rt@x)
        else:raise ValueError('Tracking features must belong to base/arm/tray')
    return np.asarray(result)


def calibrate(ann,design):
    K=np.asarray(ann['camera_K'],float);cal=ann['calibration'];names=list(ann['features'])
    base=np.asarray(cal['base_local_xyz_m']);pixels=np.asarray(cal['base_xy_px'],float)
    ok,r,t=cv2.solvePnP(base,pixels,K,None,flags=cv2.SOLVEPNP_ITERATIVE)
    if not ok:raise ValueError('Base plane initialization failed')
    key={x['frame']:x for x in ann['keyframes']}
    initial=key[cal['initial_frame']]['points'];final=key[cal['final_frame']]['points']
    x0=np.r_[r.ravel(),t.ravel(),np.deg2rad(cal['final_q_initial_deg'])]
    def residual(x):
        out=list(((project(base,x,K)-pixels)*cal.get('base_weight',1.5)).ravel())
        for q,obs in [(np.zeros(2),initial),(x[6:8],final)]:
            pred=project(feature_points(q,design,ann['features']),x,K)
            for name,xy in obs.items():out.extend(pred[names.index(name)]-xy)
        return np.asarray(out)
    low=np.r_[np.full(6,-np.inf),np.zeros(2)];high=np.r_[np.full(6,np.inf),np.deg2rad([100,100])]
    fit=least_squares(residual,x0,bounds=(low,high),loss='soft_l1',f_scale=5,max_nfev=1000)
    return fit.x[:6],K,float(np.sqrt(np.mean(residual(fit.x)**2))),fit.x[6:]


def track(frames,ann):
    n=len(frames);names=list(ann['features']);m=len(names)
    xy=np.full((n,m,2),np.nan);fb=np.full((n,m),np.nan);source=np.zeros((n,m),np.uint8);best=np.full((n,m),np.inf)
    gray=[cv2.cvtColor(f,cv2.COLOR_BGR2GRAY) for f in frames];radius=ann.get('lk_radius_frames',15)
    for key in ann['keyframes']:
        anchor=key['frame']
        for name,point in key['points'].items():
            j=names.index(name);xy[anchor,j]=point;source[anchor,j]=1;fb[anchor,j]=0;best[anchor,j]=0
            for direction in [-1,1]:
                prev=np.array(point,np.float32).reshape(1,1,2)
                for step in range(1,radius+1):
                    i=anchor+step*direction
                    if not 0<=i<n:break
                    nxt,status,error=cv2.calcOpticalFlowPyrLK(gray[i-direction],gray[i],prev,None,winSize=(21,21),maxLevel=3)
                    if nxt is None or not status[0,0]:break
                    back,status2,_=cv2.calcOpticalFlowPyrLK(gray[i],gray[i-direction],nxt,None,winSize=(21,21),maxLevel=3)
                    if back is None or not status2[0,0]:break
                    distance=float(np.linalg.norm(back-prev))
                    if distance>1.5 or float(error[0,0])>22:break
                    x,y=nxt[0,0]
                    if not 0<=x<frames[i].shape[1] or not 0<=y<frames[i].shape[0]:break
                    if step<best[i,j]:xy[i,j]=[x,y];source[i,j]=2;fb[i,j]=distance;best[i,j]=step
                    prev=nxt
    return xy,source,fb


def run(a):
    ann=json.loads(a.annotations.read_text());design=json.loads((a.asset/'design.json').read_text())
    frames=[];times=[];pts=[]
    with av.open(str(a.video)) as video:
        for frame in video.decode(video=0):
            frames.append(frame.to_ndarray(format='bgr24'));times.append(float(frame.pts*frame.time_base));pts.append(frame.pts)
    n=len(frames);names=list(ann['features']);dynamic=np.array([x['body']!='base' for x in ann['features'].values()])
    ext,K,cal_error,final=calibrate(ann,design)
    xy,source,fb=track(frames,ann)
    raw=np.full((n,2),np.nan);direct=np.zeros((n,2),bool);rmse=np.full(n,np.nan);condition=np.full(n,np.nan)
    guess=np.zeros(2)
    for i in range(n):
        good=np.isfinite(xy[i]).all(1)&dynamic
        if good.sum()<2:continue
        def fun(q):return (project(feature_points(q,design,ann['features']),ext,K)[good]-xy[i,good]).ravel()
        fit=least_squares(fun,np.clip(guess,1e-6,np.deg2rad(100)-1e-6),bounds=(np.zeros(2),np.deg2rad([100,100])),loss='soft_l1',f_scale=5,max_nfev=100)
        guess=fit.x;error=np.sqrt(np.mean(fun(guess)**2));rmse[i]=error
        sv=np.linalg.svd(fit.jac,compute_uv=False);condition[i]=sv[-1]/max(sv[0],1e-9)
        if error<18 and condition[i]>.01:
            raw[i]=guess;direct[i]=True
    for interval in ann['folded_prior_intervals']:
        s=slice(interval['start_frame'],interval['end_frame']+1);raw[s]=np.deg2rad(interval['main_pose_prior_deg']);direct[s]=False
    q=np.full((n,4),np.nan)
    for j in range(2):
        valid=np.flatnonzero(np.isfinite(raw[:,j]));assert len(valid)>=2
        q[:,j]=gaussian_filter1d(np.interp(np.arange(n),valid,raw[valid,j]),1.0)
    T=np.eye(4);T[:3,:3]=cv2.Rodrigues(ext[:3])[0];T[:3,3]=ext[3:6]
    body=np.zeros((n,7));body[:,6]=1
    predicted=np.array([feature_points(p[:2],design,ann['features']) for p in q])
    projections=np.array([project(p,ext,K) for p in predicted]);error=np.linalg.norm(projections-xy,axis=-1)
    valid=direct.all(1);a.output.parent.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(a.output,timestamp_s=times,source_pts=pts,object_joint_q_rad=q,main_joint_observed_q_rad=raw,
        main_joint_observed=direct,base_pose_world=body,base_pose_observed=np.zeros(n,bool),camera_K=K,
        camera_T_world=np.repeat(T[None],n,0),valid=valid,inferred=~valid,reprojection_error_px=rmse,
        upper_hinge_reprojection_error_px=np.full(n,np.nan),feature_reprojection_error_px=error,
        feature_xy_px=xy,feature_source=source,feature_fb_error_px=fb,feature_names=np.array(names),
        feature_model_world_m=predicted,feature_model_projected_px=projections,joint_fit_jacobian_ratio=condition,
        hook_joint_observed=np.zeros((n,2),bool))
    held=[]
    for key in ann.get('heldout_validation_keyframes',[]):
        i=key['frame'];held.append({'frame':i,'errors_px':{name:float(np.linalg.norm(projections[i,names.index(name)]-p)) for name,p in key['points'].items()}})
    writer=av.open(str(a.output.with_name('object_overlay.mp4')),'w');stream=writer.add_stream('libx264',rate=30)
    stream.width=960;stream.height=540;stream.pix_fmt='yuv420p';stream.options={'crf':'20','preset':'fast'}
    keys=set(ann.get('review_frames',[0,150,200,240,270,360]))
    for i,frame in enumerate(frames):
        im=frame.copy()
        for j,p in enumerate(projections[i]):
            if np.isfinite(p).all():
                x,y=np.rint(p).astype(int)
                if -50<=x<=1010 and -50<=y<=590:cv2.circle(im,(x,y),4,(0,220,20),-1)
            if source[i,j]>0:cv2.circle(im,tuple(np.rint(xy[i,j]).astype(int)),6,(40,80,255),1)
        cv2.rectangle(im,(0,0),(960,55),(20,20,20),-1)
        cv2.putText(im,f'Oblique view | frame {i} | q={np.rad2deg(q[i,0]):.1f},{np.rad2deg(q[i,1]):.1f} deg | '+('point-assisted' if valid[i] else 'inferred/prior'),(10,24),0,.60,(250,250,250),1)
        cv2.putText(im,'Green: known-asset projection / red: visible feature tracks. Hidden upper hinge is NOT annotated.',(10,46),0,.48,(250,250,250),1)
        for packet in stream.encode(av.VideoFrame.from_ndarray(im,format='bgr24')):writer.mux(packet)
        if i in keys:cv2.imwrite(str(a.output.with_name(f'object_overlay_{i:04d}.jpg')),im)
    for packet in stream.encode():writer.mux(packet)
    writer.close()
    report={'method':'View-specific known-asset features + local bidirectional LK + constrained 2-axis fitting',
        'frames':n,'camera_K':K.tolist(),'camera_T_world':T.tolist(),'calibration_coordinate_rms_px':cal_error,
        'point_assisted_both_joints':int(valid.sum()),'inferred_or_prior_frames':int((~valid).sum()),
        'feature_names':names,'feature_reprojection_median_px':float(np.nanmedian(error)),
        'joint_angle_ranges_deg':np.rad2deg(np.array([q[:,:2].min(0),q[:,:2].max(0)])).tolist(),
        'heldout_validation':held,'source_video_sha256':hashlib.sha256(a.video.read_bytes()).hexdigest(),
        'annotation_sha256':hashlib.sha256(a.annotations.read_bytes()).hexdigest(),
        'code_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        'limitations':ann['limitations']+['Point-assisted means model-supported 2D fit, not directly measured joint angles or 3D truth.',
        'Forward/backward LK can track an occluder; no claim of dense learned point tracking.',
        'Occluded upper hinge position is inferred from visible tray features and known geometry.']}
    a.output.with_suffix('.json').write_text(json.dumps(report,indent=2,ensure_ascii=False));print(json.dumps(report,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--video',type=Path,required=True);p.add_argument('--asset',type=Path,required=True)
    p.add_argument('--annotations',type=Path,required=True);p.add_argument('--output',type=Path,required=True);run(p.parse_args())
