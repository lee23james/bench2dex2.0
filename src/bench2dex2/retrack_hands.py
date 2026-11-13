"""Re-run the local detector while preserving both candidates for temporal ID."""
from __future__ import annotations
import argparse,hashlib,json
from fractions import Fraction
from pathlib import Path
import av
import mediapipe as mp
import numpy as np
from .hand_identity import assign_candidates


def run(video,model,output,*,active_first_frame=None,active_last_frame=None,swap_identities=False):
    video,model,output=map(lambda x:Path(x).resolve(),(video,model,output))
    if (active_first_frame is None)!=(active_last_frame is None):
        raise ValueError('Supply both active-first-frame and active-last-frame')
    if active_first_frame is not None and not 0<=active_first_frame<=active_last_frame:
        raise ValueError('Active frame range must be ordered and nonnegative')
    opts=mp.tasks.vision.HandLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(model)),
        running_mode=mp.tasks.vision.RunningMode.VIDEO,num_hands=2,
        min_hand_detection_confidence=.35,min_hand_presence_confidence=.35,
        min_tracking_confidence=.35)
    times=[];pts_src=[];all_xy=[];all_xyz=[];all_labels=[];all_scores=[]
    with av.open(str(video)) as container,mp.tasks.vision.HandLandmarker.create_from_options(opts) as detector:
        stream=container.streams.video[0];first=None;last_ms=-1
        for index,frame in enumerate(container.decode(stream)):
            if frame.pts is None or frame.time_base is None:raise ValueError('Missing source PTS')
            ts=float(frame.pts*frame.time_base);first=ts if first is None else first
            if times and ts<=times[-1]:raise ValueError('Non-monotonic source PTS')
            ms=int(round((ts-first)*1000));ms=max(ms,last_ms+1);last_ms=ms
            rgb=frame.to_ndarray(format='rgb24');res=detector.detect_for_video(
                mp.Image(image_format=mp.ImageFormat.SRGB,data=rgb),ms)
            xy=np.full((2,21,2),np.nan,np.float32);xyz=np.full((2,21,3),np.nan,np.float32)
            labels=np.full(2,'',dtype='U5');scores=np.full(2,np.nan,np.float32)
            for k,(landmarks,cats) in enumerate(zip(res.hand_landmarks,res.handedness)):
                if k>=2 or not cats or len(landmarks)!=21:continue
                c=max(cats,key=lambda z:z.score);labels[k]=c.category_name;scores[k]=c.score
                xy[k]=[(p.x*rgb.shape[1],p.y*rgb.shape[0]) for p in landmarks]
                if k<len(res.hand_world_landmarks) and len(res.hand_world_landmarks[k])==21:
                    xyz[k]=[(p.x,p.y,p.z) for p in res.hand_world_landmarks[k]]
            times.append(ts);pts_src.append(frame.pts);all_xy.append(xy);all_xyz.append(xyz)
            all_labels.append(labels);all_scores.append(scores)
            if index%100==0:print(f'frame={index} hands={sum(bool(x) for x in labels)}',flush=True)
    all_xy=np.asarray(all_xy);all_xyz=np.asarray(all_xyz);all_labels=np.asarray(all_labels);all_scores=np.asarray(all_scores)
    assigned,slot_candidate,ambiguous=assign_candidates(all_xy,all_labels,all_scores)
    if swap_identities:
        assigned=assigned[:,::-1].copy();slot_candidate=slot_candidate[:,::-1].copy()
    n=len(times);out_xyz=np.full((n,2,21,3),np.nan,np.float32);det=np.zeros((n,2),bool);scores=np.full((n,2),np.nan,np.float32)
    for i in range(n):
        if ambiguous[i]:continue
        for s in range(2):
            k=slot_candidate[i,s]
            if k>=0:out_xyz[i,s]=all_xyz[i,k];scores[i,s]=all_scores[i,k];det[i,s]=True
    output.parent.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(output,timestamp_s=np.asarray(times),source_pts=np.asarray(pts_src),
        image_xy_px=assigned,local_xyz_m=out_xyz,detected=det,handedness_score=scores,
        hand_identity_ambiguous=ambiguous,candidate_xy_px=all_xy,candidate_local_xyz_m=all_xyz,
        candidate_labels=all_labels,candidate_scores=all_scores,slot_candidate_index=slot_candidate,
        frame_index=np.arange(n),hand_order=np.asarray(['left','right']))
    frame_ids=np.arange(n)
    if active_first_frame is not None:
        active=(frame_ids>=active_first_frame)&(frame_ids<=active_last_frame)
        if not active.any():raise ValueError('Active frame range has no source frames')
        range_source='explicit per-video frame range, based on manual visual review'
    elif video.stem=='phone_stand_side':
        active=(np.asarray(times)>=4.5)&(np.asarray(times)<=14.3)
        range_source='legacy side-video window 4.5..14.3s; applies only to phone_stand_side'
    else:
        active=None;range_source='not specified; no active-interval visibility score calculated'
    active_summary=None if active is None else {
        'first_frame':int(frame_ids[active][0]),'last_frame':int(frame_ids[active][-1]),
        'start_s':float(np.asarray(times)[active][0]),'end_s':float(np.asarray(times)[active][-1]),
        'frame_count':int(active.sum()),'detected_counts_by_slot':det[active].sum(0).tolist(),
        'detected_fraction_by_slot':det[active].mean(0).tolist(),
        'both_hands_detected_count':int(det[active].all(1).sum()),
        'both_hands_detected_fraction':float(det[active].all(1).mean()),'source':range_source}
    meta={'backend':'MediaPipe Tasks + temporal data association','frames':n,
        'source_video':str(video),'hand_order':['left','right'],
        'identity_ambiguity_frames':int(ambiguous.sum()),'detected_by_slot':det.sum(0).tolist(),
        'whole_clip_detected_fraction_by_slot':det.mean(0).tolist(),
        'active_interval':active_summary,
        'active_both_hands_fraction':None if active_summary is None else active_summary['both_hands_detected_fraction'],
        'identity_slots_swapped_after_visual_review':swap_identities,
        'source_video_sha256':hashlib.sha256(video.read_bytes()).hexdigest(),
        'model_sha256':hashlib.sha256(model.read_bytes()).hexdigest(),
        'identity_method':'Hungarian-like exhaustive assignment of up to two candidates; CV wrist prediction + handedness prior; near-tie frames rejected',
        'notes':['Candidate landmarks and labels are preserved for audit.','Metric scale, camera depth, occlusion accuracy and contact are not estimated by association.']}
    output.with_suffix('.json').write_text(json.dumps(meta,indent=2))
    print(json.dumps(meta,indent=2));return meta

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--video',required=True);p.add_argument('--model',required=True);p.add_argument('--output',required=True)
    p.add_argument('--active-first-frame',type=int);p.add_argument('--active-last-frame',type=int)
    p.add_argument('--swap-identities',action='store_true',help='Swap assigned slots only after per-video visual identity review; raw candidates remain unchanged')
    a=p.parse_args();run(a.video,a.model,a.output,active_first_frame=a.active_first_frame,active_last_frame=a.active_last_frame,swap_identities=a.swap_identities)
