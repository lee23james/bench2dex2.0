"""Temporal identity assignment for two hand detections in one camera."""
from __future__ import annotations
from itertools import permutations
import numpy as np


def _predict(history, frame):
    if not history:
        return None
    f0,p0=history[-1]
    if frame-f0>8:
        return None
    if len(history)<2:
        return p0.copy()
    f1,p1=history[-2]
    dt=max(f0-f1,1)
    velocity=(p0-p1)/dt
    return p0+velocity*min(frame-f0,5)


def assign_candidates(image_xy, labels, scores, max_step_px=260.0):
    """Assign per-frame candidate landmarks to stable left/right slots.

    Uses handedness as a soft prior and temporally predicted wrist location as
    identity evidence. Ambiguous assignments are explicitly withheld.
    """
    n=len(image_xy);xy_out=np.full((n,2,21,2),np.nan,np.float32)
    slot_candidate=np.full((n,2),-1,np.int8);identity_ambiguous=np.zeros(n,bool)
    histories=[[],[]]
    for frame in range(n):
        pts=image_xy[frame]; labs=labels[frame]; scr=scores[frame]
        present=[k for k in range(min(len(pts),2)) if labs[k] in ('Left','Right') and np.isfinite(pts[k,0]).all()]
        count=len(present)
        if not count: continue
        # Explore all assignments, including leaving a candidate unmatched.
        options=[]
        if count==1:
            options=[(slot,) for slot in range(2)]
        else:
            options=[(0,1),(1,0)]
        scored=[]
        for assignment in options:
            cost=0.0;valid=True
            for local_candidate,slot in enumerate(assignment):
                candidate=present[local_candidate]
                wrist=pts[candidate,0]
                pred=_predict(histories[slot],frame)
                label_slot=0 if labs[candidate]=='Left' else 1
                label_cost=0.0 if label_slot==slot else 0.65
                motion=0.0 if pred is None else float(np.linalg.norm(wrist-pred))/100.0
                if pred is not None and np.linalg.norm(wrist-pred)>max_step_px:
                    valid=False;break
                cost+=motion+label_cost-0.05*float(scr[candidate])
            if valid: scored.append((cost,assignment))
        if not scored:
            # A hand can move behind an occluder or the detector may switch
            # crops. Reacquire both identities from their handedness priors.
            histories=[[],[]];scored=[]
            for assignment in options:
                cost=0.0
                for local_candidate,slot in enumerate(assignment):
                    candidate=present[local_candidate];label_slot=0 if labs[candidate]=='Left' else 1
                    cost+=(0.0 if label_slot==slot else .65)-.05*float(scr[candidate])
                scored.append((cost,assignment))
            scored.sort(key=lambda x:x[0])
        scored.sort(key=lambda x:x[0])
        best,assignment=scored[0]
        if count==2 and len(scored)>1 and scored[1][0]-best<0.18:
            identity_ambiguous[frame]=True;continue
        for local_candidate,slot in enumerate(assignment):
            candidate=present[local_candidate]
            xy_out[frame,slot]=pts[candidate]
            slot_candidate[frame,slot]=candidate
            histories[slot].append((frame,pts[candidate,0].astype(float)))
            histories[slot]=histories[slot][-4:]
    return xy_out,slot_candidate,identity_ambiguous
