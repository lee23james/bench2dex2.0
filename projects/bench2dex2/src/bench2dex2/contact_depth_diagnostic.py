"""Estimate whether a shared hand-scale correction could explain contact gaps.

This is a diagnostic only. Contact phases are manually assumed and component
axis-aligned boxes are deliberately treated as generous contact regions.
"""
from __future__ import annotations
import argparse,json
from pathlib import Path
import numpy as np
from scipy.optimize import minimize_scalar
from .assemble import lift_hand
from .preview import load_asset,object_boxes

CONTACTS=[
 {'side':0,'start_s':4.6,'end_s':14.3,'body':0,'landmarks':[0,5,9,13,17],'name':'left_support_base'},
 {'side':1,'start_s':6.3,'end_s':10.45,'body':1,'landmarks':[4,8],'name':'right_manipulate_arm'},
 {'side':1,'start_s':10.5,'end_s':14.3,'body':2,'landmarks':[4,8],'name':'right_adjust_tray'}]

def run(bundle,asset,output,stride=6):
 x=np.load(bundle);t=x['timestamp_s'];boxes=object_boxes(x,asset);K=x['camera_K'];T=x['camera_T_world'];
 results=[];scales=np.arange(.75,1.251,.025)
 for spec in CONTACTS:
  s=spec['side'];sel=np.flatnonzero((t>=spec['start_s'])&(t<=spec['end_s'])&x['hand_detected'][:,s]&x['object_valid'])[::stride]
  samples=[]
  for i in sel:
   lo,hi=np.nanmin(boxes[i,spec['body']],axis=0),np.nanmax(boxes[i,spec['body']],axis=0)
   corners=np.array([[lo[k] if not (j&(1<<k)) else hi[k] for k in range(3)] for j in range(8)])
   cam=corners@T[i,:3,:3].T+T[i,:3,3]
   objlo,objhi=cam.min(0),cam.max(0)
   samples.append((i,objlo,objhi))
  def evaluate(scale):
   errors=[]
   for i,lo,hi in samples:
    fit=lift_hand(x['hand_keypoints_local_m'][i,s]*scale,x['hand_keypoints_image_px'][i,s],K,T[i],max_error_px=30)
    if fit is None:continue
    points=fit[1][spec['landmarks']]
    outside=np.maximum(np.maximum(lo-points,points-hi),0.)
    errors.extend(np.linalg.norm(outside,axis=1))
   return np.asarray(errors)
  def loss(scale):
   e=evaluate(scale)
   return (np.median(e) if len(e) else .25)+.025*((scale-1)/.08)**2
  fit=minimize_scalar(loss,bounds=(.75,1.25),method='bounded',options={'xatol':.002})
  raw=evaluate(1.0);adjust=evaluate(fit.x)
  results.append({'contact_hypothesis':spec['name'],'hand_slot':['left','right'][s],
      'asset_component':['base','arm','tray'][spec['body']], 'frames_used':len(samples),
      'hypothesized_interval_s':[spec['start_s'],spec['end_s']],
      'raw_hand_scale':1.0,'best_shared_scale_under_contact_prior':float(fit.x),
      'aabb_gap_median_raw_mm':float(np.median(raw)*1000) if len(raw) else None,
      'aabb_gap_median_candidate_mm':float(np.median(adjust)*1000) if len(adjust) else None,
      'candidate_scale_is_metric_truth':False})
 report={'status':'exploratory_contact_prior_diagnostic_not_accepted_reconstruction',
     'source_bundle':str(bundle),'stride_frames':stride,
     'method':'per-frame perspective refit with one global hand-local scale per hand/task phase; minimize fingertip/palm point distance to projected asset-component AABB with scale prior',
     'limitations':['Contact phase and landmarks are hypotheses, not measured contact labels.',
      'AABB is not the mesh surface and can understate distance.',
      'Monocular reprojection cannot identify depth scale without the contact prior.',
      'This does not edit the reference bundle or establish correct contact/kinematics.'],
     'results':results}
 Path(output).write_text(json.dumps(report,indent=2,ensure_ascii=False));print(json.dumps(report,indent=2,ensure_ascii=False))

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--bundle',required=True);p.add_argument('--asset',required=True);p.add_argument('--output',required=True);p.add_argument('--stride',type=int,default=6);a=p.parse_args();run(a.bundle,a.asset,a.output,a.stride)
