"""Refit existing annotated/tracked stand evidence at a shared estimated focal.

Keeps the source observations and missing hooks; changes camera gauge and main
joint estimates together. This is not measured camera calibration.
"""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import cv2
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from bench2dex2.object_tracking import fit_camera,estimate_joints,model_points,project,NAMES


def main():
    p=argparse.ArgumentParser();p.add_argument('--focal',type=float,default=768.)
    p.add_argument('--output',type=Path,default=ROOT/'runs/reconstruction_components/shared_camera')
    a=p.parse_args();a.output.mkdir(parents=True,exist_ok=True)
    source=ROOT/'runs/20261112_temporal_identity/object_track.npz'
    old=dict(np.load(source));ann=json.loads((ROOT/'configs/phone_stand_side_annotations.json').read_text())
    design=json.loads((ROOT/'assets/phone_stand_v5/design.json').read_text())
    ann['camera_prior'].update(fx_px=a.focal,fy_px=a.focal,cx_px=479.5,cy_px=269.5,
                               status='shared estimated focal rounded from MoGe sequence median; not calibrated')
    ext,K,calib_error,final=fit_camera(ann,design)
    q,raw,direct,err=estimate_joints(old['feature_xy_px'],ext,K,design,ann)
    feat=np.full_like(old['feature_reprojection_error_px'],np.nan)
    for i in range(len(q)):
        pred=project(model_points(q[i,:2],design),ext,K)
        good=np.isfinite(old['feature_xy_px'][i]).all(1)
        feat[i,good]=np.linalg.norm(pred[good]-old['feature_xy_px'][i,good],axis=1)
    rmse=np.full(len(q),np.nan);ok=np.isfinite(feat).any(1)
    rmse[ok]=np.sqrt(np.nanmean(feat[ok]**2,axis=1))
    T=np.eye(4);T[:3,:3]=cv2.Rodrigues(ext[:3])[0];T[:3,3]=ext[3:6]
    old.update(camera_K=K,camera_T_world=np.repeat(T[None],len(q),0),object_joint_q_rad=q,
               main_joint_observed_q_rad=raw,main_joint_observed=direct,valid=direct.all(1),
               inferred=~direct.all(1),feature_reprojection_error_px=feat,reprojection_error_px=rmse,
               upper_hinge_reprojection_error_px=err)
    np.savez_compressed(a.output/'object_track.npz',**old)
    held=[]
    for key in ann.get('heldout_validation_keyframes',[]):
        pred=project(model_points(q[key['frame'],:2],design),ext,K)
        held.append({'frame':key['frame'],'point_errors_px':{name:float(np.linalg.norm(pred[NAMES.index(name)]-xy)) for name,xy in key['points'].items()}})
    record={'source':str(source),'source_sha256':hashlib.sha256(source.read_bytes()).hexdigest(),
            'camera_K':K.tolist(),'camera_T_world':T.tolist(),'fit_coordinate_rms_px':calib_error,
            'observed_feature_rms_px_median':float(np.nanmedian(rmse)),
            'heldout':held,'final_main_q_deg':np.rad2deg(q[-1,:2]).tolist(),
            'limitations':['Shared focal is inferred, not a camera measurement.',
            'Static base and camera remain assumptions.','Manual correspondences and known asset dimensions are approximate.',
            'Both hook angles remain NaN.','No contact or physics optimization in this refit.']}
    (a.output/'report.json').write_text(json.dumps(record,indent=2));print(json.dumps(record,indent=2))


if __name__=='__main__':main()
