"""Adapt the pinned malik-group/HaWoR camera-space joints without fake local poses.

Run HaWoR separately with licensed MANO weights. This adapter does not claim to
run HaWoR. Its frame axis must exactly match the timestamp NPZ (no silent trim).
"""
import argparse
import json
from pathlib import Path
import numpy as np


def convert(source, timestamps, output):
    h=np.load(source,allow_pickle=False);time=np.load(timestamps,allow_pickle=False)
    t=time['timestamp_s'];n=len(t)
    xyz=np.full((n,2,21,3),np.nan);valid=np.zeros((n,2),bool)
    for side,name in enumerate(['left','right']):
        if name+'_joints' not in h or name+'_valid' not in h:
            raise ValueError('Expected official keys '+name+'_joints and '+name+'_valid')
        points=h[name+'_joints'];mask=h[name+'_valid'].astype(bool).reshape(-1)
        if points.shape!=(n,21,3) or mask.shape!=(n,):
            raise ValueError('Frame/keypoint mismatch: explicit timestamp remapping required')
        valid[:,side]=mask&np.isfinite(points).all(axis=(1,2))
        xyz[valid[:,side],side]=points[valid[:,side]]
    out=Path(output);out.parent.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(out,timestamp_s=t,camera_xyz_m=xyz,detected=valid,
        local_xyz_m=np.full_like(xyz,np.nan),image_xy_px=np.full((n,2,21,2),np.nan),
        handedness_score=np.full((n,2),np.nan),duplicate_label_count=np.zeros(n,np.int8))
    out.with_suffix('.json').write_text(json.dumps({'backend':'official_hawor_camera_joints',
        'source':str(source),'frame_count':n,'source_coordinate_check':
        'malik-group/HaWoR demo.py at 2c3fa0c06e54a1b192c1ff692eaa89d526cd6317 transforms joints to camera',
        'notes':['No mesh imported; keypoint trajectories only.','Image coordinates unavailable: reprojection accuracy must be evaluated against independent observations.',
                 'Frame synchronization and correct camera/scale remain caller responsibilities.']},indent=2))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--source',required=True);p.add_argument('--timestamps',required=True);p.add_argument('--output',required=True)
    a=p.parse_args();convert(a.source,a.timestamps,a.output)
