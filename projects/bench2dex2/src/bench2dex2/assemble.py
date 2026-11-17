"""Fit hand-local landmarks to image observations, then transform to asset world.

Metric hand scale comes from the detector's learned prior, not a measurement.
Low reprojection error alone does not validate depth, contact or handedness.
"""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import cv2
import numpy as np
from scipy.spatial.transform import Rotation


def lift_hand(local, image, K, T_camera_world, max_error_px=15.0):
    """T_camera_world maps world -> OpenCV camera (x right, y down, z forward)."""
    local, image = np.asarray(local, float), np.asarray(image, float)
    if not (np.isfinite(local).all() and np.isfinite(image).all()):
        return None
    if np.linalg.matrix_rank(local-local.mean(0), tol=1e-5) < 2:
        return None
    try:
        ok, r, t = cv2.solvePnP(local, image, K, None, flags=cv2.SOLVEPNP_SQPNP)
        if not ok:
            return None
        r, t = cv2.solvePnPRefineLM(local, image, K, None, r, t)
        R = cv2.Rodrigues(r)[0]
        camera = local @ R.T + t.ravel()
        projected = cv2.projectPoints(local, r, t, K, None)[0][:, 0]
        error = float(np.sqrt(np.mean(np.sum((projected-image)**2, axis=1))))
        if not np.isfinite(camera).all() or np.min(camera[:, 2]) <= .05 or error > max_error_px:
            return None
        world = (camera-T_camera_world[:3, 3]) @ T_camera_world[:3, :3]
        return world, camera, error
    except cv2.error:
        return None


def wrist_pose(points):
    """Palm frame: +x index MCP->pinky MCP, +y wrist->middle MCP, +z cross."""
    x = points[17]-points[5]
    y = points[9]-points[0]
    if np.linalg.norm(x)<1e-6:
        raise ValueError('Degenerate palm width')
    x /= np.linalg.norm(x)
    y -= x*np.dot(x,y)
    if np.linalg.norm(y)<1e-6:
        raise ValueError('Degenerate palm length')
    y /= np.linalg.norm(y)
    z = np.cross(x,y)
    return np.r_[points[0], Rotation.from_matrix(np.column_stack([x,y,z])).as_quat()]


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def assemble(hands_path, object_path, output, video, asset):
    h, o = np.load(hands_path), np.load(object_path)
    t = h['timestamp_s']; n = len(t)
    if len(o['timestamp_s']) != n or np.max(np.abs(o['timestamp_s']-t)) > .02:
        raise ValueError('Frame counts / timestamps disagree; explicit resampling required')
    if np.any(np.diff(t) <= 0):
        raise ValueError('Timestamps must be strictly increasing')
    K = o['camera_K']; transforms = o['camera_T_world']
    world = np.full((n,2,21,3),np.nan); camera = world.copy()
    pose = np.full((n,2,7),np.nan); err = np.full((n,2),np.nan)
    valid = np.zeros((n,2), bool)
    backend='hawor_camera_joints' if 'camera_xyz_m' in h else 'mediapipe_local_pnp'
    identity_ambiguous = h['hand_identity_ambiguous'] if 'hand_identity_ambiguous' in h else (h['duplicate_label_count']>0 if 'duplicate_label_count' in h else np.zeros(n,bool))
    for i in range(n):
        if identity_ambiguous[i]:continue
        for side in range(2):
            if not h['detected'][i,side]: continue
            if backend=='hawor_camera_joints':
                cp=h['camera_xyz_m'][i,side]
                wp=(cp-transforms[i,:3,3])@transforms[i,:3,:3]
                fit=(wp,cp,np.nan) if np.isfinite(cp).all() else None
            else:
                fit = lift_hand(h['local_xyz_m'][i,side], h['image_xy_px'][i,side], K, transforms[i])
            if fit is not None:
                try: fitted_pose = wrist_pose(fit[0])
                except ValueError: continue
                world[i,side],camera[i,side],err[i,side] = fit
                pose[i,side] = fitted_pose;valid[i,side] = True
    output=Path(output);output.parent.mkdir(parents=True,exist_ok=True)
    # Provisional phase annotation is not a measured contact label.
    boundaries=[0,4.5,6.3,8.6,10.5,14.3,15.6,float(t[-1])+.001]
    phase=np.minimum(np.searchsorted(boundaries,t,side='right')-1,6)
    np.savez_compressed(output,timestamp_s=t,hand_keypoints_world_m=world,
        hand_keypoints_camera_m=camera,hand_keypoints_local_m=h['local_xyz_m'],
        hand_keypoints_image_px=h['image_xy_px'],hand_valid=valid,
        hand_detected=h['detected'],handedness_score=h['handedness_score'],
        hand_identity_ambiguous=identity_ambiguous,
        hand_reprojection_error_px=err,wrist_pose_world=pose,
        object_joint_q_rad=o['object_joint_q_rad'],base_pose_world=o['base_pose_world'],
        object_valid=o['valid'],object_inferred=o['inferred'],
        object_reprojection_error_px=o['reprojection_error_px'],camera_K=K,
        camera_T_world=transforms,phase_id=phase)
    active=(t>=4.5)&(t<=14.3)
    report={
        'schema_version':'0.1.0','status':'provisional_monocular_reference_requires_review',
        'robot_executable':False,'physics_validated':False,'accepted_for_retargeting':False,
        'frames':n,'duration_s':float(t[-1]-t[0]),'hand_slot_order':['left','right'],
        'joint_order':['lower_hinge','upper_hinge','hook_left_hinge','hook_right_hinge'],
        'coordinate_convention':'asset world: metres, z up; quaternion xyzw; radians; camera_T_world maps WORLD TO CAMERA, OpenCV axes',
        'wrist_orientation_convention':'x=index MCP to pinky MCP; y=orthogonalized wrist to middle MCP; z=cross(x,y)',
        'hand_backend':backend,
        'hand_world_method':('MediaPipe hand-local metric prior + SQPnP/LM with estimated shared camera + inverse camera extrinsic' if backend=='mediapipe_local_pnp' else 'Official HaWoR camera joints + inverse camera extrinsic; no independent reprojection observations'),
        'hand_scale_calibrated':False,'contact_force_measured':False,
        'phase_names':['rest','approach_and_grasp','raise_lower','transition','adjust_upper','withdraw','released'],
        'phase_boundaries_s':boundaries,'phase_source':'manual approximate review; not contact measurement',
        'hand_valid_frames_by_slot':valid.sum(0).tolist(),
        'identity_ambiguous_frames_rejected':int(identity_ambiguous.sum()),
        'active_interval_s':[4.5,14.3],
        'active_both_hands_fraction':float(valid[active].all(1).mean()),
        'hand_reprojection_median_px_by_slot':[float(np.nanmedian(err[:,s])) if np.isfinite(err[:,s]).any() else None for s in range(2)],
        'object_observed_frame_count':int(o['valid'].sum()),
        'object_inferred_frame_count':int(o['inferred'].sum()),
        'limitations':['Hand depth and scale are monocular model estimates, not calibrated ground truth.',
            'Missing hand detections remain NaN; no invented occluded hand trajectories.',
            'Low reprojection error does not prove correct depth or hand-object contact.',
            'Object motion includes labeled manually initialized/interpolated estimates; consult object_track.json.',
            'Hooks are not visually recovered; consult per-joint observation flags in object_track.npz.'],
        'inputs':{str(p):digest(p) for p in [hands_path,object_path,video,asset]},
    }
    output.with_suffix('.json').write_text(json.dumps(report,indent=2,ensure_ascii=False))
    return report


def main():
    p=argparse.ArgumentParser();p.add_argument('--hands',required=True);p.add_argument('--object',required=True)
    p.add_argument('--output',required=True);p.add_argument('--video',required=True);p.add_argument('--asset',required=True)
    a=p.parse_args();print(json.dumps(assemble(a.hands,a.object,a.output,a.video,a.asset),indent=2))

if __name__=='__main__':main()
