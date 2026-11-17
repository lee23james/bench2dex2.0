"""Prepare a separate cache-controlled run, smooth/select, or restore source time."""
import argparse
from pathlib import Path
import shutil
import sys
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'src'))
import numpy as np
import torch
from omnihoi_recon.common import save_json, sha256
from omnihoi_recon.mano import load_mano, run_mano
from omnihoi_recon.temporal import (smooth_values, smooth_rotations, adaptive_keyframes,
                                   interpolate_values, interpolate_rotations)


def rebuild(z, R, beta, A, t):
    mano = load_mano()
    tensor = lambda x: torch.as_tensor(x, dtype=torch.float32, device='cuda')
    v = np.empty_like(z['vertices_camera_m'])
    j = np.empty_like(z['joints_camera_m'])
    with torch.inference_mode():
        for h in range(2):
            for start in range(0, len(v), 32):
                s = slice(start, start+32)
                vv,jj = run_mano(mano,tensor(R[s,h]),tensor(beta[s,h]),h,tensor(A[s,h]),tensor(t[s,h]))
                v[s,h],j[s,h] = vv.cpu().numpy(),jj.cpu().numpy()
    z = dict(z)
    # Avoid stale raw pose/placement metadata conflicting with the saved state.
    z.update(mano_rotmat=R.astype(np.float32), global_orient=R[:,:,:1].astype(np.float32),
             hand_pose=R[:,:,1:].astype(np.float32),betas=beta.astype(np.float32),
             external_root_R=A.astype(np.float32),external_root_t=t.astype(np.float32),
             vertices_camera_m=v,joints_camera_m=j)
    z.pop('placement_R',None)
    z.pop('placement_t',None)
    z['translation'] = t.astype(np.float32)
    return z


def prepare(run, source, sigma):
    if run.exists():
        raise FileExistsError(f'Refuse to overwrite existing run: {run}')
    run.mkdir(parents=True)
    for name in ['initialization','objects','logs','temporal']:
        (run/name).mkdir()
    copied = {}
    names = ['inputs.json','timebase.npz','camera.json','scene_alignment.json',
             'initialization/wilor_raw.npz','initialization/wilor_provenance.json',
             'initialization/hands_trusted.npz','initialization/trusted_report.json',
             'objects/articulated_initial.npz']
    for name in names:
        shutil.copy2(source/name,run/name)
        copied[name] = {'source':str(source/name),'sha256':sha256(source/name)}
    for name in ['frames','pointmaps']:
        (run/name).symlink_to(source/name,target_is_directory=True)
    save_json(run/'cache_provenance.json',{
        'cache_source':str(source),'copied_inputs':copied,'symlinked_read_only_inputs':['frames','pointmaps'],
        'fresh_MoGe_WiLoR_inference_this_revision':False,
        'segmentation':'previous SAM3 observations; NOT SAM3.1',
        'object':'previous articulated CAD fit; NOT SAM3D/FoundationPose',
        'baseline_promoted':False})
    z = dict(np.load(run/'initialization/hands_trusted.npz'))
    tb = np.load(run/'timebase.npz')
    times,ids = tb['timestamp_s'],tb['source_frame_idx']
    np.testing.assert_array_equal(ids,z['source_frame_idx'])
    R = smooth_rotations(np.concatenate([z['global_orient'],z['hand_pose']],axis=2),sigma)
    A = smooth_rotations(z['placement_R'],sigma)
    t = smooth_values(np.einsum('thij,thj->thi',z['placement_R'],z['translation'])+z['placement_t'],sigma)
    beta = smooth_values(z['betas'],sigma)
    coarse = rebuild(z,R,beta,A,t)
    masks,signals,cumulative,lengths = [],[],[],[]
    for h in range(2):
        ell = float(np.median(np.linalg.norm(coarse['joints_camera_m'][:,h,8]-coarse['joints_camera_m'][:,h,7],axis=-1)))
        # A mirrored left wrist is conjugated to retain a proper SO(3) matrix.
        mirror = np.diag([-1.,1.,1.]) if h==0 else np.eye(3)
        wrist = A[:,h] @ mirror @ R[:,h,0] @ mirror
        mask,signal,cum = adaptive_keyframes(t[:,h],wrist,R[:,h,1:],ids,times,length_unit=ell)
        masks.append(mask);signals.append(signal);cumulative.append(cum);lengths.append(ell)
    mask = np.stack(masks,axis=1)
    np.savez_compressed(run/'temporal/keyframes.npz',source_frame_idx=ids,timestamp_s=times,
                        keyframe_mask=mask,second_order_signal=np.stack(signals,1),
                        cumulative_motion=np.stack(cumulative,1),length_unit_m=lengths)
    coarse.update(keyframe_mask=mask,timestamp_s=times)
    np.savez_compressed(run/'initialization/hands_coarse.npz',**coarse)
    save_json(run/'temporal/method.json',{
        'smoothing':'median3 then Gaussian for scalar parameters; sign-continuous quaternion Gaussian for rotations',
        'gaussian_sigma_frames':sigma,'ratio':.2,'selected_per_hand':mask.sum(0).tolist(),
        'selected_source_frames':{s:ids[mask[:,h]].tolist() for h,s in enumerate(['left','right'])},
        'length_unit_m':lengths,'motion':'sqrt(norm(d2t)/ell + Frobenius(d2R) + mean(norm(d2theta)))',
        'weights':'omega_trans=1/ell, omega_rot=1, omega_joint=1/15; explicit engineering choices',
        'equal_cumulative_cost':'nearest unused source frame, endpoints always retained',
        'interpolation':'PCHIP scalars/root translation/betas, per-joint SO(3) Slerp; reconstruct meshes through MANO',
        'limitations':['not joint temporal optimization','smoothing/interpolation kernels and motion weights unspecified by paper',
                       'coarse state uses cached trusted placements and CAD, not SAM3D/FoundationPose']})
    print('Prepared',run,'keyframes per hand',mask.sum(0),flush=True)


def restore(run):
    z = dict(np.load(run/'refined_coarse/hands.npz'))
    tb = np.load(run/'temporal/keyframes.npz')
    times,mask = tb['timestamp_s'],tb['keyframe_mask']
    arrays = {}
    for name,fn in [('mano_rotmat',interpolate_rotations),('external_root_R',interpolate_rotations),
                    ('external_root_t',interpolate_values),('betas',interpolate_values)]:
        value = z[name].copy()
        for h in range(2):
            use = mask[:,h]
            value[:,h] = fn(times[use],z[name][use,h],times)
            value[use,h] = z[name][use,h]
        arrays[name] = value
    restored = rebuild(z,arrays['mano_rotmat'],arrays['betas'],arrays['external_root_R'],arrays['external_root_t'])
    restored.update(keyframe_mask=mask,interpolated_hand_frame=~mask,timestamp_s=times)
    out = run/'refined_adaptive'
    out.mkdir(exist_ok=False)
    np.savez_compressed(out/'hands.npz',**restored)
    shutil.copy2(run/'refined_coarse/optimization_log.json',out/'optimization_log.json')
    import json
    method = json.loads((run/'refined_coarse/method.json').read_text())
    method.update(source_frame_count=len(times),keyframes_per_hand=mask.sum(0).tolist(),
                  interpolated_per_hand=(~mask).sum(0).tolist(),temporal_smoothing_applied=True,
                  interpolation='source timestamp PCHIP + SO(3) Slerp then MANO, not vertex interpolation',
                  segmentation='old SAM3 control; SAM3.1 blocked by unavailable gated weights',
                  object='cached articulated CAD; SAM3D/FoundationPose diagnostics separate')
    save_json(out/'method.json',method)
    print('Restored',len(times),'source frames at actual timestamps:',out,flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('action',choices=['prepare','restore'])
    p.add_argument('--run',default='adaptive_contact_v2_sam3_control')
    p.add_argument('--source',default='continuous_v1')
    p.add_argument('--sigma',type=float,default=1.25)
    a=p.parse_args()
    torch.set_num_threads(4)
    run=ROOT/'runs'/a.run
    if a.action=='prepare':
        prepare(run,ROOT/'runs'/a.source,a.sigma)
    else:
        restore(run)

if __name__=='__main__':
    main()
