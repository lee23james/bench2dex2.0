"""Audit full-frame generated-part runs, including original depth-filter gate."""
import argparse,json
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'src'),str(ROOT/'third_party/FoundationPose')]
import av
import numpy as np
import trimesh
import torch
from Utils import erode_depth,bilateral_filter_depth
from omnihoi_recon.common import save_json,sha256


def video_times(path,count):
    with av.open(str(path)) as reader:
        assert reader.streams.video[0].average_rate==30
        times=[float(f.pts*f.time_base) for f in reader.decode(video=0)]
    np.testing.assert_allclose(times,np.arange(count)/30,atol=1e-6)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run',default='adaptive_contact_v2_sam3_control')
    p.add_argument('--depth-gate-only',action='store_true',help='Audit and cache the original depth-filter gate without waiting for registrations')
    a=p.parse_args();run=ROOT/'runs'/a.run;diag=run/'object_diagnostics'
    ids=np.arange(80,325);parts=['base','arm','tray']
    tb=np.load(run/'timebase.npz')
    md=np.load(diag/'part_masks.npz')
    np.testing.assert_array_equal(md['source_frame_idx'],ids)
    observations=json.loads((diag/'observations.json').read_text())
    align=json.loads((run/'scene_alignment.json').read_text())
    table={r['source_frame_idx']:r for r in align['table_alignment']};G=np.asarray(align['T_camera_ref_map'])
    depth_audit=diag/'depth_gate_audit.json'
    depth_inputs={
        'part_masks':sha256(diag/'part_masks.npz'),
        'alignment':sha256(run/'scene_alignment.json'),
        'original_filter_source':sha256(ROOT/'third_party/FoundationPose/Utils.py'),
        'pointmaps':{str(int(f)):sha256(run/'pointmaps'/f'{f:06d}.npz') for f in ids}}
    if depth_audit.exists():
        cached=json.loads(depth_audit.read_text())
        assert cached['input_hashes']==depth_inputs,'Depth-gate cache inputs changed; do not silently reuse it'
        assert cached['source_frames']==ids.tolist()
        filtered_counts=cached['post_filter_valid_mask_pixels']
    else:
        filtered_counts={part:[] for part in parts}
        torch.set_num_threads(4)
        for k,f in enumerate(ids):
            pm=np.load(run/'pointmaps'/f'{f:06d}.npz');rec=table[int(f)];T=np.asarray(rec['T_ref_frame'])
            points=rec['scale']*pm['points']@T[:3,:3].T+T[:3,3]
            points=align['pointmap_metric_scale']*points@G[:3,:3].T+G[:3,3]
            valid=pm['valid']&np.isfinite(points).all(-1)&(points[...,2]>.01)
            depth=np.where(valid,points[...,2],0).astype(np.float32)
            filtered=bilateral_filter_depth(erode_depth(depth,radius=2,device='cuda'),radius=2,device='cuda')
            for part in parts:
                index=list(md['part_names']).index(part)
                filtered_counts[part].append(int(((filtered>=.001)&md['masks'][k,index]).sum()))
        save_json(depth_audit,{'input_hashes':depth_inputs,'source_frames':ids.tolist(),
            'method':'original erode_depth(radius=2), bilateral_filter_depth(radius=2); count filtered>=0.001 within each part mask',
            'post_filter_valid_mask_pixels':filtered_counts})
    for part in parts:
        assert len(filtered_counts[part])==len(ids)
    if a.depth_gate_only:
        print(json.dumps({part:{'min_valid_pixels':min(filtered_counts[part]),
            'frames_below_four':[int(f) for f,c in zip(ids,filtered_counts[part]) if c<4]} for part in parts},indent=2),flush=True)
        return
    result={}
    for part in parts:
        directory=diag/'foundationpose'/part
        generation=json.loads((diag/'sam3d'/part/'report.json').read_text())
        f=generation['source_frame_idx']
        assert sha256(run/'frames'/f'{f:06d}.png')==generation['rgb_sha256']
        assert sha256(run/'pointmaps'/f'{f:06d}.npz')==generation['pointmap_sha256']
        report=json.loads((directory/'report.json').read_text())
        assert report['iterations_per_registration']==5 and not report['FoundationPose_plus_plus_used']
        assert report['source_frames']==ids.tolist()
        assert sha256(report['mesh_source'])==report['mesh_sha256']
        mesh=trimesh.load(report['mesh_source'],process=False,force='mesh')
        assert np.isfinite(mesh.vertices).all() and len(mesh.faces)<=40000
        poses=np.load(directory/'poses.npz');T=poses['T_camera_object']
        np.testing.assert_array_equal(poses['source_frame_idx'],ids)
        np.testing.assert_array_equal(poses['timestamp_s'],tb['timestamp_s'])
        finite=np.isfinite(T).all((1,2));R=T[finite,:3,:3]
        np.testing.assert_allclose(T[finite,3,:],np.tile([0,0,0,1],(int(finite.sum()),1)),atol=1e-6)
        np.testing.assert_allclose(np.linalg.det(R),1,atol=1e-3)
        np.testing.assert_allclose(R@R.transpose(0,2,1),np.tile(np.eye(3),(len(R),1,1)),atol=1e-3)
        records=json.loads((directory/'per_frame.json').read_text())
        assert len(records)==245 and [r['source_frame_idx'] for r in records]==ids.tolist()
        successful=np.array([r['status']=='registered_from_mask' for r in records])
        np.testing.assert_array_equal(finite,successful)
        assert report['successful']==int(successful.sum()) and report['failures']==int((~successful).sum())
        falsely_successful=[int(f) for f,c,r in zip(ids,filtered_counts[part],records) if c<4 and r['status']=='registered_from_mask']
        assert not falsely_successful,('Filtered-depth early return must not be reported as refined',part,falsely_successful)
        video_times(directory/'rigid_part_comparison.mp4',245)
        result[part]={'finite_pose_frames':int(finite.sum()),'failures':report['failures'],
            'post_filter_valid_mask_pixels_min':min(filtered_counts[part]),'all_claimed_successes_pass_original_depth_filter_gate':True,
            'generation_source_frame':generation['source_frame_idx'],'generated_faces':generation['mesh_faces'],
            'tracking_faces':len(mesh.faces),'mask_iou_median':report['mask_iou_median'],
            'paper_5percent_occlusion_proxy_satisfied':observations['selection'][part]['paper_5percent_proxy_satisfied']}
    video_times(diag/'comparison/generated_parts_comparison.mp4',245)
    frozen=json.loads((ROOT/'runs/continuous_v1/evaluation/sequence_validation.json').read_text())['frozen_baseline_hashes']
    for path,digest in frozen.items():assert sha256(path)==digest
    save_json(diag/'validation.json',{'status':'coverage_pose_SO3_source_hash_video_and_depth_gate_passed_not_quality_acceptance',
        'source_frame_count':245,'fps':30,'parts':result,'SAM3_1_used':False,'integrated_with_hand_optimization':False,
        'hinge_constraints_recovered':False,'baseline_promoted':False,'depth_gate_audit':str(depth_audit)})
    print(json.dumps(result,indent=2),flush=True)

if __name__=='__main__':main()
