"""Audit adaptive keys, MANO regeneration, input integrity and actual source time."""
import argparse
from pathlib import Path
import json
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
import av
import numpy as np
import torch
from omnihoi_recon.common import sha256,save_json
from omnihoi_recon.mano import load_mano,run_mano
from omnihoi_recon.sequence import validate_timebase,motion_summary


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run',default='adaptive_contact_v2_sam3_control')
    a=p.parse_args();run=ROOT/'runs'/a.run
    tb=np.load(run/'timebase.npz');ids,times=tb['source_frame_idx'],tb['timestamp_s']
    validate_timebase(ids,times);np.testing.assert_array_equal(ids,np.arange(80,325))
    keys=np.load(run/'temporal/keyframes.npz');mask=keys['keyframe_mask']
    np.testing.assert_array_equal(keys['source_frame_idx'],ids)
    assert mask.shape==(245,2) and np.all(mask.sum(0)==49) and mask[[0,-1]].all()
    provenance=json.loads((run/'cache_provenance.json').read_text())
    for name,r in provenance['copied_inputs'].items():
        assert sha256(run/name)==r['sha256']==sha256(r['source'])
    previous=ROOT/'runs/continuous_v1'
    original_validation=json.loads((previous/'evaluation/sequence_validation.json').read_text())
    for filename,digest in original_validation['frozen_baseline_hashes'].items():assert sha256(filename)==digest
    mano=load_mano();torch.set_num_threads(4)
    tensor=lambda x:torch.tensor(x,dtype=torch.float32,device='cuda')
    errors={};motion={}
    for name,path in [('previous',previous/'refined_trusted/hands.npz'),('coarse',run/'initialization/hands_coarse.npz'),
                      ('keyframe_optimized',run/'refined_coarse/hands.npz'),('adaptive',run/'refined_adaptive/hands.npz')]:
        z=np.load(path);np.testing.assert_array_equal(z['source_frame_idx'],ids)
        assert np.isfinite(z['vertices_camera_m']).all() and np.isfinite(z['joints_camera_m']).all()
        assert (z['vertices_camera_m'][...,2]>0).all()
        ev=ej=0.
        with torch.inference_mode():
            for h in range(2):
                for start in range(0,245,32):
                    sl=slice(start,start+32)
                    v,j=run_mano(mano,tensor(z['mano_rotmat'][sl,h]),tensor(z['betas'][sl,h]),h,
                                 tensor(z['external_root_R'][sl,h]),tensor(z['external_root_t'][sl,h]))
                    ev=max(ev,float(abs(v.cpu().numpy()-z['vertices_camera_m'][sl,h]).max()))
                    ej=max(ej,float(abs(j.cpu().numpy()-z['joints_camera_m'][sl,h]).max()))
        assert max(ev,ej)<1e-6,(name,ev,ej)
        errors[name]={'vertices_max_m':ev,'joints_max_m':ej}
        motion[name]=motion_summary(z['joints_camera_m'],z['camera_K'],ids,times)
    key=np.load(run/'refined_coarse/hands.npz');new=np.load(run/'refined_adaptive/hands.npz')
    for name in ['mano_rotmat','betas','external_root_R','external_root_t']:
        np.testing.assert_array_equal(new[name][mask],key[name][mask])
    np.testing.assert_array_equal(new['interpolated_hand_frame'],~mask)
    logs=json.loads((run/'refined_coarse/optimization_log.json').read_text())
    assert len(logs)==490
    assert len({(r['source_frame_idx'],r['hand']) for r in logs})==490
    selected=[r for r in logs if r['selected_keyframe']]
    assert len(selected)==98
    assert {(r['source_frame_idx'],r['hand']) for r in selected}=={(int(ids[k]),side) for k in range(245) for h,side in enumerate(['left','right']) if mask[k,h]}
    enclosure=[p for r in selected for c in r['cycles'] for p in c['enclosure_per_finger']] if all('cycles' in r for r in selected) else []
    validation=json.loads((run/'comparison_refined_adaptive/validation.json').read_text())
    np.testing.assert_array_equal(validation['source_frames'],ids)
    with av.open(validation['video']) as reader:
        stream=reader.streams.video[0];assert stream.average_rate==30
        pts=[float(f.pts*f.time_base) for f in reader.decode(video=0)]
    np.testing.assert_allclose(pts,np.arange(245)/30,atol=1e-6)
    result={'status':'integrity_and_timebase_passed_not_quality_acceptance','source_frames':245,'video_fps':30,'seconds':245/30,
        'keys_per_hand':mask.sum(0).tolist(),'interpolated_per_hand':(~mask).sum(0).tolist(),
        'actually_refined_key_handframes':sum(bool(r['cycles']) for r in selected),
        'gated_out_key_handframes':sum(not r['paper_10mm_gate'] for r in selected),
        'keyframe_projection_rollbacks':sum(r.get('image_trust_rollback',False) for r in selected),
        'enclosure_nonzero_samples':sum(r['normalized_area']>0 for r in enclosure),
        'enclosure_exponent_capped_samples':sum(r.get('exponent_capped',False) for r in enclosure),
        'enclosure_degenerate_hulls':sum(r['degenerate_hull'] for r in enclosure),
        'MANO_roundtrip':errors,'motion':motion,'baseline_promoted':False,
        'cache_origin':str(previous),'SAM3_1_used':False,'SAM3D_FoundationPose_used_for_this_hand_result':False,
        'limitations':['source video unchanged; reused previous fresh MoGe/WiLoR cache, not newly inferred',
                       'CAD object still sparse-fit/interpolated; no new articulated object tracking',
                       'interpolation can reintroduce collisions between optimized keys',
                       'no ground truth, no collision-free proof; smoothness is not accuracy']}
    save_json(run/'evaluation/adaptive_validation.json',result)
    print(json.dumps({k:v for k,v in result.items() if k not in ['motion','MANO_roundtrip']},indent=2))

if __name__=='__main__':main()
