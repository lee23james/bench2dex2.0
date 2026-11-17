"""Integration checks of saved revision artifacts; no inference is repeated."""
import json
import av
import numpy as np
import pytest
from omnihoi_recon.common import ROOT,sha256

RUN=ROOT/'runs/adaptive_contact_v2_sam3_control'


@pytest.fixture
def run():
    if not (RUN/'refined_adaptive/hands.npz').exists():
        pytest.skip('Requires the completed local adaptive control experiment')
    return RUN


def test_saved_key_count_timebase_and_parameter_knots(run):
    keys=np.load(run/'temporal/keyframes.npz')
    z=np.load(run/'refined_adaptive/hands.npz')
    optimized=np.load(run/'refined_coarse/hands.npz')
    mask=keys['keyframe_mask']
    np.testing.assert_array_equal(z['source_frame_idx'],np.arange(80,325))
    np.testing.assert_array_equal(mask.sum(0),[49,49])
    assert mask[[0,-1]].all()
    assert np.all(np.diff(z['timestamp_s'])>0)
    np.testing.assert_array_equal(z['interpolated_hand_frame'],~mask)
    for name in ['mano_rotmat','betas','external_root_R','external_root_t']:
        assert np.isfinite(z[name]).all()
        np.testing.assert_array_equal(z[name][mask],optimized[name][mask])


def test_saved_video_has_every_source_frame_without_holds(run):
    validation=json.loads((run/'comparison_refined_adaptive/validation.json').read_text())
    with av.open(validation['video']) as reader:
        assert reader.streams.video[0].average_rate==30
        times=[float(f.pts*f.time_base) for f in reader.decode(video=0)]
    np.testing.assert_allclose(times,np.arange(245)/30,atol=1e-6)
    assert validation['keyframe_hold_seconds'] is None
    for path,digest in validation['baseline_hashes_unchanged'].items():
        assert sha256(path)==digest


def test_cached_inputs_and_method_claims_are_explicit(run):
    provenance=json.loads((run/'cache_provenance.json').read_text())
    assert not provenance['fresh_MoGe_WiLoR_inference_this_revision']
    for name,record in provenance['copied_inputs'].items():
        assert sha256(run/name)==record['sha256']==sha256(record['source'])
    method=json.loads((run/'refined_adaptive/method.json').read_text())
    assert method['contact_model']=='paper_proxy'
    assert method['attraction_formula']=='(d/sigma)*log1p(d/sigma)'
    assert not method['joint_temporal_optimization']
