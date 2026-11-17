"""Audit saved object diagnostics without regenerating meshes or poses."""
import json
import av
import numpy as np
import pytest
import trimesh
from scipy.spatial.transform import Rotation
from omnihoi_recon.common import ROOT,sha256

RUN=ROOT/'runs/adaptive_contact_v2_sam3_control'


@pytest.fixture
def diagnostic():
    path=RUN/'object_diagnostics'
    if not (path/'validation.json').exists():
        pytest.skip('Requires completed and validated local object diagnostics')
    return path


@pytest.mark.parametrize('part',['base','arm','tray'])
def test_generated_mesh_pose_coverage_and_depth_gate(diagnostic,part):
    generation=json.loads((diagnostic/'sam3d'/part/'report.json').read_text())
    directory=diagnostic/'foundationpose'/part
    report=json.loads((directory/'report.json').read_text())
    records=json.loads((directory/'per_frame.json').read_text())
    gate=json.loads((diagnostic/'depth_gate_audit.json').read_text())
    selection=json.loads((diagnostic/'observations.json').read_text())['selection'][part]
    assert generation['source_frame_idx']==selection['source_frame_idx']
    f=generation['source_frame_idx']
    assert sha256(RUN/'frames'/f'{f:06d}.png')==generation['rgb_sha256']
    assert sha256(RUN/'pointmaps'/f'{f:06d}.npz')==generation['pointmap_sha256']
    assert sha256(report['mesh_source'])==report['mesh_sha256']
    source=trimesh.load(report['mesh_source'],process=False,force='mesh')
    local=trimesh.load(directory/'tracking_local.obj',process=False,force='mesh')
    np.testing.assert_allclose(local.vertices,source.vertices-source.bounds.mean(0),atol=1e-8)
    np.testing.assert_array_equal(local.faces,source.faces)
    z=np.load(directory/'poses.npz')
    np.testing.assert_array_equal(z['source_frame_idx'],np.arange(80,325))
    np.testing.assert_array_equal(z['timestamp_s'],np.load(RUN/'timebase.npz')['timestamp_s'])
    finite=np.isfinite(z['T_camera_object']).all((1,2))
    successes=np.array([r['status']=='registered_from_mask' for r in records])
    np.testing.assert_array_equal(finite,successes)
    assert report['successful']==int(successes.sum())
    assert not report['FoundationPose_plus_plus_used'] and report['iterations_per_registration']==5
    counts=np.array(gate['post_filter_valid_mask_pixels'][part])
    assert np.all(counts[successes]>=4)
    R=z['T_camera_object'][finite,:3,:3]
    np.testing.assert_allclose(np.linalg.det(R),1,atol=1e-3)
    np.testing.assert_allclose(R@R.transpose(0,2,1),np.tile(np.eye(3),(len(R),1,1)),atol=1e-3)


def test_object_video_timeline_and_raw_rotation_statistics(diagnostic):
    report=json.loads((diagnostic/'comparison/report.json').read_text())
    with av.open(report['video']) as reader:
        assert reader.streams.video[0].average_rate==30
        pts=[float(f.pts*f.time_base) for f in reader.decode(video=0)]
    np.testing.assert_allclose(pts,np.arange(245)/30,atol=1e-6)
    assert not report['keyframe_holds'] and not report['SAM3_1_used']
    for part,summary in report['parts'].items():
        z=np.load(diagnostic/'foundationpose'/part/'poses.npz')
        T=z['T_camera_object'];finite=np.isfinite(T).all((1,2))
        adjacent=finite[:-1]&finite[1:]
        steps=Rotation.from_matrix((T[1:,:3,:3]@T[:-1,:3,:3].transpose(0,2,1))[adjacent]).magnitude()*180/np.pi
        assert summary['rotation_steps_over_90_deg']==int((steps>90).sum())
        assert len(summary['rotation_jump_source_frame_pairs'])==int((steps>90).sum())
    validation=json.loads((diagnostic/'validation.json').read_text())
    assert not validation['integrated_with_hand_optimization']
    assert not validation['hinge_constraints_recovered'] and not validation['baseline_promoted']


def test_completed_tray_smoke_was_reused_exactly(diagnostic):
    full=np.load(diagnostic/'foundationpose/tray/poses.npz')
    smoke=np.load(diagnostic/'foundationpose/tray_smoke_232/poses.npz')
    index=int(np.flatnonzero(full['source_frame_idx']==232)[0])
    np.testing.assert_array_equal(full['T_camera_object'][index],smoke['T_camera_object'][0])
    records=json.loads((diagnostic/'foundationpose/tray/per_frame.json').read_text())
    assert records[index]['reused_completed_registration']=='object_diagnostics/foundationpose/tray_smoke_232'
