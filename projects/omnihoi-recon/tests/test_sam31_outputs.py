"""Check saved SAM3.1 predictions, without re-running models or modifying history."""
import hashlib
import json
import av
import numpy as np
import pytest
from omnihoi_recon.common import ROOT, config, sha256

RUN = ROOT / 'runs/sam31_modelscope_v1/segmentation'


@pytest.fixture
def segmentation():
    if not (RUN / 'report.json').is_file():
        pytest.skip('Requires completed local SAM3.1 inference')
    return RUN


def test_sam31_exact_frame_ids_classes_and_overlap_policy(segmentation):
    with np.load(segmentation / 'masks.npz') as data, np.load(segmentation / 'raw_masks.npz') as raw:
        masks, raw_masks = data['masks'], raw['masks']
        assert data['class_names'].tolist() == ['left_hand', 'right_hand', 'stand']
        np.testing.assert_array_equal(data['frame_indices'], np.arange(80, 325))
        np.testing.assert_array_equal(raw['frame_indices'], data['frame_indices'])
        assert masks.shape == (245, 3, 540, 960)
        assert masks.dtype == bool and raw_masks.dtype == bool
        assert masks.any((2, 3)).all()
        for k in range(245):
            overlap = raw_masks[k].sum(0) > 1
            np.testing.assert_array_equal(masks[k], raw_masks[k] & ~overlap)


def test_sam31_provenance_and_full_checkpoint_load(segmentation):
    report = json.loads((segmentation / 'report.json').read_text())
    audit = json.loads((segmentation / 'model_load_audit.json').read_text())
    weights = json.loads((ROOT / 'weights/sam3.1/download_provenance.json').read_text())
    assert report['SAM3_1_inference_executed'] and not report['old_masks_used_as_predictions']
    assert not report['full_HOI_rerun'] and report['returned_object_ids'] == [1, 2, 3]
    assert report['frames_processed'] == 245 and report['source_frames'] == list(range(80, 325))
    assert not any(report['empty_source_frames'].values())
    assert audit['missing_keys'] == audit['shape_mismatch_keys'] == audit['value_mismatch_keys'] == []
    assert audit['unexpected_key_count'] == len(audit['unexpected_keys'])
    assert audit['expected_tensor_count'] == audit['shared_tensor_count'] > 0
    assert audit['checkpoint_tensor_count'] == audit['shared_tensor_count'] + audit['unexpected_key_count']
    assert audit['value_checked_keys'] == audit['shared_tensor_count']
    assert report['all_shared_checkpoint_tensors_value_verified']
    assert audit['checkpoint_sha256'] == report['checkpoint_sha256'] == weights['files']['sam3.1_multiplex.pt']['sha256']
    assert weights['matches_official_checkpoint_pointer']
    record = weights['files']['sam3.1_multiplex.pt']
    pointer = f'version https://git-lfs.github.com/spec/v1\noid sha256:{record["sha256"]}\nsize {record["bytes"]}\n'.encode()
    assert hashlib.sha1(f'blob {len(pointer)}\0'.encode() + pointer).hexdigest() == weights['official_HF_pointer_blob_id']
    assert sha256(segmentation / 'masks.npz') == report['masks_sha256']
    prompts = json.loads((segmentation / 'prompts.json').read_text())
    assert sha256(prompts['source']) == report['prompt_file_sha256'] == prompts['sha256']
    for k, frame in enumerate(report['source_frames']):
        assert sha256(segmentation / 'frames' / f'{k:06d}.jpg') == report['source_JPEG_hashes'][str(frame)]


def test_sam31_video_real_245_frame_timeline(segmentation):
    report = json.loads((segmentation / 'report.json').read_text())
    assert report['quality_gate_passed'], report['suspicious_large_mask_source_frames']
    assert not any(report['empty_source_frames'].values())
    assert report['consumer_config_generated']
    with av.open(str(segmentation / 'sam3_vs_sam31.mp4')) as reader:
        assert reader.streams.video[0].average_rate == 30
        times = [float(frame.pts * frame.time_base) for frame in reader.decode(video=0)]
    assert len(times) == 245
    np.testing.assert_allclose(times, np.arange(245) / 30, atol=1e-6)


def test_sam31_explicit_branch_uses_legacy_consumer_interface(segmentation, monkeypatch):
    monkeypatch.setenv('OMNIHOI_CONFIG', 'configs/phone_stand_sam31.json')
    cfg = config()
    assert cfg['observation_masks'] == str(segmentation / 'masks.npz')
    assert cfg['segmentation_mode'].startswith('SAM3_1_multiplex_')
    with np.load(cfg['observation_masks']) as data:
        masks = data['masks']
        mapping = {int(frame): k for k, frame in enumerate(data['frame_indices'])}
        for frame in range(80, 325):
            for hand in range(2):
                y, x = np.where(masks[mapping[frame], hand])
                assert len(x) and len(y)
                assert 0 <= x.min() <= x.max() < 960 and 0 <= y.min() <= y.max() < 540
    monkeypatch.delenv('OMNIHOI_CONFIG')
    assert config()['observation_masks'] != cfg['observation_masks']
