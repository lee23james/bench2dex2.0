"""Independently audit saved SAM3.1 segmentation artifacts; never rerun inference."""
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
import av
import numpy as np
from omnihoi_recon.common import config,save_json,sha256


def main():
    run=ROOT/'runs/sam31_modelscope_v1';seg=run/'segmentation'
    report=json.loads((seg/'report.json').read_text())
    audit=json.loads((seg/'model_load_audit.json').read_text())
    weights=json.loads((ROOT/'weights/sam3.1/download_provenance.json').read_text())
    masks=np.load(seg/'masks.npz');raw=np.load(seg/'raw_masks.npz')
    ids=np.arange(80,325);names=['left_hand','right_hand','stand']
    assert report['frames_processed']==245 and report['source_frames']==ids.tolist()
    assert masks['class_names'].tolist()==names and raw['class_names'].tolist()==names
    np.testing.assert_array_equal(masks['frame_indices'],ids)
    np.testing.assert_array_equal(raw['frame_indices'],ids)
    assert masks['masks'].shape==raw['masks'].shape==(245,3,540,960)
    assert masks['masks'].dtype==bool and raw['masks'].dtype==bool
    overlap=raw['masks'].sum(1)>1
    np.testing.assert_array_equal(masks['masks'],raw['masks']&~overlap[:,None])
    np.testing.assert_array_equal(report['overlap_pixels_excluded'],overlap.sum((1,2)))
    assert not any(report['empty_source_frames'].values())
    assert report['quality_gate_passed'] and report['consumer_config_generated']
    assert not any(report['suspicious_large_mask_source_frames'].values())
    assert audit['missing_keys']==audit['shape_mismatch_keys']==audit['value_mismatch_keys']==[]
    assert audit['value_checked_keys']==audit['shared_tensor_count']==audit['expected_tensor_count']
    assert audit['checkpoint_tensor_count']==audit['shared_tensor_count']+audit['unexpected_key_count']
    assert report['checkpoint_sha256']==audit['checkpoint_sha256']==weights['files']['sam3.1_multiplex.pt']['sha256']
    assert weights['matches_official_checkpoint_pointer']
    assert sha256(seg/'masks.npz')==report['masks_sha256']
    prompts=json.loads((seg/'prompts.json').read_text())
    assert sha256(prompts['source'])==prompts['sha256']==report['prompt_file_sha256']
    for k,frame in enumerate(ids):
        assert sha256(seg/'frames'/f'{k:06d}.jpg')==report['source_JPEG_hashes'][str(int(frame))]
    with av.open(str(seg/'sam3_vs_sam31.mp4')) as reader:
        assert reader.streams.video[0].average_rate==30
        times=[float(frame.pts*frame.time_base) for frame in reader.decode(video=0)]
    np.testing.assert_allclose(times,np.arange(245)/30,atol=1e-6)
    assert len(times)==245
    legacy_masks=Path('/home/guagua/bench2dex2/runs/official_components_reprocess/sam3/masks.npz')
    assert sha256(legacy_masks)==report['legacy_masks_sha256']
    destination=ROOT/'configs/phone_stand_sam31.json'
    branch=json.loads(destination.read_text())
    assert branch['observation_masks']==str(seg/'masks.npz')
    assert branch['segmentation_mode'].startswith('SAM3_1_multiplex_')
    assert branch['masks_source_tag']=='sam31'
    default=config('configs/phone_stand.json')
    assert default['observation_masks']!=branch['observation_masks']
    assert default['segmentation_mode']=='shared_sam3_observation_control_not_sam3_1'
    assert default.get('masks_source_tag','sam3')=='sam3'
    deliverables=[seg/'masks.npz',seg/'raw_masks.npz',seg/'model_load_audit.json',
        seg/'report.json',seg/'sam3_vs_sam31.mp4',seg/'overview.jpg',destination,
        ROOT/'weights/sam3.1/download_provenance.json']
    assert all(path.is_file() and path.stat().st_size for path in deliverables)
    result={'passed':True,'run':str(run),'source_frames':[80,324],'frames':245,'fps':30,
        'class_order':names,'SAM3_1_inference_executed':True,'full_HOI_rerun':False,
        'historical_3D_uses_SAM3_1':False,'old_masks_modified':False,
        'legacy_mask_sha256':sha256(legacy_masks),'default_config_unchanged':True,
        'deliverables':{str(path.relative_to(ROOT)):{'bytes':path.stat().st_size,'sha256':sha256(path)}
            for path in deliverables},
        'limitations':['Prompt seed derives from previously reviewed SAM2 masks, not independent annotation.',
            'Three classes only; no rigid-part or tabletop segmentation.',
            'Old/new IoU is agreement, not accuracy; no independent ground truth.',
            'No 3D reconstruction was rerun with this segmentation.']}
    save_json(run/'validation.json',result)
    print('VALIDATED',run/'validation.json',flush=True)


if __name__=='__main__':main()
