"""Replace the three-class SAM3 observation interface using real SAM3.1 video inference.

Reuse ONLY the former single-frame point prompts and exact JPEG inputs, never
old predicted masks as outputs. Historical reconstruction runs remain unchanged.
"""
import os
os.environ.setdefault('OMP_NUM_THREADS','4')
os.environ.setdefault('HF_HUB_OFFLINE','1')
import argparse
from collections import Counter
import importlib.metadata
import json
from pathlib import Path
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
import av
import cv2
import numpy as np
import torch
from omnihoi_recon.common import config,save_json,sha256

LEGACY=Path('/home/guagua/bench2dex2/runs/official_components_reprocess/sam3')


def atomic_npz(path,**values):
    temporary=path.with_suffix(path.suffix+'.tmp')
    with temporary.open('xb') as f:
        np.savez_compressed(f,**values);f.flush();os.fsync(f.fileno())
    temporary.replace(path)


def numpy(value):
    return value.detach().cpu().numpy() if torch.is_tensor(value) else np.asarray(value)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run',default='sam31_modelscope_v1')
    p.add_argument('--checkpoint',type=Path,default=ROOT/'weights/sam3.1/sam3.1_multiplex.pt')
    p.add_argument('--start',type=int,default=80)
    p.add_argument('--end',type=int,default=324)
    a=p.parse_args();run=ROOT/'runs'/a.run;out=run/'segmentation'
    out.mkdir(parents=True,exist_ok=False)
    ids=np.arange(a.start,a.end+1)
    prompts=json.loads((LEGACY/'prompts.json').read_text());anchor=prompts['source_anchor']
    assert a.start<=anchor<=a.end and a.start>=80 and a.end<=324
    weights=json.loads(a.checkpoint.with_name('download_provenance.json').read_text())
    assert weights['matches_official_checkpoint_pointer']
    assert sha256(a.checkpoint)==weights['files'][a.checkpoint.name]['sha256']
    frames=out/'frames';frames.mkdir()
    source_hashes={}
    for k,f in enumerate(ids):
        source=LEGACY/'frames'/f'{int(f)-80:06d}.jpg'
        assert source.is_file()
        (frames/f'{k:06d}.jpg').symlink_to(source)
        source_hashes[str(int(f))]=sha256(source)
    save_json(out/'prompts.json',dict(prompts,source=str(LEGACY/'prompts.json'),
        sha256=sha256(LEGACY/'prompts.json'),note='Exact former SAM3 single-anchor point prompts; original seed came from reviewed SAM2 masks, not independent annotation.'))
    source=ROOT/'third_party/sam3'
    commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=source,text=True).strip()
    import sam3
    assert Path(sam3.__file__).resolve().parent==source/'sam3',('Wrong SAM3 source package',sam3.__file__)
    from sam3.model_builder import build_sam3_predictor
    torch.set_num_threads(4);torch.manual_seed(7);np.random.seed(7)
    start=time.monotonic()
    predictor=build_sam3_predictor(version='sam3.1',checkpoint_path=str(a.checkpoint),
        compile=False,warm_up=False,use_fa3=False,use_rope_real=False,async_loading_frames=False)
    # Pinned upstream commit mismatch: base start_session always forwards
    # offload_state_to_cpu, but multiplex init_state has no such parameter.
    # Drop ONLY that unsupported keyword; it is False and never enabled here,
    # so video frames and masks are unaffected. Any other difference still fails.
    import inspect
    if 'offload_state_to_cpu' not in inspect.signature(predictor.model.init_state).parameters:
        original_init_state=predictor.model.init_state
        def init_state_compat(*args,**kwargs):
            assert kwargs.pop('offload_state_to_cpu',False) is False,(
                'offload_state_to_cpu=True is not supported by multiplex init_state')
            return original_init_state(*args,**kwargs)
        predictor.model.init_state=init_state_compat
        api_shim='dropped unsupported offload_state_to_cpu=False in start_session; no other argument changed'
    else:
        api_shim=None
    # The upstream builder uses strict=False during assembly. Verify the FINAL
    # full model keys and shapes; do not silently accept partially loaded weights.
    state=torch.load(a.checkpoint,map_location='cpu',weights_only=True,mmap=True)
    if 'model' in state:state=state['model']
    expected=predictor.model.state_dict()
    missing=sorted(expected.keys()-state.keys());extra=sorted(state.keys()-expected.keys())
    shared=sorted(expected.keys()&state.keys())
    mismatched=[k for k in shared if expected[k].shape!=state[k].shape]
    # Missing/mismatched keys would leave model parts uninitialized. Unexpected
    # checkpoint entries are unused by inference; record them instead of hiding them.
    # Compare EVERY shared tensor value, not just a sample: this proves the
    # builder's strict=False load actually copied the checkpoint into the model.
    value_mismatch=[k for k in shared if not torch.equal(expected[k].detach().cpu(),state[k].detach().cpu())]
    save_json(out/'model_load_audit.json',{'model_type':type(predictor.model).__name__,
        'source_commit':commit,'source_package':sam3.__file__,
        'missing_keys':missing,'unexpected_keys':extra,'unexpected_key_count':len(extra),
        'shape_mismatch_keys':mismatched,'value_checked_keys':len(shared),
        'value_mismatch_keys':value_mismatch,
        'expected_tensor_count':len(expected),'checkpoint_tensor_count':len(state),
        'shared_tensor_count':len(shared),'checkpoint_sha256':sha256(a.checkpoint),
        'compatibility_shim':api_shim})
    assert not missing and not mismatched and not value_mismatch,(
        'Incomplete SAM3.1 checkpoint load',missing,mismatched,value_mismatch)
    del state,expected
    masks=np.zeros((len(ids),3,540,960),bool);counts=Counter();returned_ids=set()
    sid=None
    try:
        with torch.inference_mode(),torch.autocast('cuda',dtype=torch.bfloat16):
            sid=predictor.handle_request(dict(type='start_session',resource_path=str(frames),offload_video_to_cpu=True))['session_id']
            for prompt in prompts['prompts']:
                predictor.handle_request(dict(type='add_prompt',session_id=sid,frame_index=anchor-a.start,
                    obj_id=prompt['obj_id'],points=prompt['points'],point_labels=prompt['labels'],rel_coordinates=True))
            for response in predictor.handle_stream_request(dict(type='propagate_in_video',session_id=sid,
                    propagation_direction='both',start_frame_index=anchor-a.start)):
                k=int(response['frame_index']);assert 0<=k<len(ids)
                outputs=response['outputs'];obj_ids=numpy(outputs['out_obj_ids']).astype(int)
                predictions=numpy(outputs['out_binary_masks']).astype(bool)
                assert len(predictions)==len(obj_ids) and len(set(obj_ids.tolist()))==len(obj_ids)
                if len(predictions):assert predictions.shape[1:]==(540,960)
                frame=np.zeros((3,540,960),bool)
                for obj,mask in zip(obj_ids,predictions):
                    returned_ids.add(int(obj));assert obj in [1,2,3],('Unexpected prompted object ID',obj)
                    frame[obj-1]=mask
                if counts[k]:
                    assert np.array_equal(masks[k],frame),('Conflicting duplicate anchor output',int(ids[k]))
                masks[k]=frame;counts[k]+=1
                print('SAM3.1 source',int(ids[k]),'IDs',obj_ids.tolist(),'area',frame.sum((1,2)).tolist(),flush=True)
    finally:
        if sid is not None:predictor.handle_request(dict(type='close_session',session_id=sid))
    received=np.zeros(len(ids),bool);received[list(counts)]=True
    class_names=np.array(['left_hand','right_hand','stand'])
    if not received.all():
        # Keep partial predictions as evidence; never publish a consumer interface
        # for an incomplete 245-frame sequence.
        missing_frames=ids[~received].tolist()
        atomic_npz(out/'incomplete_masks.npz',masks=masks,frame_indices=ids,
            class_names=class_names,received=received)
        save_json(out/'report.json',{'status':'FAILED_incomplete_frame_coverage',
            'SAM3_1_inference_executed':True,'frames_received':int(received.sum()),
            'missing_source_frames':missing_frames,'source_frames':ids.tolist(),
            'checkpoint_sha256':sha256(a.checkpoint),'consumer_config_generated':False,
            'note':'Partial predictions retained in incomplete_masks.npz; no masks.npz or config was published.'})
        raise RuntimeError(('Missing source frames',missing_frames))
    atomic_npz(out/'raw_masks.npz',masks=masks,frame_indices=ids,class_names=class_names)
    overlap=masks.sum(1)>1
    cleaned=masks&~overlap[:,None]
    atomic_npz(out/'masks.npz',masks=cleaned,frame_indices=ids,class_names=class_names)
    baseline=np.load(LEGACY/'masks.npz');mapping={int(f):i for i,f in enumerate(baseline['frame_indices'])}
    assert baseline['class_names'].tolist()==class_names.tolist(),(
        'Legacy class order differs',baseline['class_names'].tolist())
    old=baseline['masks'][[mapping[int(f)] for f in ids]]
    intersection=(old&cleaned).sum((2,3));union=(old|cleaned).sum((2,3))
    agreement=np.divide(intersection,union,out=np.ones_like(intersection,dtype=float),where=union>0)
    colors=np.array([[55,170,245],[235,125,95],[110,205,70]],np.uint8)
    video=out/'sam3_vs_sam31.mp4';pictures=[];selected=set(np.linspace(0,len(ids)-1,9).astype(int).tolist())
    with av.open(str(video),'w') as writer:
        stream=writer.add_stream('libx264',rate=30);stream.width=1920;stream.height=600
        stream.pix_fmt='yuv420p';stream.options={'crf':'20','preset':'fast'}
        for k,f in enumerate(ids):
            image=cv2.imread(str(frames/f'{k:06d}.jpg'));panels=[]
            for name,mask in [('Previous SAM3',old[k]),('New SAM3.1 multiplex (ModelScope)',cleaned[k])]:
                overlay=image.copy()
                for h in range(3):overlay[mask[h]]=(overlay[mask[h]]*.55+colors[h]*.45).astype('uint8')
                band=np.full((60,960,3),246,np.uint8)
                cv2.putText(band,f'{name} | source {f}',(12,24),cv2.FONT_HERSHEY_SIMPLEX,.65,(20,30,20),1,cv2.LINE_AA)
                cv2.putText(band,'Same one-frame point prompts; old/new disagreement is NOT accuracy',(12,49),cv2.FONT_HERSHEY_SIMPLEX,.55,(20,30,20),1,cv2.LINE_AA)
                panels.append(np.vstack([band,overlay]))
            combined=np.hstack(panels)
            for packet in stream.encode(av.VideoFrame.from_ndarray(combined,format='bgr24')):writer.mux(packet)
            if k in selected:
                cv2.imwrite(str(out/f'comparison_{f:06d}.jpg'),combined)
                pictures.append(cv2.resize(combined,(640,200)))
        for packet in stream.encode():writer.mux(packet)
    if len(pictures)==9:cv2.imwrite(str(out/'overview.jpg'),np.vstack([np.hstack(pictures[i:i+3]) for i in range(0,9,3)]))
    with av.open(str(video)) as reader:pts=[float(f.pts*f.time_base) for f in reader.decode(video=0)]
    np.testing.assert_allclose(pts,np.arange(len(ids))/30,atol=1e-6)
    empty={name:ids[cleaned[:,h].sum((1,2))==0].tolist() for h,name in enumerate(class_names)}
    area_fraction=cleaned.sum((2,3))/(540*960)
    large={name:ids[area_fraction[:,h]>(.35 if h<2 else .9)].tolist() for h,name in enumerate(class_names)}
    quality_ok=not any(empty.values()) and not any(large.values())
    audit=json.loads((out/'model_load_audit.json').read_text())
    save_json(out/'report.json',{'method':'actual SAM3.1 multiplex video prediction, new official code, local original-format ModelScope checkpoint',
        'source_commit':commit,'all_shared_checkpoint_tensors_value_verified':True,
        'compatibility_shim':api_shim,
        'model_load_audit':str(out/'model_load_audit.json'),
        'model_keys_verified':{'missing':len(audit['missing_keys']),
            'shape_mismatch':len(audit['shape_mismatch_keys']),
            'value_mismatch':len(audit['value_mismatch_keys']),
            'value_checked_tensors':audit['value_checked_keys'],
            'unexpected_checkpoint_keys':audit['unexpected_keys']},
        'source_frames':ids.tolist(),'anchor_source_frame':anchor,'frames_processed':len(counts),
        'checkpoint_sha256':sha256(a.checkpoint),'weights_provider':'ModelScope facebook/sam3.1',
        'weights_revision':weights['revision'],'matches_official_HF_pointer':True,
        'SAM3_1_inference_executed':True,'old_masks_used_as_predictions':False,
        'source_JPEG_hashes':source_hashes,'prompt_file_sha256':sha256(LEGACY/'prompts.json'),
        'legacy_masks_sha256':sha256(LEGACY/'masks.npz'),'masks_sha256':sha256(out/'masks.npz'),
        'empty_source_frames':empty,'mask_area_pixels':cleaned.sum((2,3)).tolist(),
        'mask_area_fraction_max':{name:float(area_fraction[:,h].max()) for h,name in enumerate(class_names)},
        'suspicious_large_mask_source_frames':large,
        'quality_gate_passed':quality_ok,'consumer_config_generated':quality_ok,
        'overlap_pixels_excluded':overlap.sum((1,2)).tolist(),'returned_object_ids':sorted(returned_ids),
        'duplicate_frame_responses':{str(int(ids[k])):n for k,n in counts.items() if n>1},
        'old_new_agreement_IoU_median':dict(zip(class_names,np.median(agreement,axis=0).tolist())),
        'seconds_including_model_load_and_render':time.monotonic()-start,
        'python':sys.version,'torch':torch.__version__,'sam3_package':importlib.metadata.version('sam3'),
        'compile':False,'flash_attention3':False,'attention':'PyTorch SDPA','video':str(video),
        'decoded_video_frames':len(pts),'fps':30,'interface_compatible':True,'full_HOI_rerun':False,
        'limitations':['same reviewed prior-mask-derived point prompts; not independent segmentation annotations',
            'class identities follow fixed prompted IDs, not inferred anatomical handedness',
            'three classes only; no independently segmented rigid parts or tabletop',
            'old-new IoU measures agreement, not accuracy; no ground truth',
            'existing 3D reconstruction remains old SAM3 control; not silently relabeled as SAM3.1']})
    if len(ids)==245 and quality_ok:
        cfg=config();cfg.update(observation_masks=str(out/'masks.npz'),
            segmentation_mode='SAM3_1_multiplex_ModelScope_same_single_anchor_point_prompts',
            masks_source_tag='sam31',
            masks_version='SAM3.1 multiplex; real 245-frame inference; ModelScope original checkpoint',
            segmentation_report=str(out/'report.json'))
        destination=ROOT/'configs/phone_stand_sam31.json'
        if destination.exists():raise FileExistsError(f'Refuse to overwrite config: {destination}')
        save_json(destination,cfg)
        print('New downstream segmentation config:',destination,flush=True)
    print('DONE SAM3.1 real inference:',out,flush=True)


if __name__=='__main__':main()
