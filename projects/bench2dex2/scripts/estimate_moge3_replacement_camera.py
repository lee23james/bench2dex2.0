"""Replace the old camera estimator on its exact original138 source frames.

Camera only: no new hand-to-object translation/depth alignment is performed.
"""
import hashlib
import json
import os
from pathlib import Path
import sys
import time
import warnings
os.environ.setdefault('FLEX_GEMM_AUTOTUNE_MODE', 'never')
os.environ.setdefault('OMP_NUM_THREADS', '4')
ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/'third_party/MoGe'), str(ROOT/'third_party/utils3d-moge')]
import av
import numpy as np
import torch
from moge.model.v3 import MoGeModel

OUT = ROOT/'runs/moge3_camera_replacement/camera'


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(8*1024*1024),b''): h.update(b)
    return h.hexdigest()


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    previous_path=ROOT/'runs/oblique_reconstruction/depth/manifest.json'
    previous=json.loads(previous_path.read_text())
    ids=previous['processed_frames']
    assert len(ids)==138
    video=ROOT/'data/raw/phone_stand_oblique.mov'
    weights=ROOT/'weights/moge-3-vitl/model.pt'
    assert sha(video)==previous['video_sha256']
    weights_sha=sha(weights)
    assert weights_sha=='9b41b7b9f65ad80aab7ad686f5e9cc0d1fd33f1964022618dfbcd52fc1fb7925'
    identity={'model':'MoGe-3','weights_sha256':weights_sha,'source_video_sha256':sha(video),
              'source_frames':ids,'tokens':previous['num_tokens'],'refine_steps':3,
              'force_projection':True,'use_fp16':True,'apply_mask':True,
              'previous_manifest_sha256':sha(previous_path)}
    progress=OUT/'inference.json'
    old=json.loads(progress.read_text()) if progress.exists() else {}
    if old: assert old['identity']==identity
    records=old.get('frames',{})
    torch.set_num_threads(4);torch.manual_seed(2026)
    with warnings.catch_warnings():
        warnings.filterwarnings('error',message=r'.*parameter\(s\).*checkpoint.*')
        model=MoGeModel.from_pretrained(str(weights)).eval().cuda()
    assert hasattr(model,'refiner')
    with av.open(str(video)) as container:
        for f,frame in enumerate(container.decode(video=0)):
            if f not in ids or str(f) in records:continue
            rgb=frame.to_ndarray(format='rgb24')
            prior=np.load(previous_path.parent/previous['frames'][str(f)]['npz'])
            np.testing.assert_array_equal(rgb,prior['rgb'])
            image=torch.from_numpy(rgb).permute(2,0,1).cuda().float()/255
            start=time.monotonic()
            with torch.inference_mode():
                prediction=model.infer(image,num_tokens=identity['tokens'],refine_steps=3,
                                       force_projection=True,apply_mask=True,use_fp16=True)
            torch.cuda.synchronize()
            K=np.diag([rgb.shape[1],rgb.shape[0],1.])@prediction['intrinsics'].float().cpu().numpy()
            K[:2,2]-=.5
            assert np.isfinite(K).all() and K[0,0]>0
            records[str(f)]={'intrinsics_opencv_px':K.tolist(),'inference_s':time.monotonic()-start,
                             'rgb_sha256':hashlib.sha256(rgb.tobytes()).hexdigest(),
                             'old_focal_px':previous['frames'][str(f)]['intrinsics_opencv_px'][0][0]}
            progress.write_text(json.dumps({'identity':identity,'frames':records},indent=2))
            print('camera',f,round(K[0,0],3),flush=True)
            del prediction,image
    assert set(records)==set(map(str,ids))
    all_K=np.array([records[str(f)]['intrinsics_opencv_px'] for f in ids])
    estimates=OUT/'camera_estimates.npz'
    if estimates.exists():
        existing=np.load(estimates)
        np.testing.assert_array_equal(existing['frame_indices'],ids)
        np.testing.assert_array_equal(existing['intrinsics_opencv_px'],all_K)
    else:
        np.savez_compressed(estimates,frame_indices=ids,intrinsics_opencv_px=all_K)
    focal=round(float(np.median(all_K[:,0,0])),3)
    K=[[focal,0,479.5],[0,focal,269.5],[0,0,1]]
    config={'model':'MoGe-3','camera_K_opencv':K,'selected_constant_focal_px':focal,
            'aggregation':'Median fx over exact original138 source frames0..409; rounded to0.001px, same as old constant-K recipe.',
            'camera_estimates_npz':str(estimates),'camera_estimates_sha256':sha(estimates),
            'weights_sha256':weights_sha,'num_tokens':identity['tokens'],'refine_steps':3,
            'source_frames':ids,'source_video_sha256':identity['source_video_sha256'],
            'focal_p05_p95_px':np.percentile(all_K[:,0,0],[5,95]).tolist(),
            'previous_selected_focal_px':757.166,'extra_object_translation_alignment':False}
    (OUT/'camera_config.json').write_text(json.dumps(config,indent=2))
    print(json.dumps(config,indent=2),flush=True)


if __name__=='__main__':main()
