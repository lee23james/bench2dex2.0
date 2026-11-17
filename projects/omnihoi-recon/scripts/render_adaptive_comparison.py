"""Source / previous dense / new adaptive, all 245 frames without keyframe holds."""
import os
os.environ.setdefault('PYOPENGL_PLATFORM','egl')
os.environ.setdefault('OMP_NUM_THREADS','4')
import argparse
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'src'),str(ROOT/'scripts')]
import av
import cv2
import numpy as np
import pyrender
import trimesh
from omnihoi_recon.common import save_json,sha256,config
from omnihoi_recon.geometry import Asset
from compare_pilot import render,label


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run',default='adaptive_contact_v2_sam3_control')
    a=p.parse_args()
    run=ROOT/'runs'/a.run
    out=run/'comparison_refined_adaptive'
    out.mkdir(exist_ok=False)
    new=np.load(run/'refined_adaptive/hands.npz')
    prev_path=ROOT/'runs/continuous_v1/refined_trusted/hands.npz'
    prev=np.load(prev_path)
    obj=np.load(run/'objects/articulated_initial.npz')
    ids=new['source_frame_idx'];np.testing.assert_array_equal(ids,np.arange(80,325))
    np.testing.assert_array_equal(prev['source_frame_idx'],ids)
    frozen={str(Path(config()[c])/n):sha256(Path(config()[c])/n) for c in ['baseline','legacy_baseline'] for n in ['hands.npz','object_track.npz']}
    old_hash=sha256(prev_path)
    renderer=pyrender.OffscreenRenderer(960,540)
    asset=Asset()
    video=out/'full_comparison.mp4'
    writer=av.open(str(video),'w')
    stream=writer.add_stream('libx264',rate=30)
    stream.width,stream.height=1920,1236
    stream.pix_fmt='yuv420p';stream.options={'crf':'20','preset':'fast'}
    pictures=[]
    overview=ids[np.linspace(0,len(ids)-1,9).astype(int)]
    for k,f in enumerate(ids):
        source=cv2.imread(str(run/'frames'/f'{f:06d}.png'))
        objectmesh=asset.whole(obj['object_joint_q_rad'][k],obj['T_camera_base'][k])
        world=np.linalg.inv(obj['T_camera_base'][k])
        note=f'source {f} | 30fps | same cached articulated CAD'
        sourcecol=np.vstack([label(source,'Source video',note),
            label(source,'CONTROL: old SAM3 observations','SAM3.1 unavailable: gated weights, no local authorization'),
            label(source,'Adaptive recovery, not per-frame optimization','49 keys/hand, 196 frames/hand interpolated in MANO parameters')])
        cols=[sourcecol]
        for title,z in [('Previous continuous_v1',prev),('NEW adaptive + contact proxy',new)]:
            meshlist=[trimesh.Trimesh(z['vertices_camera_m'][k,h],z[f'faces_{side}'],process=False) for h,side in enumerate(['left','right'])]+[objectmesh]
            renderer.viewport_width,renderer.viewport_height=960,540
            rgb,depth=render(meshlist,renderer,K=z['camera_K'])
            overlay=source.copy();vis=depth>0
            overlay[vis]=(.5*source[vis]+.5*rgb[vis]).astype('uint8')
            renderer.viewport_width,renderer.viewport_height=640,360
            front,_=render(meshlist,renderer,view='front',T_world_camera=world)
            side,_=render(meshlist,renderer,view='side',T_world_camera=world)
            keynote='independent per-frame refinement'
            if z is new:
                keynote=' / '.join(s+(' KEY' if new['keyframe_mask'][k,h] else ' interp') for h,s in enumerate(['L','R']))
            cols.append(np.vstack([label(overlay,title,note+' | '+keynote),
                label(front,'Fixed front +X',keynote),label(side,'Fixed side -Y','Unknown hooks at nominal zero; not collision-free')]))
        image=np.hstack(cols)
        for packet in stream.encode(av.VideoFrame.from_ndarray(image,format='bgr24')):
            writer.mux(packet)
        cv2.imwrite(str(out/f'comparison_{f:06d}.jpg'),image)
        if f in overview:
            pictures.append(cv2.resize(image,(640,412)))
        print('Rendered adaptive',f,flush=True)
    for packet in stream.encode():writer.mux(packet)
    writer.close();renderer.delete()
    sheet=np.vstack([np.hstack(pictures[i:i+3]) for i in range(0,9,3)])
    cv2.imwrite(str(out/'overview.jpg'),sheet)
    with av.open(str(video)) as reader:
        pts=[float(fr.pts*fr.time_base) for fr in reader.decode(video=0)]
    np.testing.assert_allclose(pts,np.arange(len(ids))/30,atol=1e-6)
    assert sha256(prev_path)==old_hash
    for path,digest in frozen.items():assert sha256(path)==digest
    save_json(out/'validation.json',{'video':str(video),'decoded_frames':len(pts),'fps':30,
        'source_frames':ids.tolist(),'dense_reconstruction':True,'keyframe_hold_seconds':None,
        'dense_hand_recovery':'49 adaptive keyframes and 196 parameter-interpolated frames per hand',
        'segmentation':'old SAM3 control, NOT SAM3.1','object':'same cached articulated CAD, NOT SAM3D/FoundationPose',
        'baseline_hashes_unchanged':frozen,'previous_continuous_sha256':old_hash})
    print('Validated comparison',video,flush=True)

if __name__=='__main__':main()
