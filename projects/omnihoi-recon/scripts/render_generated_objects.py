"""Compare CAD to newly generated, independently registered rigid parts, no HOI claim."""
import os
os.environ.setdefault('PYOPENGL_PLATFORM','egl')
import argparse,json
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'src'),str(ROOT/'scripts')]
import av
import cv2
import numpy as np
import pyrender
import trimesh
from scipy.spatial.transform import Rotation
from omnihoi_recon.common import save_json
from omnihoi_recon.geometry import Asset
from compare_pilot import render,label


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run',default='adaptive_contact_v2_sam3_control')
    a=p.parse_args();run=ROOT/'runs'/a.run
    diag=run/'object_diagnostics';out=diag/'comparison'
    parts=['base','arm','tray'];tracks={};meshes={};summaries={}
    ids=np.arange(80,325)
    for part in parts:
        directory=diag/'foundationpose'/part
        track=np.load(directory/'poses.npz');np.testing.assert_array_equal(track['source_frame_idx'],ids)
        tracks[part]=track['T_camera_object'];meshes[part]=trimesh.load(directory/'tracking_local.obj',process=False,force='mesh')
        report=json.loads((directory/'report.json').read_text())
        assert report['iterations_per_registration']==5 and not report['FoundationPose_plus_plus_used']
        poses=tracks[part];valid=np.isfinite(poses).all(axis=(1,2))
        adjacent=valid[1:]&valid[:-1]
        translation=np.linalg.norm(np.diff(poses[:,:3,3],axis=0)[adjacent],axis=-1)*1000
        rotation=Rotation.from_matrix((poses[1:,:3,:3]@poses[:-1,:3,:3].transpose(0,2,1))[adjacent]).magnitude()*180/np.pi
        records=json.loads((directory/'per_frame.json').read_text())
        summaries[part]={'finite_pose_frames':int(valid.sum()),'total_frames':245,'mask_iou_median':report['mask_iou_median'],
            'translation_step_mm_p50_p95_max':np.percentile(translation,[50,95,100]).tolist() if len(translation) else None,
            'rotation_step_deg_p50_p95_max':np.percentile(rotation,[50,95,100]).tolist() if len(rotation) else None,
             'rotation_steps_over_90_deg':int((rotation>90).sum()),'source_mesh_sha256':report['mesh_sha256'],
            'rotation_jump_source_frame_pairs':np.stack([ids[:-1][adjacent],ids[1:][adjacent]],axis=1)[rotation>90].tolist(),
             'failure_source_frames':[r['source_frame_idx'] for r in records if r['status']!='registered_from_mask']}
    out.mkdir(exist_ok=False)
    asset=Asset();obj=np.load(run/'objects/articulated_initial.npz')
    K=np.load(run/'initialization/wilor_raw.npz')['camera_K']
    renderer=pyrender.OffscreenRenderer(960,540)
    video=out/'generated_parts_comparison.mp4'
    writer=av.open(str(video),'w');stream=writer.add_stream('libx264',rate=30)
    stream.width,stream.height=1920,1236;stream.pix_fmt='yuv420p';stream.options={'crf':'20','preset':'fast'}
    overview=ids[np.linspace(0,244,9).astype(int)];pictures=[]
    for k,f in enumerate(ids):
        source=cv2.imread(str(run/'frames'/f'{f:06d}.png'))
        world=np.linalg.inv(obj['T_camera_base'][k])
        posed=asset.posed(obj['object_joint_q_rad'][k],obj['T_camera_base'][k])
        cad=[posed['base'],posed['arm'],trimesh.util.concatenate([posed[n] for n in ['tray','hook_left','hook_right']])]
        generated=[];invalid=[]
        for part in parts:
            pose=tracks[part][k]
            if not np.isfinite(pose).all():invalid.append(part);continue
            mesh=meshes[part].copy();mesh.apply_transform(pose);generated.append(mesh)
        note=f'source {f} | original source timeline, 30fps'
        cols=[np.vstack([label(source,'Source video',note),
            label(source,'OBJECT-ONLY DIAGNOSTIC','SAM3D generated base/arm/tray; original FoundationPose'),
            label(source,'Not a complete hand-object reconstruction','No hinge constraints, no contact optimization on generated mesh')])]
        for name,meshlist,subtitle in [('Previous articulated CAD',cad,'sparse 2D fit + PCHIP; unknown hooks nominal zero'),
                ('New SAM3D + FoundationPose parts',generated,'independent raw per-frame register x5; NO hinge constraints')]:
            renderer.viewport_width,renderer.viewport_height=960,540
            rgb,depth=render(meshlist,renderer,K=K)
            overlay=source.copy();visible=depth>0
            overlay[visible]=(.5*source[visible]+.5*rgb[visible]).astype('uint8')
            renderer.viewport_width,renderer.viewport_height=640,360
            front,_=render(meshlist,renderer,view='front',T_world_camera=world)
            side,_=render(meshlist,renderer,view='side',T_world_camera=world)
            cols.append(np.vstack([label(overlay,name,note),label(front,'Fixed front +X',subtitle),
                label(side,'Fixed side -Y','Missing pose: '+','.join(invalid) if invalid and meshlist is generated else 'Old SAM3 + CAD-assisted part masks; NOT SAM3.1')]))
        image=np.hstack(cols)
        for packet in stream.encode(av.VideoFrame.from_ndarray(image,format='bgr24')):writer.mux(packet)
        cv2.imwrite(str(out/f'comparison_{f:06d}.jpg'),image)
        if f in overview:pictures.append(cv2.resize(image,(640,412)))
        print('Generated object diagnostic rendered',f,flush=True)
    for packet in stream.encode():writer.mux(packet)
    writer.close();renderer.delete()
    cv2.imwrite(str(out/'overview.jpg'),np.vstack([np.hstack(pictures[i:i+3]) for i in range(0,9,3)]))
    with av.open(str(video)) as reader:pts=[float(f.pts*f.time_base) for f in reader.decode(video=0)]
    np.testing.assert_allclose(pts,np.arange(245)/30,atol=1e-6)
    save_json(out/'report.json',{'video':str(video),'decoded_frames':len(pts),'fps':30,'source_frames':ids.tolist(),
        'parts':summaries,'keyframe_holds':False,'SAM3_1_used':False,'baseline_promoted':False,
        'scope':'actual separately generated rigid parts and original FoundationPose registration for all source frames; no integrated HOI output',
        'limitations':['independent poses can disassemble or overlap; not a recovered jointed mechanism',
                       'part masks depend on CAD and old SAM3; do not meet independent segmentation control',
                       'no frame meets the <=5% occlusion proxy criterion; fallback uses largest visible area',
                       'no hand refinement against generated geometry; no claim of improved 3D accuracy']})

if __name__=='__main__':main()
