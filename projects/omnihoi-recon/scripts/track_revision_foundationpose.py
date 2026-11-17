"""Original FoundationPose mask registration, five iterations, rigid-part diagnostic."""
import os
os.environ.setdefault('TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD','1')
os.environ.setdefault('PYOPENGL_PLATFORM','egl')
import argparse,json,time,logging
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'src'),str(ROOT/'third_party/FoundationPose')]
import av
import cv2
import numpy as np
import torch
import trimesh
from estimater import FoundationPose,ScorePredictor,PoseRefinePredictor,dr
import Utils
from omnihoi_recon.common import save_json,sha256
from omnihoi_recon.rasterize import Rasterizer


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run',default='adaptive_contact_v2_sam3_control')
    p.add_argument('--part',choices=['base','arm','tray'],default='tray')
    p.add_argument('--max-frames',type=int,default=245)
    p.add_argument('--start-frame',type=int,default=80)
    p.add_argument('--reuse',help='Run-relative completed diagnostic directory, reuse successful frames only')
    a=p.parse_args();run=ROOT/'runs'/a.run
    out=run/'object_diagnostics/foundationpose'/a.part
    out.mkdir(parents=True,exist_ok=False)
    logging.getLogger().setLevel(logging.WARNING);torch.set_num_threads(4)
    if Utils.mycpp is None:
        raise RuntimeError('Original FoundationPose mycpp was not successfully built/imported')
    meshpath=run/'object_diagnostics/sam3d'/a.part/'tracking_mesh.obj'
    cached={}
    if a.reuse:
        cachedir=run/a.reuse
        prior=json.loads((cachedir/'report.json').read_text())
        assert prior['mesh_sha256']==sha256(meshpath) and prior['part']==a.part
        assert prior['iterations_per_registration']==5 and not prior['FoundationPose_plus_plus_used']
        cz=np.load(cachedir/'poses.npz')
        cr={r['source_frame_idx']:r for r in json.loads((cachedir/'per_frame.json').read_text())}
        cached={int(f):pose for f,pose in zip(cz['source_frame_idx'],cz['T_camera_object']) if cr[int(f)]['status']=='registered_from_mask'}
    mesh=trimesh.load(meshpath,process=False,force='mesh')
    original_center=mesh.bounds.mean(0)
    mesh.apply_translation(-original_center)
    mesh.export(out/'tracking_local.obj')
    scorer=ScorePredictor();refiner=PoseRefinePredictor();ctx=dr.RasterizeCudaContext()
    est=FoundationPose(mesh.vertices,mesh.vertex_normals,mesh=mesh,scorer=scorer,refiner=refiner,
                       glctx=ctx,debug=0,debug_dir=str(out/'debug'))
    md=np.load(run/'object_diagnostics/part_masks.npz')
    pi=list(md['part_names']).index(a.part)
    K=np.load(run/'initialization/wilor_raw.npz')['camera_K']
    tb=np.load(run/'timebase.npz')
    rows=np.flatnonzero(md['source_frame_idx']>=a.start_frame)[:a.max_frames]
    ids=md['source_frame_idx'][rows]
    align=json.loads((run/'scene_alignment.json').read_text())
    tables={r['source_frame_idx']:r for r in align['table_alignment']}
    G=np.asarray(align['T_camera_ref_map'])
    raster=Rasterizer();tensor=lambda x:torch.tensor(x,dtype=torch.float32,device='cuda')
    faces=torch.tensor(mesh.faces,dtype=torch.int32,device='cuda')
    video=out/'rigid_part_comparison.mp4'
    writer=av.open(str(video),'w');stream=writer.add_stream('libx264',rate=30)
    stream.width,stream.height=1920,600;stream.pix_fmt='yuv420p'
    stream.options={'crf':'20','preset':'fast'}
    poses=[];records=[];start=time.time()
    for row,f in zip(rows,ids):
        f=int(f);frame_start=time.time()
        pm=np.load(run/'pointmaps'/f'{f:06d}.npz')
        rec=tables[f];T=np.asarray(rec['T_ref_frame'])
        points=rec['scale']*pm['points']@T[:3,:3].T+T[:3,3]
        points=align['pointmap_metric_scale']*points@G[:3,:3].T+G[:3,3]
        valid=pm['valid']&np.isfinite(points).all(-1)&(points[...,2]>.01)
        depth=np.where(valid,points[...,2],0).astype(np.float32)
        bgr=cv2.imread(str(run/'frames'/f'{f:06d}.png'));rgb=cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB)
        mask=md['masks'][row,pi]
        count=int((valid&mask).sum())
        status='registered_from_mask'
        error=None
        reused=f in cached
        if reused:
            pose=cached[f]
        elif count>=4:
            try:
                pose=est.register(K=K,rgb=rgb,depth=depth,ob_mask=mask.astype(np.uint8),iteration=5)
                if not np.isfinite(pose).all():raise ValueError('nonfinite pose')
            except Exception as exc:
                # Do not silently hold or interpolate failed object tracks.
                pose=np.full((4,4),np.nan);status='registration_failed';error=repr(exc)
                logging.exception('FoundationPose failed source %s',f)
        else:
            pose=np.full((4,4),np.nan);status='insufficient_depth_mask'
        prediction=np.zeros(mask.shape,bool);renderdepth=np.zeros(mask.shape,np.float32)
        if status=='registered_from_mask':
            vertices=np.asarray(mesh.vertices)@pose[:3,:3].T+pose[:3,3]
            with torch.no_grad():
                rr=raster(tensor(vertices),faces,tensor(K))
                prediction=rr['face_id'][0].cpu().numpy()>=0
                renderdepth=rr['depth'][0].cpu().numpy()
        ambiguous=(prediction&valid)
        iou=float((prediction&mask).sum()/max((prediction|mask).sum(),1))
        deptherr=float(np.median(abs(renderdepth[ambiguous]-depth[ambiguous]))*1000) if ambiguous.any() else None
        left=bgr.copy();left[mask]=(.55*left[mask]+.45*np.array([70,220,70])).astype('uint8')
        right=bgr.copy();right[prediction]=(.55*right[prediction]+.45*np.array([60,150,240])).astype('uint8')
        band=np.full((60,1920,3),245,np.uint8)
        cv2.putText(band,f'Source {f} | CAD-assisted {a.part} visibility mask (NOT SAM3.1)',(12,24),cv2.FONT_HERSHEY_SIMPLEX,.65,(30,40,30),1,cv2.LINE_AA)
        cv2.putText(band,f'New SAM3D + ORIGINAL FoundationPose: per-frame mask registration x5 | rigid PART ONLY | IoU {iou:.3f}',(12,49),cv2.FONT_HERSHEY_SIMPLEX,.59,(30,40,30),1,cv2.LINE_AA)
        image=np.vstack([band,np.hstack([left,right])])
        for packet in stream.encode(av.VideoFrame.from_ndarray(image,format='bgr24')):writer.mux(packet)
        if f in [80,110,145,170,200,240,270,300,324]:cv2.imwrite(str(out/f'check_{f:06d}.jpg'),image)
        poses.append(pose)
        records.append({'source_frame_idx':f,'status':status,'valid_mask_pixels':count,'seconds':time.time()-frame_start,
            'mask_iou':iou,'render_to_scene_depth_abs_median_mm':deptherr,'error':error,
            'reused_completed_registration':a.reuse if reused else None})
        np.savez_compressed(out/'poses.npz',source_frame_idx=ids[:len(poses)],T_camera_object=poses,
                            timestamp_s=tb['timestamp_s'][rows[:len(poses)]],camera_K=K)
        save_json(out/'per_frame.json',records)
        print('FoundationPose original',a.part,f,status,'IoU',round(iou,3),'seconds',round(time.time()-frame_start,2),flush=True)
    for packet in stream.encode():writer.mux(packet)
    writer.close()
    with av.open(str(video)) as reader:pts=[float(fr.pts*fr.time_base) for fr in reader.decode(video=0)]
    np.testing.assert_allclose(pts,np.arange(len(ids))/30,atol=1e-6)
    save_json(out/'report.json',{'method':'original FoundationPose full rotation-grid register from every frame mask; iteration=5',
        'source_frames':ids.tolist(),'part':a.part,'mesh_source':str(meshpath),'mesh_sha256':sha256(meshpath),
        'source_code':str(ROOT/'third_party/FoundationPose'),'FoundationPose_plus_plus_used':False,
        'scorer_checkpoint_sha256':sha256(ROOT/'third_party/FoundationPose/weights/2024-01-11-20-02-45/model_best.pth'),
        'refiner_checkpoint_sha256':sha256(ROOT/'third_party/FoundationPose/weights/2023-10-28-18-33-37/model_best.pth'),
        'iterations_per_registration':5,'successful':sum(r['status']=='registered_from_mask' for r in records),
        'reused_completed_handled_frames':sum(r['reused_completed_registration'] is not None for r in records),
        'failures':sum(r['status']!='registered_from_mask' for r in records),'seconds':time.time()-start,
        'mask_iou_median':float(np.median([r['mask_iou'] for r in records])),
        'video':str(video),'decoded_frames':len(pts),'fps':30,'SAM3_1_used':False,'baseline_promoted':False,
        'scope':'separate rigid-part diagnostic, NOT integrated with hand optimization or complete articulated reconstruction',
        'limitations':['CAD-assisted masks are not independent observations','monocular depth in cached known-asset gauge, not RGB-D sensor',
                       'full-grid registration each frame may have symmetry flips; raw poses retained without smoothing',
                       'no hinge constraints, scale coupling or joint consistency recovered']})

if __name__=='__main__':main()
