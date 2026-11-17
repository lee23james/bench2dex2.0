"""Inspect true HaWoR/MANO-buffer hand meshes with the known articulated asset.

No per-hand pose/depth edits are applied here. The supplied object's camera must
match the hand inference camera. Raw and refined inputs are rendered separately.
"""
from __future__ import annotations
import os
os.environ.setdefault('PYOPENGL_PLATFORM','egl')
import argparse,hashlib,importlib.util,json,sys
from pathlib import Path
import av,cv2,numpy as np,pyrender,trimesh
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from bench2dex2.surface_reconstruction import COLORS,render_meshes,label
from bench2dex2.object_tracking import fit_camera
from render_asset_mesh import load_parts,base_transform
from mesh_scene_config import add_scene_args,load_scene,scene_path,contact_phase,frame_list,selected_frames,review_frames,provenance,print_dry_run


def object_parts(track,frame,parts,mechanism,design,T=None):
    q=np.nan_to_num(track['object_joint_q_rad'][frame])
    pivot=[design['parameters']['pivot_x'],0,design['dimensions_m']['lower_pivot_height']]
    poses=mechanism.pose_transforms(design,pivot,*np.rad2deg(q))
    B=base_transform(track['base_pose_world'][frame])
    if T is None:T=track['camera_T_world'][frame]
    out=[]
    for item in parts:
        mesh=item['mesh'].copy();mesh.apply_transform(T@B@poses[item['body']])
        mesh.visual.vertex_colors=np.tile([95,197,114,255],(len(mesh.vertices),1))
        out.append((item['body'],mesh))
    return out


def source_render(meshes,K,renderer):
    scene=pyrender.Scene(bg_color=[1,1,1,1],ambient_light=[.45,.45,.45])
    for m in meshes:
        rendered=pyrender.Mesh.from_trimesh(m,smooth=True)
        for primitive in rendered.primitives:
            primitive.material.doubleSided=True
            primitive.material.metallicFactor=0.
        scene.add(rendered)
    pose=np.diag([1.,-1.,-1.,1.])
    scene.add(pyrender.IntrinsicsCamera(K[0,0],K[1,1],K[0,2],K[1,2],znear=.001,zfar=10),pose=pose)
    scene.add(pyrender.DirectionalLight(color=np.ones(3),intensity=1.0),pose=pose)
    rgb,depth=renderer.render(scene,flags=pyrender.RenderFlags.SKIP_CULL_FACES)
    return cv2.cvtColor(rgb,cv2.COLOR_RGB2BGR),depth


def run(a):
    if a.stride<1 or a.keyframe_count<1 or (a.fps is not None and a.fps<=0):raise ValueError('Positive stride/keyframe-count/fps required')
    scene_config=load_scene(a.scene_config)
    a.hands=scene_path(scene_config,'mano_raw',a.hands);a.object=scene_path(scene_config,'object_track',a.object)
    a.asset=scene_path(scene_config,'asset',a.asset);a.video=scene_path(scene_config,'video',a.video)
    a.output=scene_path(scene_config,'render_output',a.output)
    tracker_path=scene_path(scene_config,'tracker',a.tracker)
    mismatch=a.camera_mismatch or scene_config.get('camera_mismatch','error')
    requested=frame_list(a.keyframes) if a.keyframes is not None else scene_config.get('keyframes')
    if a.uniform_keyframes:requested=None
    if a.dry_run:
        return print_dry_run(scene_config,dict(hands=a.hands,object_track=a.object,asset=a.asset,video=a.video,
            tracker=tracker_path,output=a.output),camera_mismatch=mismatch,keyframes=requested,keyframe_count=a.keyframe_count,
            start_frame=a.start_frame,end_frame=a.end_frame,stride=a.stride)
    a.output.mkdir(parents=True,exist_ok=True)
    hands=np.load(a.hands);track=np.load(a.object);tracker=np.load(tracker_path)
    design=json.loads((a.asset/'design.json').read_text())
    spec=importlib.util.spec_from_file_location('stand_mechanism_mesh',a.asset/'mechanism.py');fk=importlib.util.module_from_spec(spec);spec.loader.exec_module(fk)
    parts=load_parts(a.asset)
    cap=cv2.VideoCapture(str(a.video));renderer=pyrender.OffscreenRenderer(640,360)
    fps=float(a.fps or cap.get(cv2.CAP_PROP_FPS) or 30)
    from fractions import Fraction
    output=av.open(str(a.output/'hand_object_meshes.mp4'),'w');stream=output.add_stream('libx264',rate=Fraction(str(fps)).limit_denominator(100000))
    stream.width=1280;stream.height=844;stream.pix_fmt='yuv420p';stream.options={'crf':'19','preset':'fast'}
    records=[];gallery=[];viewer=[]
    allframes=hands['frame_indices']
    eligible=selected_frames(allframes,start=a.start_frame,end=a.end_frame)
    snapshot_frames=review_frames(eligible,requested,count=a.keyframe_count)
    chosen_frames=np.unique(np.r_[eligible[::a.stride],np.array(sorted(snapshot_frames),int)])
    lookup={int(frame):k for k,frame in enumerate(allframes)}
    chosen=np.array([lookup[int(frame)] for frame in chosen_frames])
    # One inspection camera for the complete sequence; never reframe each frame.
    view_reference=int(chosen[len(chosen)//2])
    view_points=np.concatenate([m.vertices for _,m in object_parts(track,int(allframes[view_reference]),parts,fk,design)])
    lo,hi=np.percentile(view_points,[1,99],axis=0)
    view_center=(lo+hi)/2;view_radius=max(.12,float(np.max(hi-lo))*1.2)
    camera_cache={};camera_refits=0
    for chosen_position,k in enumerate(chosen):
        idx=int(allframes[k]);K=hands['camera_K'][k]
        if np.max(np.abs(K-track['camera_K']))>.1:
            if mismatch=='error':raise ValueError('Hand/object camera intrinsics differ; provide a shared-camera track or explicitly request camera refit')
            key=tuple(np.asarray(K).ravel())
            if key not in camera_cache:
                annotation_path=scene_path(scene_config,'annotations',a.annotations)
                ann=json.loads(annotation_path.read_text())
                ann['camera_prior'].update(fx_px=float(K[0,0]),fy_px=float(K[1,1]),cx_px=float(K[0,2]),cy_px=float(K[1,2]))
                ext,_,_,_=fit_camera(ann,design)
                T=np.eye(4);T[:3,:3]=cv2.Rodrigues(ext[:3])[0];T[:3,3]=ext[3:]
                camera_cache[key]=T;camera_refits+=1
            T=camera_cache[key]
        else:T=track['camera_T_world'][idx]
        obj=object_parts(track,idx,parts,fk,design,T)
        meshes=[m for _,m in obj];hand_meshes=[];measure={}
        for side,name in enumerate(['left','right']):
            if not hands['valid'][k,side]:continue
            mesh=trimesh.Trimesh(hands['vertices_camera_m'][k,side],hands[f'faces_{name}'],process=False)
            mesh.visual.vertex_colors=np.tile(COLORS[side],(len(mesh.vertices),1));meshes.append(mesh);hand_meshes.append(mesh)
            joints=hands['joints_camera_m'][k,side];proj=joints@K.T;proj=proj[:,:2]/proj[:,2:3]
            obs=tracker['image_xy_px'][idx,side]
            width,height=hands['image_size_wh'] if 'image_size_wh' in hands else [cap.get(cv2.CAP_PROP_FRAME_WIDTH),cap.get(cv2.CAP_PROP_FRAME_HEIGHT)]
            finite=np.isfinite(obs).all(1)&(obs[:,0]>=0)&(obs[:,0]<width)&(obs[:,1]>=0)&(obs[:,1]<height)
            if 'hand_identity_ambiguous' in tracker and tracker['hand_identity_ambiguous'][idx]:finite[:]=False
            error=np.linalg.norm(proj[finite]-obs[finite],axis=1)
            measure[name]={'median_keypoint_disagreement_px':float(np.median(error)) if len(error) else None}
            phase=contact_phase(scene_config,idx,side)
            measure[name].update(contact_hypothesis_active=phase is not None,contact_hypothesis_body=phase['body'] if phase else None)
            if phase is not None:
                target=trimesh.util.concatenate([m for body,m in obj if body==phase['body']])
                ids=[0,5,9,13,17] if side==0 else [4,8]
                _,dist,_=trimesh.proximity.closest_point(target,joints[ids])
                measure[name].update(selected_joint_indices=ids,
                                    selected_landmark_semantics='interior palm joint centres' if side==0 else 'MANO thumb/index mesh-tip locations',
                                    selected_joint_surface_distance_mm=(dist*1000).tolist(),
                                    minimum_selected_joint_distance_mm=float(dist.min()*1000))
        cap.set(cv2.CAP_PROP_POS_FRAMES,idx);ok,image=cap.read();assert ok
        renderer.viewport_width=image.shape[1];renderer.viewport_height=image.shape[0]
        source,depth=source_render(meshes,K,renderer);overlay=image.copy();mask=depth>0
        overlay[mask]=(.5*overlay[mask]+.5*source[mask]).astype(np.uint8)
        renderer.viewport_width=640;renderer.viewport_height=360
        front=render_meshes(meshes,renderer,yaw=0,center=view_center,radius=view_radius)
        novel=render_meshes(meshes,renderer,yaw=-32,center=view_center,radius=view_radius)
        t=float(hands['timestamp_s'][k]);note=a.label
        p1=label(cv2.resize(image,(640,360)),f'Source video | frame {idx} | {t:.2f}s','Original recording; no generated video or texture')
        p2=label(cv2.resize(overlay,(640,360)),'Projected hand meshes + known asset',f'{note}; overlay exposes alignment errors')
        p3=label(front,'HaWoR hand surfaces + articulated triangle mesh','Left: cyan / right: blue / stand: green; model-inferred hidden fingers')
        p4=label(novel,'Novel view (-32 degrees)',f'{note}; hooks shown at nominal pose')
        panel=np.vstack([np.hstack([p1,p2]),np.hstack([p3,p4])])
        next_time=hands['timestamp_s'][chosen[chosen_position+1]] if chosen_position+1<len(chosen) else t+1/fps
        for _ in range(max(1,int(round((next_time-t)*fps)))):
            for packet in stream.encode(av.VideoFrame.from_ndarray(panel,format='bgr24')):output.mux(packet)
        if idx in snapshot_frames:
            cv2.imwrite(str(a.output/f'frame_{idx:06d}_review.jpg'),panel)
            cv2.imwrite(str(a.output/f'frame_{idx:06d}_mesh.png'),novel)
            scene=trimesh.Scene()
            for n,m in enumerate(meshes):scene.add_geometry(m,node_name=f'part_{n}')
            scene.export(a.output/f'frame_{idx:06d}.glb')
            gallery.append(cv2.resize(panel,(640,422)))
        if idx in snapshot_frames:
            view_parts=[]
            for side,name in enumerate(['left','right']):
                if hands['valid'][k,side]:view_parts.append({'vertices':np.round(hands['vertices_camera_m'][k,side],6).tolist(),'faces':hands[f'faces_{name}'].tolist(),'color':list(COLORS[side][:3])})
            for _,m in obj:view_parts.append({'vertices':np.round(m.vertices,6).tolist(),'faces':m.faces.tolist(),'color':[95,197,114]})
            viewer.append({'frame':idx,'time':t,'parts':view_parts})
        records.append({'frame_index':idx,'metrics':measure})
        if k%30==0:print(f'rendered {idx} / {int(allframes[-1])}',flush=True)
    for packet in stream.encode():output.mux(packet)
    output.close();cap.release();renderer.delete()
    if gallery:
        while len(gallery)%2:gallery.append(np.full_like(gallery[0],255))
        cv2.imwrite(str(a.output/'keyframe_review.jpg'),np.vstack([np.hstack(gallery[i:i+2]) for i in range(0,len(gallery),2)]))
    if viewer:
        template=(ROOT/'src/bench2dex2/surface_viewer.html').read_text()
        template=template.replace('Bench2Dex2 — observed hand/object surfaces','Bench2Dex2 — hand and object meshes')
        template=template.replace('双手与支架 · 可见表面重建','双手与支架 · HaWoR 手网格')
        template=template.replace('SAM2.1 分割 + MoGe-2 三维点图。','HaWoR 官方模型手网格 + 已有支架几何。')
        template=template.replace('这是单目可见表面，尚非完整 MANO 手模型；背面、遮挡部分与真实接触仍待恢复。尺度未校准。',
                                  '手指及遮挡表面由模型推断。当前为图像与几何约束下的拟合结果；物体基座静止、相机焦距为估计，真实接触尚未验证。')
        template=template.replace('每一时刻为独立相机空间，未进行多帧融合。','使用共享估计相机；支架托钩角度仅为名义姿态。')
        (a.output/'viewer.html').write_text(template.replace('__DATA__',json.dumps(viewer,separators=(',',':'))))
    report={'source_hands':str(a.hands.resolve()),'source_hands_sha256':hashlib.sha256(a.hands.read_bytes()).hexdigest(),
            'source_object':str(a.object.resolve()),'source_object_sha256':hashlib.sha256(a.object.read_bytes()).hexdigest(),
            'label':a.label,'frames':records,'coordinate_system':'OpenCV camera',
            'rendered_source_frame_indices':chosen_frames.tolist(),'keyframes':sorted(snapshot_frames),'output_fps':fps,
            'camera_mismatch_policy':mismatch,'camera_refits':camera_refits,'inspection_view_center':view_center.tolist(),'inspection_view_radius':view_radius,'inspection_reference_frame':int(allframes[view_reference]),'inspection_camera':'Fixed from middle source frame; no per-frame reframing',
            'projection_metric_observations':'Finite source keypoints inside image bounds, non-ambiguous identity; detector visibility remains unknown',
            'rendering':'Real triangle meshes, EGL rasterization; no generated images',
            'limitations':['Hand hidden geometry is inferred by the trained model.',
             'Projection disagreement is with a separate tracker, not annotated ground truth.',
             'Selected-joint distances are diagnostics under phase contact hypotheses, not measured contacts.',
             'Source main joint estimates retain manual tracking/static base assumptions; hooks nominal.'],
            **provenance(scene_config,dict(hands=a.hands,object_track=a.object,tracker=tracker_path,video=a.video,
                design=a.asset/'design.json',mechanism=a.asset/'mechanism.py'),__file__)}
    (a.output/'report.json').write_text(json.dumps(report,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);add_scene_args(p);p.add_argument('--hands',type=Path)
    p.add_argument('--object',type=Path);p.add_argument('--tracker',type=Path);p.add_argument('--annotations',type=Path)
    p.add_argument('--asset',type=Path);p.add_argument('--video',type=Path)
    p.add_argument('--output',type=Path);p.add_argument('--stride',type=int,default=1);p.add_argument('--fps',type=float)
    p.add_argument('--start-frame',type=int);p.add_argument('--end-frame',type=int)
    p.add_argument('--keyframes',help='Comma-separated source frame indices for PNG/GLB/viewer')
    p.add_argument('--uniform-keyframes',action='store_true');p.add_argument('--keyframe-count',type=int,default=7)
    p.add_argument('--camera-mismatch',choices=['error','refit'])
    p.add_argument('--label',default='Raw model estimate; contact not optimized');run(p.parse_args())
