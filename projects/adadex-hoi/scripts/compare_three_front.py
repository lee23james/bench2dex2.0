"""Same-world, strictly frontal three-method HOI penetration comparison."""
import os
os.environ.setdefault('PYOPENGL_PLATFORM','egl')
os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
import argparse,json,hashlib,time
from pathlib import Path
import numpy as np
import trimesh
from audit_selected_hoi import ROOT,OLD,SNAP,load,audit,sample_surface,sha,object_parts

OUT=ROOT/'runs/three_front_comparison'
VARIANTS=[
    ('01_native', '原生 HaWoR / MANO', OLD/'runs/articulated_temporal_reprocess/hawor/upstream_meshes_camera.npz',OLD/'runs/hoi_method_comparison/individual_videos/01_native_hawor_mano.mp4'),
    ('02_current_fitted', '当前拟合版', OLD/'runs/phone_stand_task_v1/snapshot/hands.npz',OLD/'runs/hoi_method_comparison/individual_videos/02_current_fitted.mp4'),
    ('03_selected_frozen', '刚冻结版 · WiLoR / Dyn', SNAP/'hands.npz',SNAP/'selected_right.mp4')]

def prepare():
    OUT.mkdir(parents=True,exist_ok=True)
    _,ref,track,_,_,_=load()
    export=json.loads((OLD/'runs/hoi_method_comparison/individual_videos/manifest.json').read_text())
    assert sha(SNAP/'object_track.npz')==sha(OLD/'runs/phone_stand_task_v1/snapshot/object_track.npz')
    sources=[]
    for key,label,path,video in VARIANTS:
        z=np.load(path);np.testing.assert_array_equal(z['frame_indices'],ref['frame_indices'])
        if key!='03_selected_frozen':assert sha(video)==export['videos'][video.name]['sha256']
        sources.append({'id':key,'label':label,'hands':str(path),'hands_sha256':sha(path),'requested_video':str(video),'requested_video_sha256':sha(video)})
    result={'methods':sources,'source_frames':ref['frame_indices'].tolist(),'object_track':str(SNAP/'object_track.npz'),'object_track_sha256':sha(SNAP/'object_track.npz'),'selected_snapshot_sha256':sha(SNAP/'manifest.json'),'geometry_changed':False,'object_shared_by_all_three':True}
    (OUT/'inputs.json').write_text(json.dumps(result,ensure_ascii=False,indent=2))
    return result

def run_audits():
    identity=prepare();summaries={}
    for key,label,path,_ in VARIANTS:
        dest=OUT/'audits'/key
        audit(dest,324,path,label)
        r=json.loads((dest/'report.json').read_text())
        summaries[key]={'label':label,'summary':r['summary'],
            'frames_any_hand_gt_1mm':sum(any(x['hands'][s]['sampled_max_component_depth_mm']>1 for s in ['left','right']) for x in r['records']),
            'frames_any_hand_gt_3mm':sum(any(x['hands'][s]['sampled_max_component_depth_mm']>3 for s in ['left','right']) for x in r['records']),
            'left_right_surface_intersection_frames':r['left_right_surface_intersection_frames']}
    (OUT/'comparison_metrics.json').write_text(json.dumps(summaries,ensure_ascii=False,indent=2))
    print(json.dumps(summaries,ensure_ascii=False,indent=2),flush=True)

def render():
    import av,cv2,pyrender
    from PIL import Image,ImageDraw,ImageFont
    from bench2dex2.surface_reconstruction import look_at
    t0=time.time();identity=json.loads((OUT/'inputs.json').read_text())
    manifest,_,track,design,fk,parts=load();ids=np.arange(80,325)
    methods=[]
    fontpath='/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc'
    ftitle=ImageFont.truetype(fontpath,26);fnote=ImageFont.truetype(fontpath,18)
    full_center=np.array([.07,0,.075]);full_width=.54
    zoom_center=np.array([.07,0,.075]);zoom_width=.26
    width,height=640,468
    # The viewer is along world +X, horizontal, with +Z up. No yaw or pitch.
    pose=look_at(full_center+np.array([.8,0,0]),full_center,up=np.array([0.,0.,1.]))
    np.testing.assert_allclose(pose[:3,2],[1,0,0],atol=1e-12)
    np.testing.assert_allclose(pose[:3,1],[0,0,1],atol=1e-12)
    np.testing.assert_allclose(pose[:3,0],[0,1,0],atol=1e-12)
    for src,(key,label,path,_) in zip(identity['methods'],VARIANTS):
        assert src['hands_sha256']==sha(path)
        h=dict(np.load(path));r=json.loads((OUT/'audits'/key/'report.json').read_text());z=np.load(OUT/'audits'/key/'geometry_diagnostics.npz')
        assert r['source_hand_sha256']==sha(path)
        np.testing.assert_array_equal(h['frame_indices'],ids);np.testing.assert_array_equal(z['frame_indices'],ids)
        W=np.linalg.inv(track['camera_T_world'][ids]);world=np.einsum('khvc,kdc->khvd',h['vertices_camera_m'],W[:,:3,:3])+W[:,None,None,:3,3]
        topology=[]
        for side in ['left','right']:
            m=trimesh.Trimesh(h['vertices_camera_m'][0,0],h['faces_'+side],process=False);topology.append((m.faces.copy(),m.edges_unique.copy()))
        methods.append((key,label,h,world,r,z,topology))
    renderer=pyrender.OffscreenRenderer(width,height)
    BLUE=[[83,194,237,255],[79,132,222,255]]
    def header(image,title,note):
        top=Image.new('RGB',(640,72),(249,249,249));draw=ImageDraw.Draw(top);draw.text((14,3),title,font=ftitle,fill=(35,35,35));draw.text((14,42),note,font=fnote,fill=(80,80,80))
        return np.vstack([np.asarray(top)[:,:,::-1].copy(),image])
    def project(p,center,extent):
        xy=np.column_stack([(p[:,1]-center[1])/extent*width+width/2,-(p[:,2]-center[2])/(extent*height/width)*height+height/2])
        keep=(xy[:,0]>=0)&(xy[:,0]<width)&(xy[:,1]>=0)&(xy[:,1]<height)
        return xy,keep
    def scene_view(objects,hands,center,extent,ghost=False):
        scene=pyrender.Scene(bg_color=[.965,.975,.98,1],ambient_light=[.52,.52,.52])
        for m in objects+hands:
            pm=pyrender.Mesh.from_trimesh(m,smooth=False)
            for primitive in pm.primitives:
                mat=primitive.material;mat.doubleSided=True;mat.metallicFactor=0.;mat.roughnessFactor=.85
                if ghost:mat.alphaMode='BLEND';mat.baseColorFactor=[1.,1.,1.,.22]
            scene.add(pm)
        camera_pose=pose.copy();camera_pose[:3,3]=center+[.8,0,0]
        scene.add(pyrender.OrthographicCamera(xmag=extent/2,ymag=extent*height/width/2,znear=.001,zfar=5),pose=camera_pose)
        light=camera_pose.copy();light[:3,3]+=[0,-.2,.4]
        scene.add(pyrender.DirectionalLight(color=np.ones(3),intensity=1.1),pose=light)
        rgb,_=renderer.render(scene,flags=pyrender.RenderFlags.SKIP_CULL_FACES)
        image=cv2.cvtColor(rgb,cv2.COLOR_RGB2BGR)
        # Original assumed table plane is a reference line, never an occluder.
        line,_=project(np.array([[0,-.5,0],[0,.5,0]]),center,extent)
        yy=int(round(line[0,1]))
        if 0<=yy<height:cv2.line(image,(0,yy),(639,yy),(181,185,189),1,cv2.LINE_AA)
        return image
    class Writer:
        def __init__(self,path,w,h,fps):
            self.path=path;self.c=av.open(str(path),'w',options={'movflags':'+faststart'});self.s=self.c.add_stream('libx264',rate=fps);self.s.width=w;self.s.height=h;self.s.pix_fmt='yuv420p';self.s.thread_count=2;self.s.options={'crf':'17','preset':'fast'}
        def add(self,image):
            for packet in self.s.encode(av.VideoFrame.from_ndarray(image,format='bgr24')):self.c.mux(packet)
        def close(self):
            for packet in self.s.encode():self.c.mux(packet)
            self.c.close()
    videos=OUT/'videos';videos.mkdir(exist_ok=True)
    compare=Writer(videos/'three_versions_front_penetration_slow.mp4',1920,1080,10)
    normal=Writer(videos/'three_versions_front_penetration_30fps.mp4',1920,1080,30)
    single=[Writer(videos/(key+'_front.mp4'),1280,540,10) for key,_,_,_ in VARIANTS]
    keyframes={80,100,136,148,200,240,300,324}
    for method in methods:
        for s in ['left','right']:keyframes.add(method[4]['summary'][s]['worst_source_frame'])
    for k,f in enumerate(ids):
        W=np.linalg.inv(track['camera_T_world'][f]);objects=[m for _,m in object_parts(track,int(f),parts,fk,design)]
        for m in objects:m.apply_transform(W)
        upper=[];lower=[]
        for i,(key,label,h,world,r,z,topology) in enumerate(methods):
            hs=[];ghosts=[];inside=[]
            for side in range(2):
                v=world[k,side];faces,edges=topology[side];color=np.tile(BLUE[side],(len(faces),1));hs.append(trimesh.Trimesh(v,faces,face_colors=color.copy(),process=False))
                color[z['object_crossing_faces'][k,side]]=[250,172,28,255]
                ghosts.append(trimesh.Trimesh(v,faces,face_colors=color,process=False))
                samples=sample_surface(v,faces,edges);inside.append(samples[z['depth_m'][k,side]>.001])
            row=r['records'][k];L=row['hands']['left'];R=row['hands']['right']
            a=scene_view(objects,hs,full_center,full_width)
            a=header(a,label,f'正面水平视角 | 源帧 {f} | 原时间 {(f-80)/30:.2f}s')
            b=scene_view(objects,ghosts,zoom_center,zoom_width,ghost=True)
            for side,points in enumerate(inside):
                xy,keep=project(points,zoom_center,zoom_width)
                for p in np.rint(xy[keep]).astype(int):cv2.circle(b,tuple(p),2,(35,35,235),-1,cv2.LINE_AA)
                if z['depth_m'][k,side].max()>.001:
                    pp=np.stack([z['deepest_point_camera_m'][k,side],z['deepest_nearest_surface_camera_m'][k,side]])
                    pp=pp@W[:3,:3].T+W[:3,3];xy,keep=project(pp,zoom_center,zoom_width)
                    if keep.all():
                        p,q=np.rint(xy).astype(int);cv2.line(b,tuple(p),tuple(q),(180,30,180),2,cv2.LINE_AA)
            b=header(b,f"正面放大 | 穿入 左 {L['sampled_max_component_depth_mm']:.1f} / 右 {R['sampled_max_component_depth_mm']:.1f} mm",'透视红点 >1mm；橙面 相交/接触；灰线 估计桌面')
            upper.append(a);lower.append(b);single[i].add(np.hstack([a,b]))
        image=np.vstack([np.hstack(upper),np.hstack(lower)])
        compare.add(image);normal.add(image)
        if int(f) in keyframes:cv2.imwrite(str(OUT/f'front_{int(f):06d}.jpg'),image)
        if k%30==0:print('FRONT RENDER',int(f),flush=True)
    for writer in [compare,normal,*single]:writer.close()
    checks={}
    for writer in [compare,normal,*single]:
        times=[];sizes=set()
        with av.open(str(writer.path)) as c:
            fps=float(c.streams.video[0].average_rate)
            for frame in c.decode(video=0):times.append(float(frame.time));sizes.add((frame.width,frame.height))
        assert len(times)==245 and all(b>a for a,b in zip(times,times[1:]))
        expected_size=(1920,1080) if writer in [compare,normal] else (1280,540)
        assert sizes=={expected_size} and fps==(30 if writer is normal else 10)
        checks[writer.path.name]={'path':str(writer.path),'frames':len(times),'fps':fps,'duration_s':len(times)/fps,'size':list(expected_size),'all_frames_decoded':True,'sha256':sha(writer.path)}
    for r in identity['methods']:assert r['hands_sha256']==sha(r['hands'])
    assert all(sha(SNAP/r['file'])==r['sha256'] for r in manifest['files'])
    config={'view':'strict frontal along world +X toward -X; world +Z is screen up, +Y screen right; orthographic; no yaw/pitch; shared fixed camera and crop for all versions and frames','camera_pose_world':pose.tolist(),'full_center_world_m':full_center.tolist(),'full_width_m':full_width,'closeup_center_world_m':zoom_center.tolist(),'closeup_width_m':zoom_width,'frame_ids':ids.tolist(),'main_frame_size':[1920,1080],'legend':'Top: unchanged geometry. Bottom: identical frontal close-up with ghosted surfaces; red sample inside >1mm, orange intersecting/touching triangles. Grey line is original estimated table.','geometry_refitted':False,'hand_data_hashes_unchanged':True,'selected_snapshot_files_verified':len(manifest['files']),'videos':checks,'elapsed_s':time.time()-t0}
    (OUT/'validation.json').write_text(json.dumps(config,ensure_ascii=False,indent=2));print(json.dumps(config,ensure_ascii=False,indent=2),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--stage',choices=['audit','render','all'],default='all');a=p.parse_args()
    if a.stage in ['audit','all']:run_audits()
    if a.stage in ['render','all']:render()
