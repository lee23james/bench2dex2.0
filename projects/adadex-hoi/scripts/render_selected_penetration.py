"""Render unchanged selected geometry with actual collision diagnostics."""
import os
os.environ.setdefault('PYOPENGL_PLATFORM','egl')
import sys,json,hashlib
from pathlib import Path
import av,cv2,numpy as np,pyrender,trimesh
from scipy.spatial.transform import Rotation
from audit_selected_hoi import ROOT,SNAP,load,object_parts,sample_surface
sys.path.insert(0,'/home/guagua/bench2dex2/src')
from bench2dex2.surface_reconstruction import look_at,label

OUT=ROOT/'runs/accepted_right_v1/penetration_review'
BLUE=[[83,194,237,255],[79,132,222,255]]
RED=[239,44,55,255];ORANGE=[250,172,28,255]

def view(meshes,renderer,yaw,center,radius,ghost=False):
    eye=center+Rotation.from_euler('y',yaw,degrees=True).apply([0,0,-radius*2.4])
    pose=look_at(eye,center)
    scene=pyrender.Scene(bg_color=[.96,.97,.98,1],ambient_light=[.5,.5,.5])
    for m in meshes:
        rendered=pyrender.Mesh.from_trimesh(m,smooth=False)
        for primitive in rendered.primitives:
            mat=primitive.material;mat.doubleSided=True;mat.metallicFactor=0.;mat.roughnessFactor=.85
            if ghost:mat.alphaMode='BLEND';mat.baseColorFactor=[1.,1.,1.,.2]
        scene.add(rendered)
    scene.add(pyrender.PerspectiveCamera(yfov=np.deg2rad(38),znear=.001,zfar=20),pose=pose)
    scene.add(pyrender.DirectionalLight(color=np.ones(3),intensity=1.1),pose=pose)
    color,_=renderer.render(scene,flags=pyrender.RenderFlags.SKIP_CULL_FACES)
    return cv2.cvtColor(color,cv2.COLOR_RGB2BGR),pose

def project(points,pose):
    p=(np.asarray(points)-pose[:3,3])@pose[:3,:3]
    focal=360/2/np.tan(np.deg2rad(38)/2)
    z=-p[:,2];uv=p[:,:2]/z[:,None]*[focal,-focal]+[320,180]
    good=(z>.001)&(uv[:,0]>=0)&(uv[:,0]<640)&(uv[:,1]>=0)&(uv[:,1]<360)
    return uv,good

def main():
    manifest,hands,track,design,fk,parts=load()
    z=np.load(OUT/'geometry_diagnostics.npz');report=json.loads((OUT/'report.json').read_text())
    ids=z['frame_indices'];np.testing.assert_array_equal(ids,hands['frame_indices'])
    pts=hands['vertices_camera_m'][15:225:15].reshape(-1,3)
    lo,hi=np.percentile(pts,[1,99],axis=0);center=(lo+hi)/2;radius=max(.14,float(np.max(hi-lo))*.75)
    topologies=[]
    for side in ['left','right']:
        m=trimesh.Trimesh(hands['vertices_camera_m'][0,0],hands['faces_'+side],process=False)
        topologies.append((m.faces.copy(),m.edges_unique.copy()))
    destination=OUT/'selected_penetration_review.mp4'
    video=av.open(str(destination),'w');s=video.add_stream('libx264',rate=10);s.width=1280;s.height=844;s.pix_fmt='yuv420p';s.thread_count=4;s.options={'crf':'17','preset':'fast'}
    renderer=pyrender.OffscreenRenderer(640,360)
    rows=report['records'];maxleft=report['summary']['left']['worst_source_frame'];maxright=report['summary']['right']['worst_source_frame']
    keyframes={80,100,136,148,200,240,300,324,maxleft,maxright};stills=[]
    source=av.open(str(SNAP/'selected_right.mp4'));sourceframes=source.decode(video=0)
    for k,f in enumerate(ids):
        original=next(sourceframes).to_ndarray(format='bgr24')[:422].copy()
        cv2.rectangle(original,(0,32),(639,61),(249,249,249),-1)
        cv2.putText(original,f'Source frame {f} | original 30fps | playback 1/3 speed',(18,48),cv2.FONT_HERSHEY_SIMPLEX,.43,(88,88,88),1,cv2.LINE_AA)
        obj=[m for _,m in object_parts(track,int(f),parts,fk,design)]
        hs=[];inside_points=[]
        for h,side in enumerate(['left','right']):
            vertices=hands['vertices_camera_m'][k,h];faces,edges=topologies[h]
            depth=z['depth_m'][k,h];centroid=depth[len(vertices)+len(edges):].reshape(-1,4)
            color=np.tile(BLUE[h],(len(faces),1));color[z['object_crossing_faces'][k,h]]=ORANGE
            color[centroid.max(1)>.001]=RED
            hs.append(trimesh.Trimesh(vertices,faces,face_colors=color,process=False))
            samples=sample_surface(vertices,faces,edges);inside_points.append(samples[depth>.001])
        row=rows[k];L=row['hands']['left'];R=row['hands']['right']
        measurement=f"Frame {f} | sampled depth L {L['sampled_max_component_depth_mm']:.1f} / R {R['sampled_max_component_depth_mm']:.1f} mm"
        front,_=view(obj+hs,renderer,28,center,radius)
        front=label(front,'Fixed 3D view | selected geometry unchanged',measurement)
        side,_=view(obj+hs,renderer,-65,center,radius)
        side=label(side,'Side view | red: samples inside >1 mm','Orange: triangles intersect/touch object | playback 1/3 speed')
        worst=int(np.argmax(z['depth_m'][k].max(1)))
        active=z['depth_m'][k,worst].max()>.001
        focus=z['deepest_point_camera_m'][k,worst] if active else np.concatenate([m.vertices for m in obj]).mean(0)
        xray,pose=view(obj+hs,renderer,155,focus,.06,ghost=True)
        for h,points in enumerate(inside_points):
            uv,good=project(points,pose)
            for xy in np.rint(uv[good]).astype(int):cv2.circle(xray,tuple(xy),2,(35,35,235),-1,cv2.LINE_AA)
            depth=z['depth_m'][k,h].max()*1000
            if depth>1:
                pair=np.stack([z['deepest_point_camera_m'][k,h],z['deepest_nearest_surface_camera_m'][k,h]])
                u,g=project(pair,pose)
                if g.all():
                    a,b=np.rint(u).astype(int)
                    cv2.line(xray,tuple(a),tuple(b),(180,30,180),2,cv2.LINE_AA)
                    cv2.circle(xray,tuple(a),5,(180,30,180),1,cv2.LINE_AA)
                    anchor=tuple(np.clip(a+[7,-6],[0,15],[550,350]))
                    cv2.putText(xray,f"{'L' if h==0 else 'R'} {depth:.1f}mm",anchor,cv2.FONT_HERSHEY_SIMPLEX,.45,(120,10,150),1,cv2.LINE_AA)
        xray=label(xray,'X-ray close-up | follows deepest flagged region',f"Red markers show through surfaces | Min gap L {L['minimum_surface_gap_mm']:.1f} / R {R['minimum_surface_gap_mm']:.1f} mm")
        image=np.vstack([np.hstack([original,front]),np.hstack([side,xray])])
        for packet in s.encode(av.VideoFrame.from_ndarray(image,format='bgr24')):video.mux(packet)
        if int(f) in keyframes:
            cv2.imwrite(str(OUT/f'frame_{int(f):06d}.jpg'),image)
            if int(f) in {maxleft,maxright}:stills.append(image)
            if int(f)==maxleft:cv2.imwrite(str(OUT/'worst_left_closeup.png'),xray)
            if int(f)==maxright:cv2.imwrite(str(OUT/'worst_right_closeup.png'),xray)
        if k%40==0:print('RENDER COLLISION',int(f),flush=True)
    for packet in s.encode():video.mux(packet)
    video.close();source.close()
    if stills:cv2.imwrite(str(OUT/'worst_frames.jpg'),np.vstack(stills))
    times=[]
    with av.open(str(destination)) as c:
        rate=c.streams.video[0].average_rate
        for frame in c.decode(video=0):
            assert (frame.width,frame.height)==(1280,844)
            times.append(float(frame.time))
    assert len(times)==245 and rate==10 and all(b>a for a,b in zip(times,times[1:]))
    assert all(hashlib.file_digest((SNAP/r['file']).open('rb'),'sha256').hexdigest()==r['sha256'] for r in manifest['files'])
    validation={'path':str(destination),'frames':len(times),'fps':str(rate),'duration_s':len(times)/float(rate),'playback_speed_relative_to_source':1/3,'all_frames_decoded':True,'frozen_files_verified_unchanged':len(manifest['files']),'geometry_refitted':False,'legend':'Red: dense hand samples >1mm inside closed object parts; orange: original triangles intersect/touch actual object surfaces; x-ray red markers intentionally show through surfaces.'}
    (OUT/'video_validation.json').write_text(json.dumps(validation,indent=2));print(json.dumps(validation,indent=2))

if __name__=='__main__':main()
