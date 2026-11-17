"""Visible-surface meshes from recorded SAM2 masks and MoGe camera point maps.

These are open 2.5D surfaces, not complete MANO meshes. No hidden geometry is
invented and no per-hand depth translation is applied. Each frame keeps its own
MoGe camera and learned, uncalibrated scale.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import os
from pathlib import Path
os.environ.setdefault('PYOPENGL_PLATFORM', 'egl')
import av
import cv2
import numpy as np
import pyrender
import trimesh
from scipy.spatial.transform import Rotation

COLORS = [(83, 194, 237, 255), (79, 132, 222, 255), (87, 200, 114, 255)]
NAMES = ['left_hand_visible', 'right_hand_visible', 'stand_visible']


def surface_mesh(points, mask, rgb=None, color=(100, 200, 230, 255), stride=2):
    """Adjacent pixel triangles only; reject gaps, depth jumps and label edges."""
    # One pixel erosion avoids borrowing foreground/background depth at edges.
    valid = cv2.erode(mask.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
    valid &= np.isfinite(points).all(-1) & (points[..., 2] > 0)
    p = points[::stride, ::stride]
    v = valid[::stride, ::stride]
    h, w = v.shape
    ids = np.arange(h*w).reshape(h, w)
    a, b, c, d = ids[:-1, :-1], ids[:-1, 1:], ids[1:, :-1], ids[1:, 1:]
    # Winding points towards the source camera in OpenCV axes.
    faces = np.concatenate([np.stack([a,c,b], -1).reshape(-1,3),
                            np.stack([b,c,d], -1).reshape(-1,3)])
    faces = faces[v.ravel()[faces].all(-1)]
    flat = p.reshape(-1,3)
    if not len(faces):
        return None
    tri = flat[faces]
    edge = np.stack([tri[:,1]-tri[:,0], tri[:,2]-tri[:,1], tri[:,0]-tri[:,2]], 1)
    max_edge = np.linalg.norm(edge, axis=-1).max(-1)
    # At low pixel spacing, large edges indicate a silhouette/depth discontinuity.
    keep = max_edge < np.maximum(.008, .025*np.median(tri[...,2], axis=1))
    faces = faces[keep]
    if not len(faces):
        return None
    used, inverse = np.unique(faces, return_inverse=True)
    colors = np.tile(color, (len(used),1)).astype(np.uint8)
    if rgb is not None:
        colors[:,:3] = rgb[::stride,::stride].reshape(-1,3)[used]
    return trimesh.Trimesh(vertices=flat[used], faces=inverse.reshape(-1,3),
                           vertex_colors=colors, process=False)


def look_at(eye, target, up=np.array([0.,-1.,0.])):
    z = np.asarray(eye)-target
    z /= np.linalg.norm(z)
    x = np.cross(up,z); x /= np.linalg.norm(x)
    y = np.cross(z,x)
    out = np.eye(4); out[:3,:3] = np.stack([x,y,z],1); out[:3,3] = eye
    return out


def render_meshes(meshes, renderer, yaw=0., center=None, radius=None):
    pts = np.concatenate([m.vertices for m in meshes if m is not None])
    if center is None:
        lo,hi = np.percentile(pts,[1,99],axis=0)
        center=(lo+hi)/2
    if radius is None:
        lo,hi = np.percentile(pts,[1,99],axis=0)
        radius=max(.08,float(np.max(hi-lo)))
    eye = center + Rotation.from_euler('y',yaw,degrees=True).apply([0,0,-radius*2.4])
    pose = look_at(eye,center)
    scene = pyrender.Scene(bg_color=[.96,.97,.98,1], ambient_light=[.4,.4,.4])
    for mesh in meshes:
        if mesh is not None:
            rendered=pyrender.Mesh.from_trimesh(mesh,smooth=True)
            for primitive in rendered.primitives:
                primitive.material.doubleSided=True
                primitive.material.metallicFactor=0.
                primitive.material.roughnessFactor=.85
            scene.add(rendered)
    scene.add(pyrender.PerspectiveCamera(yfov=np.deg2rad(38),znear=.001,zfar=20),pose=pose)
    scene.add(pyrender.DirectionalLight(color=np.ones(3),intensity=1.1),pose=pose)
    color,_=renderer.render(scene,flags=pyrender.RenderFlags.SKIP_CULL_FACES)
    return cv2.cvtColor(color,cv2.COLOR_RGB2BGR)


def label(img,title,subtitle=''):
    out=np.full((img.shape[0]+62,img.shape[1],3),249,np.uint8)
    out[62:]=img
    cv2.putText(out,title,(18,25),cv2.FONT_HERSHEY_SIMPLEX,.65,(36,36,36),1,cv2.LINE_AA)
    cv2.putText(out,subtitle,(18,48),cv2.FONT_HERSHEY_SIMPLEX,.43,(88,88,88),1,cv2.LINE_AA)
    return out


def segmented_image(rgb,masks):
    out=rgb.copy()
    for j,mask in enumerate(masks):
        out[mask]=(out[mask]*.5+np.array(COLORS[j][:3])*.5).astype(np.uint8)
        contours,_=cv2.findContours(mask.astype(np.uint8),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(out,contours,-1,COLORS[j][:3],1,cv2.LINE_AA)
    return cv2.cvtColor(out,cv2.COLOR_RGB2BGR)


def depth_image(depth,masks):
    union=masks.any(0)
    valid=union&np.isfinite(depth)
    out=np.full((*depth.shape,3),245,np.uint8)
    if valid.any():
        lo,hi=np.percentile(depth[valid],[2,98])
        values=np.clip((depth-lo)/max(hi-lo,1e-6),0,1)
        colored=cv2.applyColorMap((np.nan_to_num(values)*255).astype(np.uint8),cv2.COLORMAP_TURBO)
        out[valid]=colored[valid]
    return out


def run(args):
    args.output.mkdir(parents=True,exist_ok=True)
    seg=np.load(args.masks)
    renderer=pyrender.OffscreenRenderer(640,360)
    records=[];panels=[];viewer=[]
    output=av.open(str(args.output/'surface_sequence.mp4'),'w')
    stream=output.add_stream('libx264',rate=30);stream.width=1280;stream.height=844
    stream.pix_fmt='yuv420p';stream.options={'crf':'20','preset':'fast'}
    for k,idx in enumerate(seg['frame_indices']):
        path=args.depth/f'frame_{idx:06d}.npz'
        if not path.exists():continue
        d=np.load(path);masks=seg['masks'][k]
        meshes=[surface_mesh(d['points_camera_m'],m,color=c,stride=args.stride)
                for m,c in zip(masks,COLORS)]
        if not any(m is not None for m in meshes):continue
        scene=trimesh.Scene()
        textured=trimesh.Scene()
        parts=[]
        for name,mesh,mask,color in zip(NAMES,meshes,masks,COLORS):
            if mesh is None:continue
            scene.add_geometry(mesh,node_name=name)
            textured.add_geometry(surface_mesh(d['points_camera_m'],mask,rgb=d['rgb'],stride=args.stride),node_name=name)
            parts.append({'name':name,'vertices':len(mesh.vertices),'faces':len(mesh.faces),
                          'watertight':bool(mesh.is_watertight)})
        # Export uses native OpenCV camera coordinates, recorded explicitly below.
        scene.export(args.output/f'frame_{idx:06d}_semantic.glb')
        textured.export(args.output/f'frame_{idx:06d}_rgb.glb')
        front=render_meshes(meshes,renderer)
        angled=render_meshes(meshes,renderer,yaw=25)
        ts=float(seg['timestamp_s'][k])
        a=label(cv2.resize(segmented_image(d['rgb'],masks),(640,360)),
                f'RGB + SAM2.1 masks | {ts:.2f}s', 'Left: cyan / right: blue / stand: green; prompt-conditioned estimates')
        b=label(cv2.resize(depth_image(d['depth_m'],masks),(640,360)),
                'MoGe-2 depth on segmented surfaces','Official model inference; learned scale remains uncalibrated')
        c=label(front,'Triangulated visible hand + object surfaces','Same camera point map; no independent hand depth shift')
        e=label(angled,'View rotated 25 degrees','Open surfaces: hidden sides and occluded fingers are not reconstructed')
        panel=np.vstack([np.hstack([a,b]),np.hstack([c,e])])
        cv2.imwrite(str(args.output/f'frame_{idx:06d}_review.jpg'),panel)
        if 150<=idx<=450:
            # True sampled timestamps; each shown until next sample, no fake interpolation.
            nextidx=int(seg['frame_indices'][k+1]) if k+1<len(seg['frame_indices']) else idx+15
            for _ in range(max(1,nextidx-int(idx))):
                for packet in stream.encode(av.VideoFrame.from_ndarray(panel,format='bgr24')):output.mux(packet)
        if int(idx) in [173,210,270,330,390,450]:panels.append(cv2.resize(panel,(640,422)))
        if int(idx) in [150,173,210,270,330,390,450,500]:
            sparse=[surface_mesh(d['points_camera_m'],m,color=c,stride=4) for m,c in zip(masks,COLORS)]
            viewer.append({'frame':int(idx),'time':ts,'parts':[
                {'vertices':np.round(m.vertices,5).tolist(),'faces':m.faces.tolist(),'color':list(c[:3])}
                for m,c in zip(sparse,COLORS) if m is not None]})
        records.append({'frame_index':int(idx),'timestamp_s':ts,'parts':parts})
        print(f'frame {idx}: '+str([(p['name'],p['faces']) for p in parts]),flush=True)
    for packet in stream.encode():output.mux(packet)
    output.close();renderer.delete()
    if panels:
        while len(panels)%2:panels.append(np.full_like(panels[0],255))
        cv2.imwrite(str(args.output/'keyframe_review.jpg'),np.vstack([np.hstack(panels[i:i+2]) for i in range(0,len(panels),2)]))
    template=Path(__file__).with_name('surface_viewer.html').read_text()
    (args.output/'viewer.html').write_text(template.replace('__DATA__',json.dumps(viewer,separators=(',',':'))))
    report={'schema':'bench2dex2.visible_surfaces.v1','method':'SAM2.1 masks + MoGe2 neighboring pixel triangulation',
            'coordinates':'OpenCV camera: X right, Y down, Z forward; independent frame cameras',
            'scale':'learned metric prediction, not physically calibrated',
            'complete_mano_mesh':False,'hidden_surface_completion':False,'contact_optimization':False,
            'source_masks':str(args.masks.resolve()),'masks_sha256':hashlib.sha256(args.masks.read_bytes()).hexdigest(),
            'source_depth':str(args.depth.resolve()),'stride_pixels':args.stride,
            'boundary_erosion_pixels':1,'edge_threshold_m':'max(0.008, 0.025*median triangle camera Z)',
            'rendering':'EGL pyrender; semantic colors and actual surface geometry; no image generation',
            'sequence':'Sampled frames held until next sampled timestamp; no interpolated geometry',
            'frames':records,'limitations':['Visible surface geometry only; holes and open backs are expected.',
            'Mask errors and monocular depth errors affect the mesh.','No temporal camera or scale stabilization.',
            'Touching pixels do not establish physically valid 3D contact.']}
    (args.output/'report.json').write_text(json.dumps(report,indent=2))


def main():
    p=argparse.ArgumentParser();p.add_argument('--masks',type=Path,required=True)
    p.add_argument('--depth',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--stride',type=int,default=2);run(p.parse_args())

if __name__=='__main__':main()
