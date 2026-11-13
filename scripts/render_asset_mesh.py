"""Render the real v5 STL triangles using the existing articulated reference.

The mesh is the supplied known asset, not geometry newly reconstructed from RGB.
Unknown hook angles are substituted only in visualization with nominal zero.
No object reference or original asset file is modified.
"""
from __future__ import annotations
import os
os.environ.setdefault('PYOPENGL_PLATFORM','egl')
import argparse
import hashlib
import importlib.util
import json
import time
import xml.etree.ElementTree as ET
from pathlib import Path
import cv2
import numpy as np
import pyrender
import trimesh
from scipy.spatial.transform import Rotation

ROOT=Path(__file__).resolve().parents[1]


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def look_at(eye,target,up=(0,0,1)):
    eye=np.asarray(eye,float);target=np.asarray(target,float)
    back=eye-target;back/=np.linalg.norm(back)
    right=np.cross(up,back);right/=np.linalg.norm(right)
    up2=np.cross(back,right)
    T=np.eye(4);T[:3,:3]=np.stack([right,up2,back],axis=1);T[:3,3]=eye
    return T


def load_parts(asset):
    root=ET.parse(asset/'generated/phone_stand.xml').getroot()
    meshdefs={x.attrib['name']:asset/'generated/meshes'/x.attrib['file'] for x in root.findall('./asset/mesh')}
    parts=[]
    for body in root.findall('.//body'):
        for geom in body.findall('./geom'):
            if geom.attrib.get('type')!='mesh' or geom.attrib.get('group','0')=='3':continue
            path=meshdefs[geom.attrib['mesh']]
            mesh=trimesh.load(path,force='mesh',process=False)
            # Mesh data are local to the containing MJCF rigid body.
            if 'pos' in geom.attrib:mesh.apply_translation(np.fromstring(geom.attrib['pos'],sep=' '))
            rgba=np.fromstring(geom.attrib.get('rgba','.8 .8 .8 1'),sep=' ')
            if rgba[:3].mean()>.8:rgba[:3]=[.65,.78,.69]
            elif rgba[:3].mean()>.6:rgba[:3]=[.52,.59,.55]
            mesh.visual.face_colors=np.tile(np.rint(rgba*255).astype(np.uint8),(len(mesh.faces),1))
            parts.append({'body':body.attrib['name'],'name':geom.attrib['name'],'mesh':mesh,'rgba':rgba,'source':str(path),'sha256':sha(path)})
    return parts


def build_scene(parts,width,height):
    scene=pyrender.Scene(bg_color=[.97,.98,.985,1.],ambient_light=[.45,.45,.45])
    nodes=[]
    for item in parts:
        material=pyrender.MetallicRoughnessMaterial(baseColorFactor=item['rgba'],metallicFactor=.05,roughnessFactor=.65,doubleSided=True)
        mesh=pyrender.Mesh.from_trimesh(item['mesh'],material=material,smooth=False)
        nodes.append(scene.add(mesh,name=item['name']))
    table=trimesh.creation.box(extents=[.70,.60,.002]);table.apply_translation([.06,0,-.0015])
    table.visual.face_colors=[237,241,241,255]
    scene.add(pyrender.Mesh.from_trimesh(table,smooth=False))
    # Thin triangle cylinders form a centimetre reference grid on the tabletop.
    grid=[]
    for x in np.arange(-.10,.241,.02):
        c=trimesh.creation.cylinder(radius=.00010,height=.30,sections=6)
        c.apply_transform(trimesh.geometry.align_vectors([0,0,1],[0,1,0]));c.apply_translation([x,0,-.00035]);grid.append(c)
    for y in np.arange(-.14,.141,.02):
        c=trimesh.creation.cylinder(radius=.00010,height=.34,sections=6)
        c.apply_transform(trimesh.geometry.align_vectors([0,0,1],[1,0,0]));c.apply_translation([.07,y,-.00035]);grid.append(c)
    gm=trimesh.util.concatenate(grid);gm.visual.face_colors=[201,210,207,255]
    scene.add(pyrender.Mesh.from_trimesh(gm,smooth=False))
    camera=pyrender.OrthographicCamera(xmag=.19,ymag=.19*height/width,znear=.01,zfar=3)
    pose=look_at([.285,-.34,.245],[.065,0,.065])
    scene.add(camera,pose=pose)
    scene.add(pyrender.DirectionalLight(color=np.ones(3),intensity=2.2),pose=look_at([.1,-.3,.6],[.05,0,0]))
    scene.add(pyrender.DirectionalLight(color=np.array([.88,.94,1.]),intensity=1.0),pose=look_at([-.3,.2,.3],[.05,0,.05]))
    return scene,nodes,pose


def base_transform(pose):
    T=np.eye(4);T[:3,3]=pose[:3];T[:3,:3]=Rotation.from_quat(pose[3:7]).as_matrix();return T


def write_glb(parts,poses,path):
    s=trimesh.Scene()
    for p in parts:s.add_geometry(p['mesh'],node_name=p['name'],geom_name=p['name'],transform=poses[p['body']])
    s.export(path)


def run(args):
    start=time.time();out=args.output;out.mkdir(parents=True,exist_ok=True)
    track_hash=sha(args.track);z=np.load(args.track);q=z['object_joint_q_rad'];ts=z['timestamp_s']
    design=json.loads((args.asset/'design.json').read_text())
    spec=importlib.util.spec_from_file_location('stand_mechanism',args.asset/'mechanism.py');mechanism=importlib.util.module_from_spec(spec);spec.loader.exec_module(mechanism)
    pivot=np.array([design['parameters']['pivot_x'],0,design['dimensions_m']['lower_pivot_height']])
    parts=load_parts(args.asset)
    scene,nodes,camera_pose=build_scene(parts,args.width,args.height)
    renderer=pyrender.OffscreenRenderer(args.width,args.height)
    fps=1/float(np.median(np.diff(ts)))
    writer=cv2.VideoWriter(str(out/'asset_mesh_animation.mp4'),cv2.VideoWriter_fourcc(*'mp4v'),fps,(args.width,args.height))
    if not writer.isOpened():raise RuntimeError('Cannot open video writer')
    keyframes=[0,150,173,210,240,300,330,360,420,500,590]
    selected=[];depth_areas=[]
    hook_nominal_mask=~np.isfinite(q[:,2:])
    for i in range(len(q)):
        angles=np.rad2deg(q[i].copy());angles[2:]=np.nan_to_num(angles[2:],nan=0.)
        if not np.isfinite(angles[:2]).all():raise ValueError(f'Missing main-axis reference at frame {i}')
        transforms=mechanism.pose_transforms(design,pivot,*angles)
        B=base_transform(z['base_pose_world'][i])
        transforms={name:B@pose for name,pose in transforms.items()}
        for p,node in zip(parts,nodes):scene.set_pose(node,transforms[p['body']])
        rgb,depth=renderer.render(scene,flags=pyrender.RenderFlags.SHADOWS_DIRECTIONAL)
        bgr=cv2.cvtColor(rgb,cv2.COLOR_RGB2BGR)
        if i in keyframes:
            cv2.imwrite(str(out/f'asset_mesh_{i:04d}_clean.png'),bgr)
        state='point-assisted estimate' if bool(z['valid'][i]) else 'inferred / partial evidence'
        cv2.rectangle(bgr,(0,0),(args.width,85),(242,247,245),-1)
        cv2.putText(bgr,'KNOWN V5 TRIANGLE MESH  |  ARTICULATED REFERENCE REPLAY',(18,28),cv2.FONT_HERSHEY_SIMPLEX,.65,(45,70,55),1,cv2.LINE_AA)
        cv2.putText(bgr,f'Frame {i:03d}  {ts[i]:.2f}s   lower {angles[0]:.1f} deg   upper {angles[1]:.1f} deg   {state}',(18,54),cv2.FONT_HERSHEY_SIMPLEX,.50,(60,75,65),1,cv2.LINE_AA)
        cv2.putText(bgr,'Hooks: nominal 0 deg, NOT recovered from video',(18,76),cv2.FONT_HERSHEY_SIMPLEX,.50,(65,80,72),1,cv2.LINE_AA)
        cv2.rectangle(bgr,(0,args.height-34),(args.width,args.height),(242,247,245),-1)
        cv2.putText(bgr,'Asset geometry from photos/measurements; static base assumed; no contact dynamics. Grid: 2 cm.',(16,args.height-12),cv2.FONT_HERSHEY_SIMPLEX,.46,(65,80,72),1,cv2.LINE_AA)
        writer.write(bgr)
        if i in keyframes:
            cv2.imwrite(str(out/f'asset_mesh_{i:04d}.png'),bgr);selected.append(bgr)
        if i==330:
            write_glb(parts,transforms,out/'asset_frame_0330.glb')
            np.savez_compressed(out/'asset_frame_0330_transforms.npz',body_names=np.asarray(mechanism.BODY_NAMES),body_T_world=np.asarray([transforms[k] for k in mechanism.BODY_NAMES]),q_reference_rad=q[i],q_render_rad=np.deg2rad(angles),camera_pose_world=camera_pose)
        if i%100==0:print(f'rendered {i+1}/{len(q)}',flush=True)
    writer.release();renderer.delete()
    thumb_w=args.width//2;thumb_h=args.height//2;cols=3;rows=(len(selected)+cols-1)//cols
    sheet=np.full((rows*thumb_h,cols*thumb_w,3),245,np.uint8)
    for i,im in enumerate(selected):sheet[i//cols*thumb_h:(i//cols+1)*thumb_h,i%cols*thumb_w:(i%cols+1)*thumb_w]=cv2.resize(im,(thumb_w,thumb_h))
    cv2.imwrite(str(out/'contact_sheet.jpg'),sheet)
    assert sha(args.track)==track_hash,'Input trajectory must remain untouched'
    report={'method':'Existing v5 visual STL triangles transformed by original mechanism.py FK and reference main joints; pyrender EGL rendering','geometry_source':'known pre-existing asset, not newly reconstructed geometry','source_track':str(args.track),'source_track_sha256':track_hash,'source_design_sha256':sha(args.asset/'design.json'),'source_mechanism_sha256':sha(args.asset/'mechanism.py'),'source_mjcf_sha256':sha(args.asset/'generated/phone_stand.xml'),'code_sha256':sha(__file__),'frames':len(q),'fps':fps,'resolution':[args.width,args.height],'body_names':list(mechanism.BODY_NAMES),'visual_mesh_parts':len(parts),'triangle_count':sum(len(p['mesh'].faces) for p in parts),'vertex_count_before_welding':sum(len(p['mesh'].vertices) for p in parts),'collision_only_group3_meshes_excluded':True,'hook_nominal_angle_deg':0,'frames_with_nominal_hooks':hook_nominal_mask.any(1).sum().item(),'source_reference_modified':False,'base':'uses original base_pose_world (identity/static-base assumption in current reference)','materials':'source grey material categories retained; pale neutral surfaces tinted green for readability','elapsed_s':time.time()-start,'mesh_sources':[{'body':p['body'],'name':p['name'],'path':p['source'],'sha256':p['sha256'],'triangles':len(p['mesh'].faces)} for p in parts],'limitations':['This is kinematic rendering of a known asset; not a physical rollout.','The two hook rotations remain unknown in the source trajectory; nominal 0 deg shown only for visualization.','Base and camera calibration assumptions remain those of the supplied reference.','Artifact is not evidence of robot executability.']}
    (out/'report.json').write_text(json.dumps(report,indent=2));print(json.dumps({k:v for k,v in report.items() if k!='mesh_sources'},indent=2))

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--asset',type=Path,default=ROOT/'assets/phone_stand_v5')
    p.add_argument('--track',type=Path,default=ROOT/'runs/20261112_temporal_identity/object_track.npz')
    p.add_argument('--output',type=Path,default=ROOT/'runs/reconstruction_components/asset_mesh')
    p.add_argument('--width',type=int,default=960)
    p.add_argument('--height',type=int,default=720)
    run(p.parse_args())
