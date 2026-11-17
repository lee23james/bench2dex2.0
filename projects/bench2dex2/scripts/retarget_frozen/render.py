"""Matched human/robot frozen-HOI video, using official IK qpos verbatim."""
import os
os.environ.setdefault('PYOPENGL_PLATFORM','egl')
from run import *
import av,cv2,pyrender
from bench2dex2.surface_reconstruction import render_meshes
from compare_hoi_methods import title,Video

def main():
    report=json.loads((OUT/'retarget_validation.json').read_text())
    renderer=pyrender.OffscreenRenderer(640,360)
    center=np.array([-.018,-.013,.3]);radius=.185
    videos={}
    for mode,label in [('moge3','Frozen MoGe-3'),('astra','Frozen Astra + Blender')]:
        h,objects,paths=source(mode);before={str(p):sha(p) for p in paths}
        ids=h['frame_indices'];folder=OUT/mode/'sharpa/bimanual/phone_stand/0'
        model=mujoco.MjModel.from_xml_path(str(folder/'scene_ik.xml'));data=mujoco.MjData(model)
        qpos=np.load(folder/'trajectory_kinematic.npz')['qpos']
        geoms=[g for g in range(model.ngeom) if model.geom_type[g]==mujoco.mjtGeom.mjGEOM_MESH and model.geom_group[g]==1]
        local=[]
        for g in geoms:
            mid=model.geom_dataid[g];v=model.mesh_vertadr[mid];nv=model.mesh_vertnum[mid];f=model.mesh_faceadr[mid];nf=model.mesh_facenum[mid]
            m=trimesh.Trimesh(model.mesh_vert[v:v+nv].copy(),model.mesh_face[f:f+nf].copy(),process=False)
            b=int(model.geom_bodyid[g]);side=model.body(b).name
            while b and not side.startswith(('left','right')):
                b=int(model.body_parentid[b]);side=model.body(b).name
            c=[105,165,192,255] if side.startswith('left') else [100,127,176,255]
            m.visual=trimesh.visual.ColorVisuals(m,vertex_colors=np.tile(c,(len(m.vertices),1)))
            local.append(m)
        video=OUT/f'{mode}_human_to_sharpa.mp4';writer=Video(video,1280,422)
        for k,f in enumerate(ids):
            data.qpos[:]=qpos[k];mujoco.mj_forward(model,data)
            robot=[]
            for g,m in zip(geoms,local):
                T=np.eye(4);T[:3,:3]=data.geom_xmat[g].reshape(3,3);T[:3,3]=data.geom_xpos[g]
                clone=m.copy();clone.apply_transform(T);robot.append(clone)
            human=[]
            for s,side in enumerate(['left','right']):
                m=trimesh.Trimesh(h['vertices_camera_m'][k,s],h[f'faces_{side}'],process=False)
                m.visual.vertex_colors=[83,194,237,255] if s==0 else [79,132,222,255];human.append(m)
            obj=trimesh.util.concatenate([m for n,m in objects[k]])
            obj.visual=trimesh.visual.ColorVisuals(obj,vertex_colors=np.tile([95,197,114,255],(len(obj.vertices),1)))
            ref=render_meshes(human+[obj],renderer,yaw=-32,center=center,radius=radius)
            result=render_meshes(robot+[obj],renderer,yaw=-32,center=center,radius=radius)
            error=report['branches'][mode]['tip_error_mm_median_p95_by_hand'][0]
            image=np.hstack([title(ref,label+f'  |  human  |  frame {f}','Frozen human and object reconstruction'),
                             title(result,'Do As I Do  |  Sharpa bimanual IK','Kinematic replay  |  frozen articulated object')])
            writer.add(image)
            if f in [80,150,170,240,324]:cv2.imwrite(str(OUT/f'{mode}_{f}.jpg'),image)
            if k%60==0:print(mode,'render',f,flush=True)
        writer.close()
        with av.open(str(video)) as file:
            stream=file.streams.video[0];pts=[fr.pts for fr in file.decode(video=0)]
            assert len(pts)==245 and np.all(np.diff(pts)>0) and stream.average_rate==30
            videos[mode]=dict(path=str(video),frames=245,fps=30,size=[stream.width,stream.height],sha256=sha(video))
        assert all(sha(p)==v for p,v in before.items())
    renderer.delete()
    save(OUT/'video_validation.json',videos)
if __name__=='__main__':main()
