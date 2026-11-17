"""AdaDex Appendix B Eqs 10-13 (3 ray-translation steps, 0.1 m cap).
This RGB adaptation uses monocular MoGe-2 depths, never sensor ground truth.
No finger rotation, root orientation or hand scale is optimized here.
"""
import os
os.environ.setdefault('PYOPENGL_PLATFORM','egl')
os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
import sys,json,argparse
from pathlib import Path
import numpy as np,cv2,pyrender,trimesh
from scipy.spatial.transform import Rotation
ROOT=Path(__file__).resolve().parents[1];OLD=Path('/home/guagua/bench2dex2')
COLORS=[[83,194,237,255],[79,132,222,255]]
DEPTH_MODE='moge2'
DEPTH_SCALES={}

def render(meshes,K,renderer):
    scene=pyrender.Scene(bg_color=[1.,1.,1.,1.],ambient_light=[.5,.5,.5])
    for mesh in meshes:
        m=pyrender.Mesh.from_trimesh(mesh,smooth=True)
        for p in m.primitives:p.material.doubleSided=True;p.material.metallicFactor=0.
        scene.add(m)
    pose=np.diag([1.,-1.,-1.,1.])
    scene.add(pyrender.IntrinsicsCamera(K[0,0],K[1,1],K[0,2],K[1,2],znear=.001,zfar=20),pose=pose)
    scene.add(pyrender.DirectionalLight(color=np.ones(3),intensity=1.),pose=pose)
    rgb,depth=renderer.render(scene,flags=pyrender.RenderFlags.SKIP_CULL_FACES)
    return cv2.cvtColor(rgb,cv2.COLOR_RGB2BGR),depth

def mesh(v,faces,side):return trimesh.Trimesh(v,faces,vertex_colors=np.tile(COLORS[side],(len(v),1)),process=False)

def depth_at(f,K):
    if DEPTH_MODE=='moge1_cadscale':
        xyz=np.load(OLD/f'runs/hoi_method_comparison/pointmaps/{f:06d}_pointmap.npy')
        D=xyz[...,2]*DEPTH_SCALES[int(f)]
        valid=np.isfinite(xyz).all(-1)&(D>0)
        return D,valid,[int(f),int(f)],0.
    # The original monocular depth cache is sampled every third source frame.
    folder=OLD/'runs/oblique_reconstruction/depth'
    lo=int(f//3*3);hi=lo+3;paths=[folder/f'frame_{g:06d}.npz' for g in [lo,hi]]
    if not paths[1].exists():paths[1]=paths[0];hi=lo
    data=[np.load(p) for p in paths];alpha=(f-lo)/(hi-lo) if hi!=lo else 0
    # Keep pixel-aligned z; recompute XYZ using shared K rather than mixing rays.
    depth=(1-alpha)*data[0]['depth_m']+alpha*data[1]['depth_m']
    valid=data[0]['mask']&data[1]['mask']&np.isfinite(depth)&(depth>0)
    return depth,valid,[lo,hi],alpha

def plane(K,depth,valid):
    yy,xx=np.mgrid[420:525,740:940];keep=valid[yy,xx]
    uv=np.c_[xx[keep],yy[keep],np.ones(keep.sum())];pts=(uv@np.linalg.inv(K).T)*depth[yy[keep],xx[keep],None]
    rng=np.random.default_rng(7);best=np.zeros(len(pts),bool)
    for _ in range(600):
        abc=pts[rng.choice(len(pts),3,replace=False)];n=np.cross(abc[1]-abc[0],abc[2]-abc[0]);n/=np.linalg.norm(n)+1e-15
        inliers=np.abs((pts-abc[0])@n)<.005
        if inliers.sum()>best.sum():best=inliers
    c=pts[best].mean(0);_,_,vt=np.linalg.svd(pts[best]-c,full_matrices=False);normal=vt[-1]
    g=json.loads((OLD/'runs/gravity_audit/gravity.json').read_text());up=np.array(g['vec3d']);up/=np.linalg.norm(up)
    if normal@up<0:normal=-normal
    # Minimum-angle rotation up -> world +Z; origin on the selected table patch.
    cross=np.cross(up,[0,0,1.]);s=np.linalg.norm(cross);angle=np.arctan2(s,up[2]);R=Rotation.from_rotvec(cross/(s+1e-15)*angle).as_matrix()
    T=np.eye(4);T[:3,:3]=R;T[:3,3]=-R@c
    report={'rectangle_xyxy':[740,420,940,525],'rectangle_selection':'engineering selection on source frame 80, clear tabletop','source':'monocular '+DEPTH_MODE+' depth; plane is estimated, not measured','n_points':len(pts),'inlier_fraction':float(best.mean()),'plane_normal_camera':normal.tolist(),'plane_offset_camera_m':float(-normal@c),'plane_gravity_angle_deg':float(np.rad2deg(np.arccos(np.clip(normal@up,-1,1)))),'world_T_camera':T.tolist(),'gravity_source':str(OLD/'runs/gravity_audit/gravity.json'),'world_up_camera':up.tolist()}
    return T,report,(xx[keep],yy[keep],best)

def main():
    global DEPTH_MODE,DEPTH_SCALES
    p=argparse.ArgumentParser();p.add_argument('--input',type=Path,default=ROOT/'runs/wilor/hands_raw.npz');p.add_argument('--output',type=Path,default=ROOT/'runs/depth_alignment');p.add_argument('--depth-mode',choices=['moge2','moge1_cadscale'],default='moge2');a=p.parse_args();DEPTH_MODE=a.depth_mode
    a.output.mkdir(parents=True,exist_ok=True);z=dict(np.load(a.input));raw=z['vertices_camera_m'].copy();v=raw.copy();j=z['joints_camera_m'].copy();t=z['translation'].copy();ids=z['frame_indices'];K=z['camera_K'];md=np.load(OLD/'runs/official_components_reprocess/sam3/masks.npz');masks=md['masks'];lookup={int(f):i for i,f in enumerate(md['frame_indices'])}
    renderer=pyrender.OffscreenRenderer(960,540);steps=np.zeros((len(ids),2,3,3));counts=np.zeros((len(ids),2,4),int);residual=np.full((len(ids),2,4),np.nan);sources=[]
    if DEPTH_MODE=='moge1_cadscale':
        sys.path[:0]=[str(OLD/'scripts'),str(OLD/'src')]
        from compare_hoi_methods import geometry
        from render_hand_object_meshes import object_parts
        tr,des,fk,parts=geometry()
        for k,f in enumerate(ids):
            _,od=render([p for _,p in object_parts(tr,int(f),parts,fk,des)],K[k],renderer)
            mono=np.load(OLD/f'runs/hoi_method_comparison/pointmaps/{f:06d}_pointmap.npy')[...,2]
            use=masks[lookup[int(f)],2]&(od>0)&np.isfinite(mono)&(mono>0)
            if use.sum()<128:raise ValueError(f'Insufficient object pixels for shared scale at {f}')
            DEPTH_SCALES[int(f)]=float(np.median(od[use]/mono[use]))
        (a.output/'monocular_scale.json').write_text(json.dumps({'description':'Per-frame shared scalar from visible object depth ratios; applies equally to both hands. Uses frozen CAD trajectory, so this is NOT independent object reconstruction.','scale_by_source_frame':DEPTH_SCALES},indent=2))
    for k,f in enumerate(ids):
        D,valid,src,alpha=depth_at(int(f),K[k]);sources.append({'frame':int(f),'source_depth_frames':src,'weight_hi':float(alpha)})
        for h,side in enumerate(['left','right']):
            faces=z['faces_'+side];mask=masks[lookup[int(f)],h]&~masks[lookup[int(f)],2]
            for it in range(4):
                _,pred=render([mesh(v[k,h],faces,h)],K[k],renderer)
                use=mask&valid&(pred>0)&np.isfinite(pred)
                counts[k,h,it]=use.sum()
                if use.sum()<64:break
                r=float(np.median(D[use]-pred[use]));residual[k,h,it]=r
                if it==3:break
                d=t[k,h]/np.linalg.norm(t[k,h]);dz=float(d[2]);assert dz>.05
                shift=np.clip(r/dz,-.1,.1)*d
                v[k,h]+=shift;j[k,h]+=shift;t[k,h]+=shift;steps[k,h,it]=shift
        if k%20==0:print('DEPTH ALIGN',int(f),flush=True)
    renderer.delete()
    np.testing.assert_allclose(v-raw,np.broadcast_to((t-z['translation'])[:,:,None,:],v.shape),atol=3e-7)
    z.update(vertices_camera_m=v,joints_camera_m=j,translation=t,root_translation_delta_m=t-np.load(a.input)['translation'],depth_alignment_step_m=steps,depth_alignment_inlier_count=counts,depth_residual_m=residual)
    np.savez_compressed(a.output/'hands_aligned.npz',**z)
    D,valid,_,_=depth_at(int(ids[0]),K[0]);T,report,overlay=plane(K[0],D,valid)
    np.savez_compressed(a.output/'hands_world.npz',frame_indices=ids,vertices_world_m=v@T[:3,:3].T+T[:3,3],joints_world_m=j@T[:3,:3].T+T[:3,3],world_T_camera=T)
    image=cv2.imread(str(OLD/f'runs/hoi_method_comparison/pointmaps/{ids[0]:06d}.png'));xx,yy,inlier=overlay;image[yy[inlier],xx[inlier]]=(.5*image[yy[inlier],xx[inlier]]+.5*np.array([60,210,80])).astype(np.uint8);cv2.rectangle(image,(740,420),(940,525),(30,100,230),2);cv2.imwrite(str(a.output/'table_plane_roi.jpg'),image)
    summary={'formula':'AdaDex Appendix B.1 Eqs (10)-(13), K=3, delta=0.1m','input':str(a.input),'hand_pose_shape_scale_unchanged':True,'depth':('MoGe-v1 relative depth on each source frame, a single shared scalar per frame from frozen CAD object; additional monocular adaptation' if DEPTH_MODE=='moge1_cadscale' else 'Existing MoGe-2 monocular metric prediction, linear pixel depth interpolation between 3-frame samples; no RGB-D sensor recording'),'depth_frames':sources,'frame_count':len(ids),'hands':{side:{'root_shift_mm_median_p95':(np.percentile(np.linalg.norm(t[:,h]-np.load(a.input)['translation'][:,h],axis=-1),[50,95])*1000).tolist(),'residual_before_after_mm':(np.nanmedian(np.abs(residual[:,h,[0,3]]),axis=0)*1000).tolist(),'under_64_pixel_iterations':int((counts[:,h]<64).sum())} for h,side in enumerate(['left','right'])},'plane':report}
    (a.output/'report.json').write_text(json.dumps(summary,indent=2))
if __name__=='__main__':main()
