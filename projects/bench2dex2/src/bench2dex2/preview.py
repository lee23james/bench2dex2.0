"""Offline, dependency-free HTML viewer and H264 review video (no simulation)."""
from __future__ import annotations
import argparse
import importlib.util
import json
from pathlib import Path
import av
import cv2
import numpy as np
import trimesh
from scipy.spatial.transform import Rotation

BONES=[(0,1),(1,2),(2,3),(3,4),(0,5),(5,6),(6,7),(7,8),(5,9),(9,10),(10,11),(11,12),(9,13),(13,14),(14,15),(15,16),(13,17),(0,17),(17,18),(18,19),(19,20)]
BOX_EDGES=[(0,1),(0,2),(0,4),(1,3),(1,5),(2,3),(2,6),(3,7),(4,5),(4,6),(5,7),(6,7)]
COLORS=[(165,145,90),(210,160,80),(195,175,140),(160,140,110),(160,140,110)]

def load_asset(asset):
    asset=Path(asset);design=json.loads((asset/'design.json').read_text())
    spec=importlib.util.spec_from_file_location('stand_mechanism',asset/'mechanism.py')
    fk=importlib.util.module_from_spec(spec);spec.loader.exec_module(fk)
    corners=[]
    for name in fk.BODY_NAMES:
        meshes=[trimesh.load(str(p),force='mesh') for p in (asset/'generated/meshes').glob(name+'_*.stl')]
        lo,hi=trimesh.util.concatenate(meshes).bounds
        corners.append(np.array([[lo[j] if not (i & (1<<j)) else hi[j] for j in range(3)] for i in range(8)]))
    return design,fk,corners

def object_boxes(data,asset):
    d,fk,corners=load_asset(asset);out=[]
    pivot=[d['parameters']['pivot_x'],0,d['dimensions_m']['lower_pivot_height']]
    for i,q in enumerate(data['object_joint_q_rad']):
        # Unknown hooks are rendered at zero solely as a visual reference.
        T=fk.pose_transforms(d,pivot,*np.rad2deg(np.nan_to_num(q)))
        base=data['base_pose_world'][i];R=Rotation.from_quat(base[3:]).as_matrix()
        out.append([((v@T[name][:3,:3].T+T[name][:3,3])@R.T+base[:3]).tolist()
                    for name,v in zip(fk.BODY_NAMES,corners)])
    return np.asarray(out)

def finite_json(x):
    if isinstance(x,np.ndarray):return finite_json(x.tolist())
    if isinstance(x,list):return [finite_json(a) for a in x]
    if isinstance(x,float) and not np.isfinite(x):return None
    return x

def project_world(points,yaw=-.7,pitch=.45):
    points=np.asarray(points)-[.055,0,.09]
    c,s=np.cos(yaw),np.sin(yaw)
    x=points[...,0]*c-points[...,1]*s
    y=points[...,0]*s+points[...,1]*c
    z=points[...,2]*np.cos(pitch)-y*np.sin(pitch)
    return np.stack([480+x*1100,350-z*1100],-1).round().astype(int)

def draw_lines(img,p,edges,color,thickness=2):
    if not np.isfinite(p).all():return
    p=np.rint(p).astype(int)
    for a,b in edges:cv2.line(img,tuple(p[a]),tuple(p[b]),color,thickness,cv2.LINE_AA)

def render(bundle,video,asset,outdir):
    outdir=Path(outdir);outdir.mkdir(parents=True,exist_ok=True)
    data=np.load(bundle);boxes=object_boxes(data,asset);t=data['timestamp_s']
    payload={'times':t.tolist(),'boxes':boxes.round(6).tolist(),
        'hands':finite_json(np.round(data['hand_keypoints_world_m'],6)),
        'q':finite_json(np.rad2deg(data['object_joint_q_rad'])),'bones':BONES,'edges':BOX_EDGES,
        'objectInferred':data['object_inferred'].tolist()}
    template=Path(__file__).with_name('viewer.html').read_text()
    (outdir/'viewer.html').write_text(template.replace('__TRAJECTORY_DATA__',json.dumps(payload,separators=(',',':'))))
    cap=cv2.VideoCapture(str(video));fps=1/np.median(np.diff(t))
    output=av.open(str(outdir/'comparison.mp4'),'w');stream=output.add_stream('libx264',rate=30)
    stream.width=1920;stream.height=600;stream.pix_fmt='yuv420p';stream.options={'crf':'22','preset':'fast'}
    snapshots=[]
    for i in range(len(t)):
        ok,frame=cap.read()
        if not ok:raise RuntimeError(f'Missing video frame {i}')
        frame=cv2.resize(frame,(960,540));left=np.full((600,960,3),245,np.uint8);left[:540]=frame
        for s,color in enumerate([(40,200,40),(0,140,255)]):
            pts=data['hand_keypoints_image_px'][i,s]
            if not data['hand_identity_ambiguous'][i]:draw_lines(left,pts,BONES,color)
        K=data['camera_K'];T=data['camera_T_world'][i]
        for b,box in enumerate(boxes[i,:3]):
            cp=box@T[:3,:3].T+T[:3,3]
            uv=cp@K.T;uv=uv[:,:2]/uv[:,2:]
            draw_lines(left,uv,BOX_EDGES,COLORS[b],1)
        cv2.putText(left,'Image: detected hands + fitted model boxes',(20,570),cv2.FONT_HERSHEY_SIMPLEX,.65,(40,40,40),1)
        right=np.full((600,960,3),248,np.uint8)
        for x in np.arange(-.15,.3,.05):
            draw_lines(right,project_world([[x,-.2,0],[x,.2,0]]),[(0,1)],(225,225,225),1)
        for y in np.arange(-.2,.25,.05):
            draw_lines(right,project_world([[-.15,y,0],[.3,y,0]]),[(0,1)],(225,225,225),1)
        for b,box in enumerate(boxes[i]):draw_lines(right,project_world(box),BOX_EDGES,COLORS[b],2)
        for s,color in enumerate([(40,180,40),(0,120,240)]):
            hand=data['hand_keypoints_world_m'][i,s]
            if np.isfinite(hand).all():draw_lines(right,project_world(hand),BONES,color)
        q=np.rad2deg(data['object_joint_q_rad'][i,:2])
        lines=[f'{t[i]:5.2f}s  lower={q[0]:.1f} deg  upper={q[1]:.1f} deg',
               '3D estimated reference - NOT physics execution',
               'Hands: learned scale + PnP; depth/contact unverified',
               'Object: manual initialization + interpolation' if data['object_inferred'][i] else 'Object: fitted to annotated / tracked image points',
               'Boxes show asset extents; hooks not reconstructed']
        for j,line in enumerate(lines):cv2.putText(right,line,(20,30+j*26),cv2.FONT_HERSHEY_SIMPLEX,.57,(45,45,45),1)
        panel=np.hstack([left,right])
        vf=av.VideoFrame.from_ndarray(panel,format='bgr24')
        for packet in stream.encode(vf):output.mux(packet)
        if i in [150,210,270,330,390,450]:snapshots.append(cv2.resize(panel,(960,300)))
    for packet in stream.encode():output.mux(packet)
    output.close();cap.release()
    cv2.imwrite(str(outdir/'review.jpg'),np.vstack(snapshots))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,ax=plt.subplots(3,1,figsize=(10,7),sharex=True)
    ax[0].plot(t,np.rad2deg(data['object_joint_q_rad'][:,:2]));ax[0].set_ylabel('Joint angle (deg)');ax[0].legend(['lower','upper'])
    ax[1].plot(t,data['hand_reprojection_error_px']);ax[1].set_ylabel('Hand fit RMS (px)');ax[1].legend(['left','right'])
    ax[2].plot(t,data['hand_valid'][:,0].astype(int),label='left');ax[2].plot(t,data['hand_valid'][:,1].astype(int)+1.1,label='right')
    ax[2].set_ylabel('Valid PnP (offset)');ax[2].set_xlabel('Source time (s)');ax[2].legend()
    fig.suptitle('Provisional monocular reference - no contact / dynamics validation');fig.tight_layout();fig.savefig(outdir/'trajectory_diagnostics.png',dpi=160);plt.close(fig)

def main():
    p=argparse.ArgumentParser();p.add_argument('--bundle',required=True);p.add_argument('--video',required=True);p.add_argument('--asset',required=True);p.add_argument('--outdir',required=True)
    a=p.parse_args();render(a.bundle,a.video,a.asset,a.outdir)

if __name__=='__main__':main()
