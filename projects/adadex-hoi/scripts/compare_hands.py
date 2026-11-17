"""Synchronized comparison with shared articulated CAD, camera, frame IDs and speed.
The object is deliberately shared: this isolates the hand reconstruction branch.
"""
import os
os.environ.setdefault('PYOPENGL_PLATFORM','egl');os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
import sys,json,hashlib,argparse
from pathlib import Path
import numpy as np,cv2,pyrender,trimesh,av
from scipy.spatial import cKDTree
ROOT=Path(__file__).resolve().parents[1];OLD=Path('/home/guagua/bench2dex2')
sys.path[:0]=[str(OLD/'scripts'),str(OLD/'src'),str(ROOT/'scripts')]
from compare_hoi_methods import geometry
from render_hand_object_meshes import object_parts
from bench2dex2.surface_reconstruction import render_meshes,label
from align_depth import render,mesh

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--aligned',type=Path,default=ROOT/'runs/depth_alignment/hands_aligned.npz');parser.add_argument('--output',type=Path,default=ROOT/'runs/comparison');parser.add_argument('--subtitle',default='RGB adaptation: monocular depth | finger pose fixed');args=parser.parse_args()
    out=args.output;out.mkdir(parents=True,exist_ok=True)
    paths={'old_current':OLD/'runs/phone_stand_task_v1/snapshot/hands.npz','wilor_raw':ROOT/'runs/wilor/hands_raw.npz','wilor_depth':args.aligned}
    data={k:dict(np.load(p)) for k,p in paths.items()};ids=data['old_current']['frame_indices']
    for z in data.values():np.testing.assert_array_equal(z['frame_indices'],ids);np.testing.assert_allclose(z['camera_K'],data['old_current']['camera_K'])
    track,design,fk,parts=geometry();renderer=pyrender.OffscreenRenderer(960,540);view=pyrender.OffscreenRenderer(640,360)
    md=np.load(OLD/'runs/official_components_reprocess/sam3/masks.npz');masks=md['masks'];lookup={int(f):i for i,f in enumerate(md['frame_indices'])}
    videos={}
    for name,width in [('old_vs_new',1280),('wilor_depth_ablation',1280)]:
        c=av.open(str(out/(name+'.mp4')),'w');s=c.add_stream('libx264',rate=30);s.width=width;s.height=844;s.pix_fmt='yuv420p';s.thread_count=4;s.options={'crf':'18','preset':'fast'};videos[name]=(c,s)
    titles={'old_current':'Previous Do As I Do based fitting','wilor_raw':'New WiLoR - raw network','wilor_depth':'WiLoR + Dyn-HaMR S1 + depth alignment'}
    subs={'old_current':'HaWoR + custom finger/contact fitting | frozen baseline','wilor_raw':'Official WiLoR FP32 | shared articulated CAD','wilor_depth':args.subtitle}
    allpoints=[]
    for n in ['old_current','wilor_depth']:allpoints.append(data[n]['vertices_camera_m'][20:220:10].reshape(-1,3))
    lo,hi=np.percentile(np.concatenate(allpoints),[1,99],axis=0);center=(lo+hi)/2;radius=max(.10,float(np.max(hi-lo))*.72)
    stats={n:[] for n in data};cap=cv2.VideoCapture(str(OLD/'data/raw/phone_stand_oblique.mov'));keyframes=[]
    for k,f in enumerate(ids):
        cap.set(cv2.CAP_PROP_POS_FRAMES,int(f));ok,image=cap.read();assert ok
        objects=[m for _,m in object_parts(track,int(f),parts,fk,design)];object_points=np.concatenate([m.vertices for m in objects]);tree=cKDTree(object_points)
        panels={}
        for name,z in data.items():
            K=z['camera_K'][k];hands=[mesh(z['vertices_camera_m'][k,h],z['faces_'+side],h) for h,side in enumerate(['left','right'])]
            rgb,depth=render(hands+objects,K,renderer);overlay=image.copy();visible=depth>0;overlay[visible]=(.4*image[visible]+.6*rgb[visible]).astype(np.uint8)
            top=label(cv2.resize(overlay,(640,360)),titles[name],f'Source frame {int(f)} | {int(f)/30:.3f}s | 30fps, 1x')
            bottom=label(render_meshes(hands+objects,view,yaw=28,center=center,radius=radius),'Shared fixed 3D view',subs[name]);panels[name]=np.vstack([top,bottom])
            row=[];obs=masks[lookup[int(f)]]
            for h in range(2):
                _,hd=render([hands[h]],K,renderer);pred=(hd>0)&~obs[2]&~obs[1-h];target=obs[h]&~obs[2]
                iou=(pred&target).sum()/max(1,(pred|target).sum());joint=z['joints_camera_m'][k,h];contact=tree.query(joint[[4,8,12,16,20]])[0].min()*1000
                row.append({'visible_mask_iou':float(iou),'nearest_fingertip_to_CAD_vertex_mm':float(contact)})
            stats[name].append({'source_frame':int(f),'hands':row})
        for name,order in [('old_vs_new',['old_current','wilor_depth']),('wilor_depth_ablation',['wilor_raw','wilor_depth'])]:
            panel=np.hstack([panels[n] for n in order]);c,s=videos[name]
            for packet in s.encode(av.VideoFrame.from_ndarray(panel,format='bgr24')):c.mux(packet)
            if name=='old_vs_new' and int(f) in [100,150,200,240,300]:
                cv2.imwrite(str(out/f'comparison_{int(f):06d}.jpg'),panel);keyframes.append(cv2.resize(panel,(768,506)))
        if k%20==0:print('COMPARE',int(f),flush=True)
    for c,s in videos.values():
        for packet in s.encode():c.mux(packet)
        c.close()
    cap.release()
    # EGL contexts from two renderers are released on process exit; deleting one
    # while the other is current can fail after videos have already been encoded.
    if keyframes:cv2.imwrite(str(out/'contact_sheet.jpg'),np.vstack(keyframes))
    report={'scope':'HAND comparison only: shared original articulated CAD and object trajectory. New video is NOT full AdaDex reconstruction.','frames':ids.tolist(),'fps':30,'all_methods_same_K':True,'shared_object_track':str(OLD/'runs/phone_stand_task_v1/snapshot/object_track.npz'),'source_inputs':{n:{'path':str(p),'sha256':hashlib.sha256(p.read_bytes()).hexdigest()} for n,p in paths.items()},'metrics_interpretation':'SAM3 IoU is observation agreement, not independent 3D accuracy; masks used for detection and depth alignment. CAD vertex distances are coarse diagnostics, not contact ground truth.','methods':{n:{'visible_mask_iou_median':[float(np.median([r['hands'][h]['visible_mask_iou'] for r in rows])) for h in range(2)],'fingertip_to_CAD_vertex_mm_median':[float(np.median([r['hands'][h]['nearest_fingertip_to_CAD_vertex_mm'] for r in rows])) for h in range(2)]} for n,rows in stats.items()},'per_frame':stats}
    (out/'metrics.json').write_text(json.dumps(report,indent=2))
    validation={}
    for name in videos:
        with av.open(str(out/(name+'.mp4'))) as c:
            frames=list(c.decode(video=0));assert len(frames)==len(ids)
            assert all((f.width,f.height)==(1280,844) for f in frames)
            validation[name]={'frames':len(frames),'fps':str(c.streams.video[0].average_rate),'duration_seconds':len(frames)/30,'all_frames_decoded':True}
    (out/'video_validation.json').write_text(json.dumps(validation,indent=2));print(json.dumps(report['methods'],indent=2))
if __name__=='__main__':main()
