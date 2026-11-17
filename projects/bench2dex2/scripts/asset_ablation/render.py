"""Render matched views and recompute diagnostic metrics for both candidates and the old baseline."""
import os
os.environ.setdefault('PYOPENGL_PLATFORM','egl')
from pathlib import Path
import sys,json
import av, cv2, numpy as np, trimesh, pyrender
from trimesh.ray.ray_pyembree import RayMeshIntersector
from fit import ROOT,OUT,HANDS,MASKS,IDS,K,NAMES,TAP
sys.path.insert(0,str(ROOT/'scripts'))
from compare_hoi_methods import geometry,hand_meshes,visible_scene,title,Video,COLORS,sha
from render_asset_mesh import base_transform
from bench2dex2.surface_reconstruction import render_meshes
from evaluate_moge3_depths import verify_refs

def surfaces(meshes):
    return {n:(m,RayMeshIntersector(m)) for n,m in meshes.items()}

def check_edges(intersector,verts,edges):
    # Test each unique hand edge as a finite segment. Double-sided geometry,
    # no assumption that a generated part encloses a valid signed volume.
    a = verts[edges[:,0]]
    d = verts[edges[:,1]]-a
    lengths = np.linalg.norm(d,axis=1)
    valid = lengths>1e-8
    hits,ids,_ = intersector.intersects_location(a[valid],d[valid]/lengths[valid,None],multiple_hits=False)
    marked = np.zeros(len(edges),bool)
    if len(ids):
        good = np.linalg.norm(hits-a[valid][ids],axis=1)<lengths[valid][ids]
        marked[np.flatnonzero(valid)[ids[good]]]=True
    return marked

def main():
    hands = dict(np.load(HANDS))
    assert sha(HANDS)==json.loads((ROOT/'runs/hoi_method_comparison/stage_decomposition.json').read_text())['inputs']['native']['sha256']
    masks = np.load(MASKS)
    np.testing.assert_array_equal(masks['frame_indices'],IDS)
    np.testing.assert_array_equal(hands['frame_indices'],IDS)
    data = masks['masks']
    tag = {'astra':'A  /  Astra + Blender','visual':'B  /  Part-wise SAM 3D','original':'Original CAD'}
    objects = {}
    tracks = {}
    for mode in ['astra','visual','matched_cad']:
        arr = np.load(OUT/mode/'trajectory.npz')
        np.testing.assert_array_equal(arr['frame_indices'],IDS)
        tracks[mode] = [dict(zip(NAMES,row)) for row in arr['part_T_from_reference']]
        objects[mode] = surfaces({n:trimesh.load(OUT/mode/f'ref_{n}.ply') for n in NAMES})
    # Old CAD accessed exclusively for the independent baseline render/evaluation.
    old,design,fk,parts = geometry()
    names = sorted(set(p['body'] for p in parts))
    objects['original'] = surfaces({n:trimesh.util.concatenate([p['mesh'] for p in parts if p['body']==n]) for n in names})
    pivot = [design['parameters']['pivot_x'],0,design['dimensions_m']['lower_pivot_height']]
    tracks['original'] = []
    for f in IDS:
        q = np.rad2deg(np.nan_to_num(old['object_joint_q_rad'][f]))
        loc = fk.pose_transforms(design,pivot,*q)
        T = old['camera_T_world'][f]@base_transform(old['base_pose_world'][f])
        tracks['original'].append({n:T@loc[n] for n in names})
    renderer = pyrender.OffscreenRenderer(960,540)
    writers = {n:Video(OUT/f'{n}_hoi.mp4',1280,422) for n in ['astra','visual']}
    cap = cv2.VideoCapture(str(ROOT/'data/raw/phone_stand_oblique.mov'))
    cap.set(1,int(IDS[0]))
    rows = {n:[] for n in objects}
    center=np.array([-.018,-.013,.3]); radius=.185
    for k,f in enumerate(IDS):
        ok,image = cap.read()
        assert ok
        human = hand_meshes(hands,k)
        for mode,parts in objects.items():
            posed = []
            for n,(m,_) in parts.items():
                clone=m.copy();clone.apply_transform(tracks[mode][k][n]);posed.append(clone)
            obj = trimesh.util.concatenate(posed)
            for part,c in zip([*human,obj],COLORS):
                part.visual=trimesh.visual.ColorVisuals(mesh=part,vertex_colors=np.tile(c,(len(part.vertices),1)))
            renderer.viewport_width,renderer.viewport_height=960,540
            rgb,depth,seg = visible_scene([*human,obj],K,renderer)
            truth=data[k,2]; visible=seg==3
            union=(visible|truth).sum()
            row={'frame':int(f),'mask_iou':float((visible&truth).sum()/union)}
            for s,side in enumerate(['left','right']):
                intersects=np.zeros(len(human[s].edges_unique),bool)
                for n,(m,intersector) in parts.items():
                    T=np.linalg.inv(tracks[mode][k][n])
                    v=trimesh.transform_points(human[s].vertices,T)
                    edged=human[s].edges_unique
                    lo,hi=m.bounds
                    ev=v[edged]
                    near=((ev.max(axis=1)>=lo)&(ev.min(axis=1)<=hi)).all(1)
                    if near.any():intersects[near]|=check_edges(intersector,v,edged[near])
                row[side+'_crossing_edges']=int(intersects.sum())
                n='base' if s==0 else 'tray'
                T=np.linalg.inv(tracks[mode][k][n])
                tips=trimesh.transform_points(hands['joints_camera_m'][k,s,[4,8,12,16,20]],T)
                m=parts[n][0]
                _,dist,_=trimesh.proximity.closest_point(m,tips)
                row[side+'_tip_mm']=float((dist.min() if s==0 else dist[:2].mean())*1000)
            rows[mode].append(row)
            if mode not in writers:continue
            overlay=image.copy(); good=depth>0
            overlay[good]=(.55*image[good]+.45*rgb[good]).astype(np.uint8)
            outline,_=cv2.findContours(truth.astype(np.uint8),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(overlay,outline,-1,(0,204,246),1)
            renderer.viewport_width,renderer.viewport_height=640,360
            view=render_meshes([*human,obj],renderer,yaw=-32,center=center,radius=radius)
            panels=np.hstack([title(overlay,tag[mode]+f'   |   frame {f}','Yellow: observed stand outline   |   blue: frozen native MANO'),
                              title(view,'Shared fixed 3D view   /   -32 degrees','Two hinges, fixed base   |   green: candidate asset')])
            writers[mode].add(panels)
            if f in [80,150,170,240,324]:cv2.imwrite(str(OUT/mode/f'review_{f}.jpg'),panels)
        if k%40==0:print('frame',f,flush=True)
    for w in writers.values():w.close()
    renderer.delete();cap.release()
    report={}
    for mode,r in rows.items():
        held=(json.loads((ROOT/'runs/moge3_camera_replacement/validation.json').read_text())['summary']['original']['heldout_median_p95_px']
              if mode=='original' else np.percentile(json.loads((OUT/mode/'fit.json').read_text())['heldout_px'],[50,95]).tolist())
        report[mode]={'silhouette_iou_p10_median':np.percentile([j['mask_iou'] for j in r],[10,50]).tolist(),
                      'heldout_170_median_p95_px':held}
        for side,start in [('left',85),('right',95)]:
            grasp=[j for j in r if start<=j['frame']<=309]
            report[mode][side]={'contact_window_tip_mm_p50_p95':np.percentile([j[side+'_tip_mm'] for j in grasp],[50,95]).tolist(),
            'frames_with_edge_crossings':sum(j[side+'_crossing_edges']>0 for j in r),
            'crossing_edge_count_p50_max':np.percentile([j[side+'_crossing_edges'] for j in r],[50,100]).tolist()}
    videos={}
    for mode in writers:
        path=OUT/f'{mode}_hoi.mp4'
        with av.open(str(path)) as file:
            stream=file.streams.video[0];pts=[frame.pts for frame in file.decode(video=0)]
            assert len(pts)==len(IDS) and np.all(np.diff(pts)>0) and stream.average_rate==30
            videos[mode]=dict(frames=len(pts),fps=30,size=[stream.width,stream.height],sha256=sha(path))
    refs=verify_refs(json.loads((ROOT/'runs/moge3_depth_comparison/experiment_config.json').read_text()))
    report_obj=dict(metrics=report,videos=videos,inputs={str(p):sha(p) for p in
        [HANDS,MASKS,TAP,ROOT/'data/raw/phone_stand_oblique.mov']},frozen_refs=refs,baseline_changed=False)
    (OUT/'validation.json').write_text(json.dumps(report_obj,indent=2))
    (OUT/'per_frame.json').write_text(json.dumps(rows,indent=2))
    print(json.dumps(report,indent=2),flush=True)
if __name__=='__main__':main()
