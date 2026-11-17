"""Inspect the user-selected frozen HOI geometry without refitting anything.

FCL tests actual triangle intersections, including open visual detail. Interior
depths are exact nearest-triangle distances inside closed, unmodified parts.
Dense hand-surface sampling is a lower-bound diagnostic, not an exact union SDF.
"""
import os
os.environ.setdefault('PYOPENGL_PLATFORM', 'egl')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
import sys, json, hashlib, argparse, importlib.util, time
from pathlib import Path
import numpy as np
import trimesh
from trimesh.collision import CollisionManager
import trimesh.collision as collision_module
collision_module.COLLISION_PER_PAIR_CAP=100000

ROOT = Path(__file__).resolve().parents[1]
OLD = Path('/home/guagua/bench2dex2')
SNAP = ROOT/'runs/accepted_right_v1/snapshot'
sys.path[:0] = [str(OLD/'scripts'), str(OLD/'src')]
from render_asset_mesh import load_parts, base_transform
from render_hand_object_meshes import object_parts

def sha(p):
    return hashlib.file_digest(Path(p).open('rb'), 'sha256').hexdigest()

def load():
    manifest=json.loads((SNAP/'manifest.json').read_text())
    assert all(sha(SNAP/r['file']) == r['sha256'] for r in manifest['files'])
    hands=dict(np.load(SNAP/'hands.npz'))
    track=dict(np.load(SNAP/'object_track.npz'))
    design=json.loads((SNAP/'asset/design.json').read_text())
    spec=importlib.util.spec_from_file_location('selected_frozen_fk', SNAP/'asset/mechanism.py')
    fk=importlib.util.module_from_spec(spec); spec.loader.exec_module(fk)
    parts=load_parts(SNAP/'asset')
    for p in parts:
        # STL welding changes indexing only; never fill holes or close open detail.
        p['mesh'].merge_vertices()
    return manifest,hands,track,design,fk,parts

def transforms(track,design,fk,f):
    q=np.nan_to_num(track['object_joint_q_rad'][f])
    pivot=[design['parameters']['pivot_x'],0,design['dimensions_m']['lower_pivot_height']]
    local=fk.pose_transforms(design,pivot,*np.rad2deg(q))
    camera_T_base=track['camera_T_world'][f]@base_transform(track['base_pose_world'][f])
    return {body:camera_T_base@pose for body,pose in local.items()}

WEIGHTS=np.array([[2/3,1/6,1/6],[1/6,2/3,1/6],[1/6,1/6,2/3],[1/3,1/3,1/3]])

def sample_surface(v,faces,edges):
    return np.concatenate([v,v[edges].mean(1),np.einsum('ab,fbc->fac',WEIGHTS,v[faces]).reshape(-1,3)])

def interior_depth(mesh,points):
    depth=np.zeros(len(points));closest=np.zeros_like(points)
    lo,hi=mesh.bounds
    candidates=np.flatnonzero(((points>=lo)&(points<=hi)).all(1))
    if len(candidates):
        ids=candidates[mesh.contains(points[candidates])]
        if len(ids):
            cp,d,_=trimesh.proximity.closest_point(mesh,points[ids])
            depth[ids]=d;closest[ids]=cp
    return depth,closest

def audit(out,end,hands_path=None,method_label=None):
    start=time.time();manifest,hands,track,design,fk,parts=load()
    source_hands=Path(hands_path).resolve() if hands_path is not None else SNAP/'hands.npz'
    if hands_path is not None:
        replacement=dict(np.load(source_hands))
        np.testing.assert_array_equal(replacement['frame_indices'],hands['frame_indices'])
        assert replacement['vertices_camera_m'].shape==hands['vertices_camera_m'].shape
        assert np.isfinite(replacement['vertices_camera_m']).all()
        if 'valid' in replacement:assert replacement['valid'].all()
        hands=replacement
    # Verify sign, units and both interior/exterior classifications on known solid.
    box=trimesh.creation.box(extents=[.02,.02,.02])
    d,_=interior_depth(box,np.array([[0,0,0],[.009,0,0],[.03,0,0]]))
    np.testing.assert_allclose(d,[.01,.001,0],atol=1e-9)
    ids=hands['frame_indices'];chosen=np.flatnonzero(ids<=end)
    topology=[]
    for side in ['left','right']:
        m=trimesh.Trimesh(hands['vertices_camera_m'][0,0],hands['faces_'+side],process=False)
        topology.append((m.faces.copy(),m.edges_unique.copy()))
    assert len(topology[0][1])==len(topology[1][1])
    ns=len(sample_surface(hands['vertices_camera_m'][0,0],*topology[0]))
    depths=np.zeros((len(chosen),2,ns),np.float32)
    cutfaces=np.zeros((len(chosen),2,len(topology[0][0])),bool)
    handhand=np.zeros_like(cutfaces)
    worstpoint=np.zeros((len(chosen),2,3));nearestpoint=np.zeros_like(worstpoint)
    object_manager=CollisionManager()
    for p in parts:object_manager.add_object(p['name'],p['mesh'])
    closed=[p for p in parts if p['mesh'].is_volume]
    excluded=[p['name'] for p in parts if not p['mesh'].is_volume]
    rows=[]
    for j,k in enumerate(chosen):
        f=int(ids[k]);poses=transforms(track,design,fk,f)
        for p in parts:object_manager.set_transform(p['name'],poses[p['body']])
        # Check cached local rigid transforms against the original rendering path.
        if j==0:
            actual=object_parts(track,f,parts,fk,design)
            for p,(_,m) in zip(parts,actual):
                T=poses[p['body']]
                np.testing.assert_allclose(m.vertices,p['mesh'].vertices@T[:3,:3].T+T[:3,3],atol=1e-12)
        row={'source_frame':f,'clip_time_s':float((f-80)/30),'hands':{}}
        meshes=[]
        for h,side in enumerate(['left','right']):
            v=hands['vertices_camera_m'][k,h];faces,edges=topology[h]
            samples=sample_surface(v,faces,edges);depth=np.zeros(ns);cp=np.zeros_like(samples);responsible=np.full(ns,-1)
            body_points={b:(samples-T[:3,3])@T[:3,:3] for b,T in poses.items()}
            for pi,p in enumerate(closed):
                local=body_points[p['body']];d,c=interior_depth(p['mesh'],local)
                update=d>depth
                if update.any():
                    T=poses[p['body']];cp[update]=c[update]@T[:3,:3].T+T[:3,3]
                    depth[update]=d[update];responsible[update]=pi
            depths[j,h]=depth
            hand=trimesh.Trimesh(v,faces,process=False);meshes.append(hand)
            collision,names,contacts=object_manager.in_collision_single(hand,return_names=True,return_data=True)
            contactids=[c.index('__external') for c in contacts]
            if contactids:cutfaces[j,h,np.asarray(contactids,int)]=True
            separation=0.0 if collision else float(max(0,object_manager.min_distance_single(hand)))
            imax=int(depth.argmax());worstpoint[j,h]=samples[imax];nearestpoint[j,h]=cp[imax]
            areas=hand.area_faces.repeat(4)/4
            centroid_depth=depth[len(v)+len(edges):]
            W=np.linalg.inv(track['camera_T_world'][f]);world=v@W[:3,:3].T+W[:3,3]
            row['hands'][side]={
                'surface_triangle_intersection':bool(collision),'intersecting_parts':sorted(names),
                'minimum_surface_gap_mm':separation*1000,
                'intersecting_hand_faces':int(cutfaces[j,h].sum()),'reported_triangle_contacts':len(contacts),
                'vertices_inside_gt_1mm':int((depth[:len(v)]>.001).sum()),
                'dense_samples_inside_gt_1mm':int((depth>.001).sum()),
                'dense_samples_inside_gt_3mm':int((depth>.003).sum()),
                'sampled_max_component_depth_mm':float(depth.max()*1000),
                'deepest_part':closed[responsible[imax]]['name'] if depth[imax]>0 else None,
                'sampled_hand_area_inside_gt_1mm_mm2':float(areas[centroid_depth>.001].sum()*1e6),
                'sampled_hand_area_inside_gt_1mm_percent':float(100*areas[centroid_depth>.001].sum()/hand.area),
                'max_below_assumed_table_mm':float(max(0,-world[:,2].min())*1000)}
        hm=CollisionManager();hm.add_object('left',meshes[0])
        collision,contacts=hm.in_collision_single(meshes[1],return_data=True)
        for c in contacts:
            handhand[j,0,c.index('left')]=True;handhand[j,1,c.index('__external')]=True
        row['left_right_surface_intersection']=bool(collision)
        row['left_right_reported_triangle_contacts']=len(contacts)
        rows.append(row)
        if j%20==0:print('AUDIT',f,'depth mm',*[round(row['hands'][s]['sampled_max_component_depth_mm'],2) for s in ['left','right']],flush=True)
    summaries={}
    for side in ['left','right']:
        rr=[r['hands'][side] for r in rows];vals=np.array([r['sampled_max_component_depth_mm'] for r in rr]);wi=int(vals.argmax())
        summaries[side]={'frames':len(rr),'triangle_intersection_frames':sum(r['surface_triangle_intersection'] for r in rr),
            'frames_with_dense_inside_gt_1mm':int((vals>1).sum()),'frames_with_dense_inside_gt_3mm':int((vals>3).sum()),
            'maximum_sampled_depth_mm':float(vals.max()),'frame_max_depth_mm_median':float(np.median(vals)),
            'worst_source_frame':rows[wi]['source_frame'],'worst_part':rr[wi]['deepest_part'],
            'max_vertices_inside_gt_1mm':max(r['vertices_inside_gt_1mm'] for r in rr),
            'max_sampled_hand_area_inside_gt_1mm_percent':max(r['sampled_hand_area_inside_gt_1mm_percent'] for r in rr),
            'minimum_surface_gap_mm_median':float(np.median([r['minimum_surface_gap_mm'] for r in rr])),
            'maximum_surface_gap_mm':max(r['minimum_surface_gap_mm'] for r in rr),
            'maximum_below_assumed_table_mm':max(r['max_below_assumed_table_mm'] for r in rr)}
    report={'frozen_snapshot':str(SNAP),'snapshot_manifest_sha256':sha(SNAP/'manifest.json'),
        'source_hand_meshes':str(source_hands),'source_hand_sha256':sha(source_hands),'method_label':method_label or 'selected frozen right-side result',
        'snapshot_files_verified':len(manifest['files']),'source_frames':ids[chosen].tolist(),'frame_count':len(rows),
        'surface_intersection':'FCL BVH triangle intersection, all 35 unchanged visual meshes, including open relief; touch can also produce a surface intersection.',
        'inside_depth':'Ray containment and exact nearest triangle distance in each closed welded visual part. Per sample, maximum component depth. No filling holes, no convex hull or collision proxies.',
        'closed_volume_parts':len(closed),'open_parts_excluded_from_depth_but_included_in_triangle_test':excluded,
        'FCL_contact_cap_per_pair':collision_module.COLLISION_PER_PAIR_CAP,
        'maximum_reported_hand_object_triangle_contacts':max(r['hands'][s]['reported_triangle_contacts'] for r in rows for s in ['left','right']),
        'sample_points_per_hand':ns,'sampling':'All778 vertices, every unique edge midpoint, four subdivided-face centroids per1538 original triangles.',
        'thresholds_mm':[1,3],'summary':summaries,
        'left_right_surface_intersection_frames':sum(r['left_right_surface_intersection'] for r in rows),
        'elapsed_seconds':time.time()-start,'records':rows,
        'limits':['This tests the selected estimated meshes, not measured real anatomy/contact.',
            'Dense sampling and maximum component distance are not an exact union penetration depth or complete continuous collision certificate.',
            'Open MANO wrist does not affect hand-surface points against closed object parts. No hand self-collision or object self-collision audit.',
            'Left/right hand test reports triangle surface intersection, not volume overlap depth.',
            'Table below-zero result uses the original assumed table plane and calibration, not measured table height.',
            'Hook angles retain original nominal-zero assumption.']}
    out.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(out/'geometry_diagnostics.npz',frame_indices=ids[chosen],depth_m=depths,
        object_crossing_faces=cutfaces,hand_hand_crossing_faces=handhand,deepest_point_camera_m=worstpoint,
        deepest_nearest_surface_camera_m=nearestpoint)
    (out/'report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2))
    print(json.dumps({k:report[k] for k in ['summary','left_right_surface_intersection_frames','elapsed_seconds']},indent=2),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,default=ROOT/'runs/accepted_right_v1/penetration_review');p.add_argument('--end-frame',type=int,default=324);p.add_argument('--hands',type=Path);p.add_argument('--method-label');a=p.parse_args();audit(a.output,a.end_frame,a.hands,a.method_label)
