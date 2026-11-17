"""Render and audit a true camera replacement, without pointmap translation."""
import json
import os
from pathlib import Path
import sys
os.environ.setdefault('PYOPENGL_PLATFORM','egl')
os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
os.environ.setdefault('OMP_NUM_THREADS','4')
import av
import cv2
import numpy as np
import pyrender
import trimesh
from scipy.ndimage import map_coordinates
from scipy.spatial.transform import Rotation

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'runs/moge3_camera_replacement'
sys.path.insert(0,str(ROOT/'scripts'))
from compare_hoi_methods import geometry, object_parts, hand_meshes, visible_scene, title, Video, COLORS
from evaluate_moge3_depths import sha, save, verify_refs
from bench2dex2.surface_reconstruction import render_meshes
from bench2dex2.articulated_feature_fit import feature_points


def main():
    track0,design,fk,parts=geometry()
    reference=ROOT/'runs/articulated_temporal_reprocess/hawor/upstream_meshes_camera.npz'
    cases={'original':{'hands':dict(np.load(reference)),'track':track0,'sdf':ROOT/'runs/articulated_temporal_reprocess/final/asset_sdf'}}
    for name in ['moge2_control','moge3']:
        folder=OUT/name
        assert (folder/'execution.json').exists(),f'{name} reconstruction not complete'
        cases[name]={'hands':dict(np.load(folder/'hawor/upstream_meshes_camera.npz')),
                     'track':dict(np.load(folder/'object_final/object_track.npz')),
                     'sdf':folder/'final/asset_sdf'}
        camera=json.loads((folder/'hawor/camera_input.json').read_text())
        K=np.array(camera['camera_K_opencv'])
        np.testing.assert_array_equal(cases[name]['hands']['camera_K'],np.broadcast_to(K.astype('float32'),(245,3,3)))
        np.testing.assert_array_equal(cases[name]['track']['camera_K'],K)
        slam=np.load(folder/'hawor/SLAM/hawor_slam_w_scale_0_410.npz')
        assert float(slam['img_focal'])==camera['selected_constant_focal_px']
        assert float((folder/'hawor/est_focal.txt').read_text())==camera['selected_constant_focal_px']
        assert sha(folder/'hawor/upstream_meshes_camera.npz')!=sha(reference),'Old3D mesh cache reused'
    frozen_cfg=json.loads((ROOT/'runs/moge3_depth_comparison/experiment_config.json').read_text())
    integrity=verify_refs(frozen_cfg)
    ids=np.arange(80,325)
    annotations=json.loads((ROOT/'configs/phone_stand_oblique_annotations.json').read_text())
    feature_names=list(annotations['features'])
    observation=np.load(ROOT/'outputs/phone_stand_oblique/hands_temporal.npz')
    for name,case in cases.items():
        np.testing.assert_array_equal(case['hands']['frame_indices'],ids)
        fields=case['sdf'];transforms=np.load(fields/'transforms.npz')
        np.testing.assert_array_equal(transforms['frame_indices'],ids)
        case['sdf_fields']=[(dict(np.load(fields/f'{n}.npz')),transforms['body_T_camera'][:,b]) for b,n in enumerate(transforms['body_names'])]
    directory=OUT/'videos';directory.mkdir(exist_ok=True)
    writers={name:Video(directory/f'{name}_native.mp4',1280,422) for name in cases if name!='original'}
    comparison=Video(directory/'camera_moge2_vs_moge3.mp4',1280,844)
    history=Video(directory/'original_vs_camera_moge3.mp4',1280,844)
    renderer=pyrender.OffscreenRenderer(960,540)
    reference_camera=track0['camera_T_world'][200]
    original_points=trimesh.util.concatenate([m for _,m in object_parts(track0,200,parts,fk,design)]).vertices
    center=(np.percentile(original_points,1,axis=0)+np.percentile(original_points,99,axis=0))/2
    radius=max(.12,float(np.ptp(original_points,axis=0).max())*1.2)
    labels={'original':'Original camera | native HaWoR', 'moge2_control':'MoGe-2 camera | rerun native HaWoR', 'moge3':'MoGe-3 camera | rerun native HaWoR'}
    metrics={name:[] for name in cases}
    for k,f in enumerate(ids):
        f=int(f)
        source=cv2.imread(str(ROOT/f'runs/hoi_method_comparison/pointmaps/{f:06d}.png'))
        overlays,views={},{}
        for name,case in cases.items():
            hand,track=case['hands'],case['track'];K=hand['camera_K'][k]
            np.testing.assert_allclose(K,track['camera_K'],atol=1e-4)
            posed=object_parts(track,f,parts,fk,design)
            obj=trimesh.util.concatenate([m for _,m in posed])
            human=hand_meshes(hand,k)
            meshes=human+[obj]
            renderer.viewport_width,renderer.viewport_height=960,540
            rgb,depth,seg=visible_scene(meshes,K,renderer)
            overlay=source.copy();visible=depth>0
            overlay[visible]=(.5*source[visible]+.5*rgb[visible]).astype('uint8')
            # Shared CAD world and reference viewing camera. Each branch has a
            # genuinely re-estimated world->camera extrinsic, so undo it first.
            transform=reference_camera@np.linalg.inv(track['camera_T_world'][f])
            worldview=[]
            for s,mesh in enumerate(meshes):
                clone=mesh.copy();clone.apply_transform(transform);clone.visual.vertex_colors=COLORS[s];worldview.append(clone)
            renderer.viewport_width,renderer.viewport_height=640,360
            view=render_meshes(worldview,renderer,yaw=-20,center=center,radius=radius)
            overlays[name]=title(overlay,labels[name]+f' | {f}',f'f={K[0,0]:.3f}px | no extra pointmap translation')
            views[name]=title(view,'Shared fixed view | native hands + CAD','Same CAD world | camera-dependent steps rerun' if name!='original' else 'Original frozen stand trajectory')
            if name in writers:
                standalone=np.hstack([overlays[name],views[name]]);writers[name].add(standalone)
                if f in [100,150,170,200,250,300,324]:cv2.imwrite(str(directory/f'{name}_{f:06d}.jpg'),standalone)
            row={'source_frame':f}
            for s,side in enumerate(['left','right']):
                tips=hand['joints_camera_m'][k,s,[4,8,12,16,20]]
                body='base' if s==0 else 'tray'
                bodymesh=trimesh.util.concatenate([m for n,m in posed if n==body])
                _,distance,_=trimesh.proximity.closest_point(bodymesh,tips)
                vertices=hand['vertices_camera_m'][k,s]
                sample=np.concatenate([vertices,vertices[hand[f'faces_{side}']].mean(1)])
                penetration=np.full(len(sample),-.1)
                for field,T in case['sdf_fields']:
                    points=trimesh.transform_points(sample,T[k]);lo,hi,grid=field['lo'],field['hi'],field['sdf_m']
                    coords=(points-lo)/(hi-lo)*(np.array(grid.shape[::-1])-1)
                    sdf=map_coordinates(grid,coords[:,::-1].T,order=1,mode='nearest')
                    penetration=np.maximum(penetration,sdf-np.linalg.norm(points-np.clip(points,lo,hi),axis=-1))
                joints=hand['joints_camera_m'][k,s];proj=joints@K.T;proj=proj[:,:2]/proj[:,2:]
                obs=observation['image_xy_px'][f,s]
                good=np.isfinite(obs).all(-1)&(obs[:,0]>=0)&(obs[:,0]<960)&(obs[:,1]>=0)&(obs[:,1]<540)
                if observation['hand_identity_ambiguous'][f]:good[:]=False
                row[side]={'tip_contact_mm':float((distance.min() if s==0 else distance[:2].mean())*1000),
                           'sampled_penetration_mm':float(max(0.,penetration.max())*1000),
                           'keypoint_disagreement_px':np.linalg.norm(proj[good]-obs[good],axis=-1).tolist()}
            metrics[name].append(row)
        comparison.add(np.vstack([np.hstack([overlays[n] for n in ['moge2_control','moge3']]),np.hstack([views[n] for n in ['moge2_control','moge3']])]))
        original_vs_new=np.vstack([np.hstack([overlays[n] for n in ['original','moge3']]),np.hstack([views[n] for n in ['original','moge3']])])
        history.add(original_vs_new)
        if f in [100,150,170,200,250,300,324]:cv2.imwrite(str(directory/f'original_vs_new_{f:06d}.jpg'),original_vs_new)
        if k%30==0:print('render/audit',f,flush=True)
    for writer in writers.values():writer.close()
    comparison.close();history.close();renderer.delete()
    summary={}
    for name,case in cases.items():
        track=case['track'];heldout=[]
        for key in annotations['heldout_validation_keyframes']:
            f=key['frame'];world=feature_points(track['object_joint_q_rad'][f,:2],design,annotations['features'])
            B=track['camera_T_world'][f];xyz=trimesh.transform_points(world,B)
            proj=xyz@track['camera_K'].T;uv=proj[:,:2]/proj[:,2:]
            for feature,xy in key['points'].items():heldout.append({'frame':f,'feature':feature,'error_px':float(np.linalg.norm(uv[feature_names.index(feature)]-xy))})
        summary[name]={'focal_px':float(track['camera_K'][0,0]),'heldout_features':heldout,
            'heldout_median_p95_px':np.percentile([r['error_px'] for r in heldout],[50,95]).tolist(),
            'base_world_span_mm':(np.ptp(track['base_pose_world'][ids,:3],axis=0)*1000).tolist(),
            'hands':{}}
        for side in ['left','right']:
            rr=[r[side] for r in metrics[name]]
            errors=[e for r in rr for e in r['keypoint_disagreement_px']]
            summary[name]['hands'][side]={'tip_contact_mm_median_p95':np.percentile([r['tip_contact_mm'] for r in rr],[50,95]).tolist(),
                'sampled_penetration_mm_max':max(r['sampled_penetration_mm'] for r in rr),
                'keypoint_disagreement_px_median_p95':np.percentile(errors,[50,95]).tolist() if errors else None}
    control_q=cases['moge2_control']['track']['object_joint_q_rad'][ids,:2]
    new_q=cases['moge3']['track']['object_joint_q_rad'][ids,:2]
    qdiff=np.abs(np.rad2deg(new_q-control_q))
    checks={}
    for path in sorted(directory.glob('*.mp4')):
        with av.open(str(path)) as file:
            stream=file.streams.video[0];previous=None;count=0
            for frame in file.decode(video=0):
                assert frame.pts is not None and (previous is None or frame.pts>previous)
                previous=frame.pts;count+=1
            assert count==245 and float(stream.average_rate)==30
            checks[path.name]={'frames':count,'fps':30,'size_wh':[stream.width,stream.height],'sha256':sha(path)}
    assert len(checks)==4
    assert verify_refs(frozen_cfg)==integrity
    hand_changes={}
    for before,after in [('original','moge2_control'),('moge2_control','moge3')]:
        a,b=cases[before]['hands'],cases[after]['hands'];change={}
        for s,side in enumerate(['left','right']):
            delta=np.linalg.norm(a['vertices_camera_m'][:,s]-b['vertices_camera_m'][:,s],axis=-1)*1000
            ra,rb=a[f'{side}_rotmat_canonical_right'],b[f'{side}_rotmat_canonical_right']
            relative=np.asarray(rb,float)@np.asarray(ra,float).swapaxes(-1,-2)
            angle=np.rad2deg(Rotation.from_matrix(relative.reshape(-1,3,3)).magnitude()).reshape(relative.shape[:-2])
            change[side]={'vertex_difference_mm_p50_p95_max':np.percentile(delta,[50,95,100]).tolist(),
                          'finger_rotation_difference_deg_p50_p95_max':np.percentile(angle[:,1:],[50,95,100]).tolist()}
        hand_changes[f'{before}_to_{after}']=change
    slam_summary={}
    for name,path in [('original',ROOT/'runs/articulated_temporal_reprocess/hawor'),
                      ('moge2_control',OUT/'moge2_control/hawor'),('moge3',OUT/'moge3/hawor')]:
        slam=np.load(path/'SLAM/hawor_slam_w_scale_0_410.npz')
        slam_summary[name]={'img_focal':float(slam['img_focal']),'metric_scale_estimate':float(slam['scale']),
                            'keyframes':len(slam['tstamp'])}
    report={'summary':summary,'per_frame':metrics,'joint_difference_new_vs_control_deg_p50_p95_max':np.percentile(qdiff,[50,95,100],axis=0).tolist(),
        'native_hand_changes':hand_changes,'slam':slam_summary,
        'videos':checks,'frozen_references':integrity,'extra_pointmap_translation':False,
        'limitations':['Estimates, not measured camera/depth truth. Native hand meshes are not collision-optimized.',
            'Base is fixed by the CAD calibration model, not independently measured as stationary.',
            'Five held-out manual features on one frame provide limited independent evidence.',
            'Tip contact and finite SDF sampling are diagnostics, not physical contact ground truth.',
            'Rebuilt2D/CAD pipeline is matched across camera controls; incremental historical caches are not reproduced bit-for-bit.']}
    save(OUT/'validation.json',report)
    print(json.dumps({'summary':summary,'videos':checks},indent=2))


if __name__=='__main__':main()
