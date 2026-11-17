"""Camera-estimator replacement with isolated, camera-dependent reconstruction.

Reuses RGB detector/masks/TAPIR observations, never old camera-dependent meshes,
SLAM, CAD calibration or fitted3D outputs. No pointmap object translation stage.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'runs/moge3_camera_replacement'
sys.path.insert(0,str(ROOT/'scripts'))
from evaluate_moge3_depths import sha, save, verify_refs


def prepare_control():
    old=ROOT/'runs/oblique_reconstruction/depth'
    manifest=json.loads((old/'manifest.json').read_text())
    folder=OUT/'camera_moge2_control';folder.mkdir(exist_ok=True)
    estimates=folder/'camera_estimates.npz'
    if not estimates.exists():
        ids=manifest['processed_frames']
        K=np.array([manifest['frames'][str(f)]['intrinsics_opencv_px'] for f in ids])
        np.savez_compressed(estimates,frame_indices=ids,intrinsics_opencv_px=K)
    path=folder/'camera_config.json'
    save(path,{'model':'MoGe-2','selected_constant_focal_px':757.166,
               'camera_K_opencv':[[757.166,0,479.5],[0,757.166,269.5],[0,0,1]],
               'camera_estimates_npz':str(estimates),'camera_estimates_sha256':sha(estimates),
               'source':'Original138-frame inference cache and selected constantK; unchanged camera control',
               'extra_object_translation_alignment':False})
    return path


def branch(name,camera_path):
    folder=OUT/name;folder.mkdir(exist_ok=True)
    logs=folder/'logs';logs.mkdir(exist_ok=True)
    config=json.loads(camera_path.read_text())
    statepath=folder/'stages.json'
    state=json.loads(statepath.read_text()) if statepath.exists() else {'camera_config_sha256':sha(camera_path),'stages':{}}
    assert state['camera_config_sha256']==sha(camera_path)
    env=os.environ.copy();env.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='4',PYOPENGL_PLATFORM='egl',
        LD_LIBRARY_PATH=str(ROOT/'.cuda-build/lib')+':'+env.get('LD_LIBRARY_PATH',''),
        PYTHONPATH=str(ROOT/'src')+':'+env.get('PYTHONPATH',''))
    vision=str(ROOT/'.venv/bin/python');hawor=str(ROOT/'.venv-hawor/bin/python')
    def run(stage,cmd,outputs):
        cmd=[str(x) for x in cmd];outputs=[Path(x) for x in outputs]
        if stage in state['stages']:
            prior=state['stages'][stage]
            assert prior['command']==cmd
            assert all(p.exists() and sha(p)==prior['outputs'][str(p)] for p in outputs),stage
            print(name,stage,'verified cached stage',flush=True);return
        print(name,stage,'starting',flush=True);start=time.monotonic()
        with (logs/f'{stage}.log').open('w') as stream:
            result=subprocess.run(cmd,cwd=ROOT,env=env,stdout=stream,stderr=subprocess.STDOUT)
        if result.returncode:
            print((logs/f'{stage}.log').read_text()[-5000:],flush=True)
            raise RuntimeError(f'{name}/{stage} failed; inspect log')
        assert all(p.exists() for p in outputs),stage
        state['stages'][stage]={'command':cmd,'seconds':time.monotonic()-start,
                                'outputs':{str(p):sha(p) for p in outputs}}
        save(statepath,state);print(name,stage,'completed',flush=True)

    hdir=folder/'hawor';hdir.mkdir(exist_ok=True)
    images=hdir/'extracted_images'
    if not images.exists():images.symlink_to(ROOT/'runs/articulated_temporal_reprocess/hawor/extracted_images',target_is_directory=True)
    tdir=hdir/'tracks_0_410';tdir.mkdir(exist_ok=True)
    detector=ROOT/'runs/articulated_temporal_reprocess/hawor/tracks_0_410/model_tracks.npy'
    if not (tdir/'model_tracks.npy').exists():shutil.copy2(detector,tdir/'model_tracks.npy')
    assert sha(tdir/'model_tracks.npy')==sha(detector)
    for stage,outputs in [
        ('inference',[tdir/'frame_chunks_all.npy',tdir/'mesh_model_masks.npy']),
        ('slam',[hdir/'SLAM/hawor_slam_w_scale_0_410.npz']),
        ('infiller',[hdir/'infiller_result.pt']),
        ('export',[hdir/'upstream_meshes_camera.npz',hdir/'hand_meshes_camera.npz'])]:
        run('hawor_'+stage,[hawor,ROOT/'scripts/run_hawor_chain.py',stage,'--output',hdir,'--camera-config',camera_path],outputs)

    ann=json.loads((ROOT/'configs/phone_stand_oblique_annotations.json').read_text())
    ann['camera_K']=config['camera_K_opencv']
    ann['camera_status']=f"Shared fixedK estimated by {config['model']}; camera-only replacement, not calibration"
    annotations=folder/'annotations.json';save(annotations,ann)
    initial=folder/'object_initial/object_track.npz'
    run('cad_calibration_lk',[vision,'-m','bench2dex2.articulated_feature_fit','--video',ROOT/'data/raw/phone_stand_oblique.mov','--annotations',annotations,
        '--asset',ROOT/'assets/phone_stand_v5','--output',initial],[initial,initial.with_suffix('.json')])
    preliminary=folder/'object_preliminary'
    run('cad_tapir_preliminary',[vision,ROOT/'scripts/fit_articulated_tapir.py','--hands',hdir/'hand_meshes_camera.npz','--object-track',initial,'--output',preliminary],
        [preliminary/'object_track.npz',preliminary/'associations.json'])
    def scene(label,track):
        path=folder/f'{label}_scene.json'
        payload=json.loads((ROOT/'runs/articulated_temporal_reprocess/final_scene.json').read_text())
        payload.update(object_track=str(track),annotations=str(annotations),mano_raw=str(hdir/'hand_meshes_camera.npz'),
                       output_root=str(folder/label),asset_sdf=str(folder/label/'asset_sdf'),camera_mismatch='error')
        save(path,payload);return path
    def constraints(label,sc):
        run(label+'_sdf',[vision,ROOT/'scripts/refresh_articulated_constraints.py','--scene-config',sc],[folder/label/'asset_sdf/transforms.npz'])
        run(label+'_targets',[vision,ROOT/'scripts/prepare_mesh_contact_targets.py','--scene-config',sc],[folder/label/'contact_targets.npz'])
    shared=['--collision-margin','.001','--left-accel-weight','10','--left-speed-weight','.1','--pose-accel-weight','10',
        '--pose-speed-weight','.5','--left-root-max-deg','20','--left-keypoint-weight','.25','--left-silhouette-weight','5',
        '--left-masks',ROOT/'runs/official_components_reprocess/sam3/masks.npz',
        '--observation-masks',ROOT/'runs/official_components_reprocess/sam3/masks.npz','--iterations','700','--seed','2026']
    first=scene('first_fit',preliminary/'object_track.npz');constraints('first_fit',first)
    firsthands=folder/'first_fit/refined/hand_meshes_camera.npz'
    run('first_hand_fit',[vision,ROOT/'scripts/refine_hawor_mesh.py','--scene-config',first,'--output',firsthands.parent,
        '--collision-weight','15','--contact-weight','.3',*shared],[firsthands])
    finalobj=folder/'object_final'
    run('cad_tapir_final',[vision,ROOT/'scripts/fit_articulated_tapir.py','--hands',firsthands,'--object-track',initial,'--output',finalobj],
        [finalobj/'object_track.npz',finalobj/'cad_projected_tracks.npz'])
    init=folder/'contact_initialized.npz'
    run('contact_initialization',[vision,ROOT/'scripts/initialize_contact_shift.py','--hands',firsthands,
        '--proposal',finalobj/'contact_translation_proposal.npz','--output',init],[init])
    final=scene('final',finalobj/'object_track.npz');constraints('final',final)
    finalhands=folder/'final/refined/hand_meshes_camera.npz'
    run('final_hand_fit',[vision,ROOT/'scripts/refine_hawor_mesh.py','--scene-config',final,'--initialize',init,
        '--output',finalhands.parent,'--collision-weight','20','--contact-weight','.8',*shared],[finalhands])
    save(folder/'execution.json',{'camera':config,'camera_dependent_stages_rerun':list(state['stages']),
        'reused_camera_independent_inputs':{'RGB':'same410 extracted frames','detector_boxes_sha256':sha(detector),
        'sam3_masks':str(ROOT/'runs/official_components_reprocess/sam3/masks.npz'),
        'bootstapir_tracks':str(ROOT/'runs/official_components_reprocess/bootstapir/tracks.npz'),
        'CAD':'same v5 body-local geometry and SDF fields; transforms recomputed'},
        'extra_pointmap_translation':False,'sam3d_in_this_CAD_branch':False,
        'preliminary_stage':'TAPIR association/contact fit with newly exported adapter, then first fit/final TAPIR/contact fit. Identical recipe for both camera controls; not a byte-for-byte replay of incremental historical caches.'})


def main():
    p=argparse.ArgumentParser();p.add_argument('--branches',default='moge3,moge2_control');a=p.parse_args()
    OUT.mkdir(exist_ok=True)
    frozen_config=json.loads((ROOT/'runs/moge3_depth_comparison/experiment_config.json').read_text())
    before=verify_refs(frozen_config)
    control=prepare_control()
    for name in a.branches.split(','):
        assert name in ['moge3','moge2_control']
        branch(name,OUT/'camera/camera_config.json' if name=='moge3' else control)
    after=verify_refs(frozen_config);assert before==after
    save(OUT/'frozen_integrity.json',{'before':before,'after':after,'unchanged':True})


if __name__=='__main__':main()
