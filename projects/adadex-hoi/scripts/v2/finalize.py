"""Validate the actual full-frame outputs and package requested deliverables."""
from common import *
import json,hashlib,zipfile,subprocess,difflib
import av,numpy as np,torch

def sha(p):return hashlib.file_digest(Path(p).open('rb'),'sha256').hexdigest()
def main():
 expected=np.arange(80,325);validation={};methods={}
 for label,name in [('object_replacement','do_as_i_do_sam3d_fastsam3d_vs_previous.mp4'),('adadex_standalone','adadex_reconstruction.mp4')]:
  p=OUT/'videos'/name;times=[];sizes=set()
  with av.open(str(p)) as c:
   rate=float(c.streams.video[0].average_rate)
   for frame in c.decode(video=0):times.append(float(frame.time));sizes.add((frame.width,frame.height))
  assert len(times)==245 and rate==30 and sizes=={(1280,844)}
  assert all(b>a for a,b in zip(times,times[1:]))
  validation[label]={'path':str(p),'frames':len(times),'fps':rate,'duration_s':len(times)/rate,'width':1280,'height':844,'all_frames_decoded':True,'timestamps_strictly_increasing':True,'sha256':sha(p)}
 fast=np.load(OUT/'fastsam3d/poses_camera.npz');ada=np.load(OUT/'adadex/object/poses_camera.npz');hands=np.load(OUT/'adadex/hands/hands_aligned.npz');initial=np.load(ROOT/'runs/dyn_stage1/hands_stage1.npz')
 for z in [fast,ada,hands]:np.testing.assert_array_equal(z['frame_indices'],expected)
 for z,key in [(fast,'camera_T_object'),(ada,'object_T_camera')]:
  poses=z[key];assert np.isfinite(poses).all();np.testing.assert_allclose(poses[:,3,:],np.broadcast_to([0,0,0,1],(245,4)),atol=1e-6)
  R=poses[:,:3,:3];np.testing.assert_allclose(R.transpose(0,2,1)@R,np.broadcast_to(np.eye(3),(245,3,3)),atol=2e-5)
 for key in ['hand_pose','betas','global_orient']:np.testing.assert_array_equal(hands[key],initial[key])
 assert np.isfinite(hands['vertices_camera_m']).all();step=np.linalg.norm(hands['depth_alignment_step_m'],axis=-1);assert step.max()<.100001
 files=sorted((OUT/'fastsam3d/per_frame').glob('*.pt'));assert len(files)==244
 np.testing.assert_array_equal(np.array([int(p.stem) for p in files]),np.arange(81,325));samplecounts=[];times=[]
 for p in files:
  r=torch.load(p,map_location='cpu',weights_only=False);assert np.isfinite(r['translation'].numpy()).all();times.append(float(r['frame_time_s']))
  sfile=OUT/'fastsam3d'/f'frame_{int(p.stem):06d}_samples.pt';s=torch.load(sfile,map_location='cpu',weights_only=False);samplecounts.append(s['num_samples']);assert s['num_samples']==3
 world=np.load(OUT/'adadex/scene_world.npz');W=world['world_T_camera'];np.testing.assert_allclose(world['world_T_object'],W[None]@ada['object_T_camera'],atol=1e-7);np.testing.assert_allclose(world['hand_vertices_world_m'],hands['vertices_camera_m']@W[:3,:3].T+W[:3,3],atol=1e-7)
 snapshot=OLD/'runs/phone_stand_task_v1/snapshot';manifest=json.loads((snapshot/'manifest.json').read_text());bad=[r['file'] for r in manifest['files'] if sha(snapshot/r['file'])!=r['sha256']];assert not bad
 methods['fastsam3d']=json.loads((OUT/'fastsam3d/review_metrics.json').read_text());methods['adadex']=json.loads((OUT/'adadex/review_metrics.json').read_text())
 summary={'date':'2026-11-14','status':'completed_requested_videos','source_frames':[80,324],'videos':validation,'fastsam3d':{'real_predictions':244,'initial_SAM3D_pose':1,'pose_samples_per_prediction':3,'euler_steps':25,'frame_time_s_mean':float(np.mean(times)),'frame_time_s_total':float(np.sum(times)),'shape_mesh':'actual full generated SAM3D mesh','rendering_proxy_faces':60000,'render_proxy_validation':json.loads((OUT/'renderer_validation.json').read_text()),'old_object_mesh_or_trajectory_used_for_new_branch':False,'old_hand_fit_retained_for_controlled_object_replacement':True},'adadex':{'real_object_pose_frames':245,'real_hand_frames':245,'old_CAD_or_object_motion_used':False,'input_is_monocular_RGB_adaptation':True,'whole_object_rigid':True,'official_author_code_not_available':True,'paper_method_scope':'HOI reconstruction only; original WiLoR/Dyn root stage adapter + fixed-pose 3-step translation alignment + SAM3D and FoundationPose++/Kalman + first-frame GeoCalib/RANSAC'},'geometry_checks':{'hand_pose_shape_orientation_fixed_during_depth':True,'maximum_ray_update_m':float(step.max()),'world_transform_consistent_for_both_hands_and_object':True,'poses_finite_and_rotations_orthogonal':True},'frozen_baseline':{'checked':len(manifest['files']),'mismatches':bad},'object_mask_iou_median':{'previous':methods['fastsam3d']['old_object_mask_iou_median'],'fastsam3d':methods['fastsam3d']['fastsam3d_object_mask_iou_median'],'adadex':methods['adadex']['object_visible_mask_iou_median']},'metrics_caution':'Observation agreement, not independent 3D accuracy. Masks and geometry sources participate in these methods.','remaining_limitations':['The phone stand is articulated, while these direct whole-object methods assume one rigid mesh. Unfolding failures are shown without CAD replacement.','Depth and intrinsics are monocular estimates, not sensor calibration.','Fast full clip uses 3 candidates rather than official driver25; separate25-candidate pilot retained.','AdaDex authors code is not public; this is a documented paper-guided RGB implementation and stage1 adapter, not bitwise official reproduction.']}
 (OUT/'validation.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2))
 env=OUT/'environment';env.mkdir(exist_ok=True)
 (env/'object_resolved.txt').write_text(subprocess.check_output(['uv','pip','freeze','--python',str(ROOT/'.venv-object/bin/python')],text=True))
 original=OLD/'third_party/do-as-i-do/reconstruction/modules/Fast-SAM3D/track_object.py';modified=ROOT/'third_party/Fast-SAM3D/track_object.py'
 patch=''.join(difflib.unified_diff(original.read_text().splitlines(True),modified.read_text().splitlines(True),fromfile='upstream/track_object.py',tofile='local/track_object.py'));(env/'Fast-SAM3D.patch').write_text(patch)
 (env/'source_hashes.json').write_text(json.dumps({'FastSAM3D_upstream_commit':'823d4784dbf73a9a58ca8b2384dee1eaf8fc1c6b','FastSAM3D_upstream_script_sha256':sha(original),'FastSAM3D_local_script_sha256':sha(modified),'scripts':{str(p.relative_to(ROOT)):sha(p) for p in (ROOT/'scripts/v2').glob('*.py')},'identity':json.loads((OUT/'fastsam3d/execution_identity.json').read_text())},indent=2))
 files=[OUT/'validation.json',OUT/'README.md',ROOT/'scripts/object_runtime.sh',ROOT/'scripts/align_depth.py',ROOT/'scripts/run_dyn_stage1.py',ROOT/'scripts/infer_wilor.py',*list((ROOT/'scripts/v2').glob('*.py')),*list((ROOT/'scripts/v2').glob('*.sh')),*list(env.glob('*')),*list((OUT/'videos').glob('*'))]
 for path in ['adadex/sam3d_reference/cache_provenance.json','adadex/sam3d_reference/report.json','adadex/object/report.json','adadex/object/poses_camera.npz','adadex/object/mesh_metric_centered.obj','adadex/hands/report.json','adadex/hands/hands_aligned.npz','adadex/world_alignment.json','adadex/gravity_first_frame.json','adadex/scene_world.npz','adadex/review_metrics.json','fastsam3d/object_branch_report.json','fastsam3d/review_metrics.json','fastsam3d/execution.json','fastsam3d/execution_identity.json','fastsam3d/poses_camera.npz','inputs/motion_stats.json','input_manifest.json','renderer_validation.json','camera_conversion_validation.json','inputs/video_segmentation/masks/frame_000080_masks/stand/stand.glb','inputs/video_segmentation/masks/frame_000080_masks/layout.json']:
  files.append(OUT/path)
 results=ROOT/'results';results.mkdir(exist_ok=True);archive=results/'hoi_methods_v2.zip'
 with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED,compresslevel=5) as z:
  for p in sorted(set(files)):
   if p.is_file():z.write(p,p.relative_to(ROOT))
 with zipfile.ZipFile(archive) as z:assert z.testzip() is None
 print(json.dumps({'videos':validation,'frozen_files_verified':len(manifest['files']),'zip':str(archive),'zip_bytes':archive.stat().st_size,'diagnostic_iou':summary['object_mask_iou_median']},ensure_ascii=False,indent=2))
if __name__=='__main__':main()
