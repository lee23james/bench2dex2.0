"""Freeze accepted reconstruction, audit articulation/contact, replay in MuJoCo.

Contact labels are automatic model-derived candidates. Kinematic playback and
virtual joint-servo tracking are distinct from physical hand-driven validation.
"""
import argparse, csv, hashlib, importlib.util, json, os, shutil, sys
sys.dont_write_bytecode=True
from pathlib import Path
os.environ.setdefault('MUJOCO_GL','egl')
import av,cv2,numpy as np,trimesh
from scipy.spatial.transform import Rotation
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'runs/phone_stand_task_v1';SNAP=OUT/'snapshot'
sys.path.insert(0,str(ROOT/'scripts'))
def base_transform(pose):
 T=np.eye(4);T[:3,:3]=Rotation.from_quat(pose[3:7]).as_matrix();T[:3,3]=pose[:3];return T
def load_parts(asset):
 import xml.etree.ElementTree as ET
 root=ET.parse(asset/'generated/phone_stand.xml').getroot();defs={m.get('name'):asset/'generated/meshes'/m.get('file') for m in root.findall('./asset/mesh')};parts=[]
 for body in root.findall('.//body'):
  for g in body.findall('geom'):
   if g.get('type')!='mesh' or g.get('group','0')=='3':continue
   mesh=trimesh.load(defs[g.get('mesh')],force='mesh',process=False)
   if g.get('pos'):mesh.apply_translation(np.fromstring(g.get('pos'),sep=' '))
   parts.append({'body':body.get('name'),'mesh':mesh})
 return parts

def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(4*1024*1024),b''):h.update(b)
 return h.hexdigest()
def write(path,x):Path(path).write_text(json.dumps(x,indent=2,ensure_ascii=False))
def verify():
 manifest=json.loads((SNAP/'manifest.json').read_text())
 for r in manifest['files']:assert sha(SNAP/r['file'])==r['sha256'],r['file']
 return manifest
def freeze():
 if (SNAP/'manifest.json').exists():verify();print('Existing frozen snapshot verified');return
 assert not SNAP.exists(),'Incomplete snapshot exists; inspect before retrying'
 SNAP.mkdir(parents=True)
 sources={
  'hands.npz':'runs/articulated_temporal_reprocess/final/refined/hand_meshes_camera.npz',
  'object_track.npz':'runs/articulated_temporal_reprocess/object_final/object_track.npz',
  'source.mov':'data/raw/phone_stand_oblique.mov',
  'scene.json':'runs/articulated_temporal_reprocess/final_scene.json',
  'annotations.json':'configs/phone_stand_oblique_annotations.json',
  'masks.npz':'runs/official_components_reprocess/sam3/masks.npz',
  'part_tracks.npz':'runs/articulated_temporal_reprocess/object_final/cad_projected_tracks.npz',
  'reconstruction_report.md':'runs/articulated_temporal_reprocess/README.md',
  'geometry_audit.json':'runs/articulated_temporal_reprocess/final/dense_audit.json'}
 for dst,src in sources.items():shutil.copy2(ROOT/src,SNAP/dst)
 shutil.copytree(ROOT/'assets/phone_stand_v5/generated',SNAP/'asset/generated')
 for name in ['design.json','mechanism.py','PARAMETERS.md']:shutil.copy2(ROOT/'assets/phone_stand_v5'/name,SNAP/'asset'/name)
 files=[]
 for p in sorted(SNAP.rglob('*')):
  if p.is_file():files.append({'file':str(p.relative_to(SNAP)),'bytes':p.stat().st_size,'sha256':sha(p)});p.chmod(0o444)
 write(SNAP/'manifest.json',{'version':'phone_stand_reconstruction_v1','status':'user-accepted visual hand reconstruction; geometry/physics limitations retained','files':files})
 (SNAP/'manifest.json').chmod(0o444);verify();print('FROZEN',len(files),'files',flush=True)
def load():
 verify();h=np.load(SNAP/'hands.npz');o=np.load(SNAP/'object_track.npz');d=json.loads((SNAP/'asset/design.json').read_text());spec=importlib.util.spec_from_file_location('frozen_fk',SNAP/'asset/mechanism.py');fk=importlib.util.module_from_spec(spec);spec.loader.exec_module(fk);return h,o,d,fk
def spans(flag):
 flag=np.asarray(flag,bool);edges=np.diff(np.r_[False,flag,False].astype(int));return list(zip(np.flatnonzero(edges==1),np.flatnonzero(edges==-1)-1))
def analyze():
 h,o,d,fk=load();ids=h['frame_indices'];time=h['timestamp_s'];dt=np.diff(time);q=o['object_joint_q_rad'][ids,:2];vel=np.gradient(q,time,axis=0);acc=np.gradient(vel,time,axis=0)
 limits=np.deg2rad([d['kinematics']['lower_opening_limit_deg'],d['kinematics']['upper_opening_limit_deg']]);track=np.load(SNAP/'part_tracks.npz')
 metrics={'source_frames':ids.tolist(),'units':{'angles':'radian','time':'source seconds'},'monotonic_timestamps':bool((dt>0).all()),'finite_main_joints':bool(np.isfinite(q).all()),'joint_limit_violations':int(((q<0)|(q>limits)).sum()),'angle_range_deg':np.rad2deg(np.stack([q.min(0),q.max(0)])).tolist(),'joint_step_deg_p95_max':np.percentile(np.abs(np.rad2deg(np.diff(q,axis=0))),[95,100],axis=0).tolist(),'velocity_deg_s_p95_max':np.percentile(np.abs(np.rad2deg(vel)),[95,100],axis=0).tolist(),'acceleration_deg_s2_p95_max':np.percentile(np.abs(np.rad2deg(acc)),[95,100],axis=0).tolist(),'base_translation_span_m':np.ptp(o['base_pose_world'][ids,:3],axis=0).tolist(),'base_status':'Fixed base is a reconstruction assumption, not an independent observed stability result','unknown_hook_frames':int(np.isnan(o['object_joint_q_rad'][ids,2:]).any(1).sum()),'hooks_in_replay':'Locked at nominal 0 radians; not recovered from video','part_residuals':{}}
 for name in ['base','arm','tray']:
  sel=track['body_names']==name;err=np.linalg.norm(track['observed_xy_px'][sel]-track['projected_xy_px'][sel],axis=-1);visible=track['visibility'][sel];v=err[visible];metrics['part_residuals'][name]={'visible_observations':int(visible.sum()),'median_p95_px':np.percentile(v,[50,95]).tolist()}
 # Recompute held-out named-feature projections from CURRENT FK, not stale fields.
 ann=json.loads((SNAP/'annotations.json').read_text());pivot=[d['parameters']['pivot_x'],0,d['dimensions_m']['lower_pivot_height']];held=[]
 for key in ann.get('heldout_validation_keyframes',[]):
  f=key['frame'];poses=fk.pose_transforms(d,pivot,*np.rad2deg(np.nan_to_num(o['object_joint_q_rad'][f])));B=o['camera_T_world'][f]@base_transform(o['base_pose_world'][f]);errors={}
  for name,xy in key['points'].items():
   item=ann['features'][name];x=(B@poses[item['body']]@np.r_[item['local_xyz_m'],1])[:3];uv=o['camera_K']@x;errors[name]=float(np.linalg.norm(uv[:2]/uv[2]-xy))
  held.append({'source_frame':f,'feature_errors_px':errors,'in_delivered_action':bool(f in ids)})
 metrics['heldout_manual_features']=held;metrics['verdict']='Conditional reference candidate; two-axis motion can be replayed. Visibility, geometry and contact remain estimated.'
 write(OUT/'trajectory_audit.json',metrics)
 parts=load_parts(SNAP/'asset');names=['base','arm','tray'];meshes={n:trimesh.util.concatenate([p['mesh'] for p in parts if p['body']==n]) for n in names};n=len(ids);distance=np.zeros((n,2,5,3));localtip=np.zeros((n,2,5,3,3));worldj=[]
 mask=np.load(SNAP/'masks.npz');masks=mask['masks'];lookup={int(f):k for k,f in enumerate(mask['frame_indices'])};visible_tip=np.zeros((n,2,5),bool)
 for k,f in enumerate(ids):
  poses=fk.pose_transforms(d,pivot,*np.rad2deg(np.nan_to_num(o['object_joint_q_rad'][f])));W=np.linalg.inv(o['camera_T_world'][f]);j=trimesh.transform_points(h['joints_camera_m'][k].reshape(-1,3),W).reshape(2,21,3);worldj.append(j)
  for s in range(2):
   tips=h['joints_camera_m'][k,s,[4,8,12,16,20]];uvw=tips@o['camera_K'].T;uv=uvw[:,:2]/uvw[:,2:3];xy=np.rint(uv).astype(int);inside=(xy[:,0]>=0)&(xy[:,0]<960)&(xy[:,1]>=0)&(xy[:,1]<540)
   if f in lookup:
    skin=cv2.dilate(masks[lookup[int(f)],s].astype('uint8'),np.ones((17,17),np.uint8));visible_tip[k,s,inside]=skin[xy[inside,1],xy[inside,0]]>0
   for b,name in enumerate(names):
    T=o['camera_T_world'][f]@base_transform(o['base_pose_world'][f])@poses[name];x=trimesh.transform_points(tips,np.linalg.inv(T));_,dist,_=trimesh.proximity.closest_point(meshes[name],x);distance[k,s,:,b]=dist;localtip[k,s,:,b]=x
  if k%60==0:print('contact audit',int(f),flush=True)
 speed=np.linalg.norm(np.gradient(localtip,time,axis=0),axis=-1);nearbody=distance.argmin(-1);events=[];candidate=np.zeros((n,2,5,3),bool)
 for s,side in enumerate(['left','right']):
  for finger,label in enumerate(['thumb','index','middle','ring','little']):
   for b,body in enumerate(names):
    active=False;flag=[]
    for k in range(n):
     active=bool(nearbody[k,s,finger]==b and distance[k,s,finger,b]<(0.010 if active else .006));flag.append(active)
    for start,end in spans(flag):
     if end-start+1<5:continue
     candidate[start:end+1,s,finger,b]=True;v=visible_tip[start:end+1,s,finger];ds=distance[start:end+1,s,finger,b];sp=speed[start:end+1,s,finger,b]
     events.append({'hand':side,'finger':label,'body':body,'start_frame':int(ids[start]),'end_frame':int(ids[end]),'start_s':float(time[start]),'end_s':float(time[end]),'median_surface_distance_mm':float(np.median(ds)*1000),'median_body_relative_speed_mm_s':float(np.median(sp)*1000),'visible_tip_fraction':float(v.mean()),'motion_label':'sliding_or_manipulating_candidate' if np.median(sp)>.05 else 'low_slip_contact_candidate','review_status':'automatic_candidate_requires_visual_review','confidence':'visible_geometry_candidate' if v.mean()>.6 else 'occluded_geometry_inference'})
 handphases=[]
 for s,side in enumerate(['left','right']):
  for b,body in enumerate(names):
   flag=candidate[:,s,:,b].any(1)
   for start,end in spans(flag):
    if end-start+1>=5:handphases.append({'hand':side,'body':body,'start_frame':int(ids[start]),'end_frame':int(ids[end]),'source':'union of sustained fingertip proximity candidates','review_status':'unconfirmed'})
 stages=[];moving=np.max(np.abs(np.rad2deg(vel)),1)>3
 for active,label in [(True,'articulation_motion'),(False,'approximately_holding')]:
  for st,en in spans(moving==active):stages.append({'start_frame':int(ids[st]),'end_frame':int(ids[en]),'label':label})
 write(OUT/'contact_annotations.json',{'schema':'bench2dex.contact_candidates.v1','thresholds':{'enter_distance_mm':6,'exit_distance_mm':10,'minimum_frames':5,'low_slip_threshold_mm_s':50},'finger_events':events,'hand_body_phases':handphases,'object_motion_stages':sorted(stages,key=lambda r:r['start_frame']),'limitations':['Frozen reconstruction was already fitted with contact hypotheses: these are not independent contact observations.','Nearest fingertip mesh locations only; palm/forearm contact not fully labeled.','Predicted masks only approximate visibility.','No force or physical contact ground truth.']})
 np.savez_compressed(OUT/'contact_samples.npz',frame_indices=ids,timestamp_s=time,distance_m=distance,body_relative_speed_m_s=speed,tip_visible=visible_tip,contact_candidate=candidate,body_names=np.array(names),world_joints_m=np.array(worldj))
 with (OUT/'contact_events.csv').open('w') as f:
  if events:w=csv.DictWriter(f,fieldnames=list(events[0]));w.writeheader();w.writerows(events)
 np.savez_compressed(OUT/'reference_motion.npz',frame_indices=ids,timestamp_s=time,joint_q_rad=q,joint_velocity_rad_s=vel,joint_acceleration_rad_s2=acc,joint_names=np.array(['lower_hinge','upper_hinge']),hooks_observed=np.zeros((n,2),bool))
 print('AUDITED',len(events),'finger events',flush=True)
def replay():
 import mujoco,xml.etree.ElementTree as ET
 h,o,d,fk=load();ids=h['frame_indices'];time=h['timestamp_s'];sim=OUT/'simulation';sim.mkdir(exist_ok=True);tree=ET.parse(SNAP/'asset/generated/phone_stand.xml');root=tree.getroot();root.find('compiler').set('meshdir','../snapshot/asset/generated/meshes')
 for kf in root.findall('keyframe'):root.remove(kf)
 # Fixed-base proxy for a supported stand; unknown hooks explicitly locked.
 base=root.find(".//body[@name='base']");base.remove(base.find('freejoint'));base.set('pos','0 0 0')
 for name in ['hook_left_hinge','hook_right_hinge']:
  for body in root.findall('.//body'):
   for j in body.findall('joint'):
    if j.get('name')==name:body.remove(j)
 actuator=ET.SubElement(root,'actuator')
 for name,force in [('lower_hinge',1.5),('upper_hinge',.6)]:ET.SubElement(actuator,'position',name=name+'_servo',joint=name,kp='40',kv='1.2',ctrllimited='true',ctrlrange='0 1.745329252',forcelimited='true',forcerange=f'-{force} {force}')
 ET.SubElement(root.find('visual'),'global',offwidth='960',offheight='540')
 tree.write(sim/'replay.xml');model=mujoco.MjModel.from_xml_path(str(sim/'replay.xml'));data=mujoco.MjData(model);q=o['object_joint_q_rad'][ids,:2];addresses=np.array([model.jnt_qposadr[mujoco.mj_name2id(model,mujoco.mjtObj.mjOBJ_JOINT,n)] for n in ['lower_hinge','upper_hinge']]);data.qpos[addresses]=q[0];mujoco.mj_forward(model,data)
 # FK equivalence between the simulation hierarchy and frozen reconstruction.
 maxerr=0.;pivot=[d['parameters']['pivot_x'],0,d['dimensions_m']['lower_pivot_height']]
 for k,f in enumerate(ids):
  data.qpos[addresses]=q[k];mujoco.mj_forward(model,data);poses=fk.pose_transforms(d,pivot,*np.rad2deg(np.nan_to_num(o['object_joint_q_rad'][f])))
  for name in ['base','arm','tray']:
   b=mujoco.mj_name2id(model,mujoco.mjtObj.mjOBJ_BODY,name);maxerr=max(maxerr,float(np.max(np.abs(data.xpos[b]-poses[name][:3,3]))),float(np.max(np.abs(data.xmat[b].reshape(3,3)-poses[name][:3,:3]))))
 assert maxerr<1e-6,maxerr
 mujoco.mj_resetData(model,data);data.qpos[addresses]=q[0];data.ctrl[:]=q[0];results=[]
 for k,t in enumerate(time-time[0]):
  while data.time<float(t)-1e-8:
   target=np.array([np.interp(data.time,time-time[0],q[:,j]) for j in range(2)]);data.ctrl[:]=target;mujoco.mj_step(model,data)
  results.append({'source_frame':int(ids[k]),'time_s':float(t),'q_rad':data.qpos[addresses].copy().tolist(),'target_rad':q[k].tolist(),'actuator_force_nm':data.actuator_force.copy().tolist(),'contact_count':int(data.ncon),'maximum_collision_proxy_overlap_mm':float(max([0.]+[-c.dist*1000 for c in data.contact]))})
 actual=np.array([r['q_rad'] for r in results]);error=np.rad2deg(actual-q);report={'mujoco_version':mujoco.__version__,'frames':len(ids),'fk_max_abs_error':maxerr,'kinematic_replay':'Reference q assigned then mj_forward; hand skeleton is non-colliding visualization','dynamic_probe':'Fixed base + virtual position servos; not hand-driven or robot-executable validation','hook_assumption':'Both fixed at nominal zero','dynamic_error_deg_rmse':np.sqrt((error**2).mean(0)).tolist(),'dynamic_error_deg_p95_max':np.percentile(np.abs(error),[95,100],axis=0).tolist(),'max_proxy_overlap_mm':max(r['maximum_collision_proxy_overlap_mm'] for r in results),'physics_parameters':'Masses, friction and torque limits are estimates','records':results};write(sim/'dynamic_probe.json',report)
 np.savez_compressed(sim/'dynamic_probe.npz',frame_indices=ids,q_target=q,q_actual=actual,error_deg=error)
 renderer=mujoco.Renderer(model,height=540,width=960);cam=mujoco.MjvCamera();cam.lookat[:]=[.065,0,.075];cam.distance=.42;cam.azimuth=125;cam.elevation=-22;opt=mujoco.MjvOption();opt.geomgroup[3]=0
 contacts=np.load(OUT/'contact_samples.npz');annotations=json.loads((OUT/'contact_annotations.json').read_text());cap=cv2.VideoCapture(str(SNAP/'source.mov'));frames=[]
 while True:
  ok,im=cap.read()
  if not ok:break
  frames.append(im)
 bones=[(0,1),(1,2),(2,3),(3,4),(0,5),(5,6),(6,7),(7,8),(0,9),(9,10),(10,11),(11,12),(0,13),(13,14),(14,15),(15,16),(0,17),(17,18),(18,19),(19,20)]
 with av.open(str(OUT/'simulation_replay.mp4'),'w') as writer:
  stream=writer.add_stream('libx264',rate=30);stream.width=1920;stream.height=540;stream.pix_fmt='yuv420p'
  for k,f in enumerate(ids):
   data.qpos[addresses]=q[k];data.qvel[:]=0;mujoco.mj_forward(model,data);renderer.update_scene(data,camera=cam,scene_option=opt)
   for s,color in enumerate([[.95,.65,.2,.85],[.3,.5,.95,.85]]):
    joints=contacts['world_joints_m'][k,s]
    for a,b in bones:
     g=renderer.scene.geoms[renderer.scene.ngeom];mujoco.mjv_initGeom(g,mujoco.mjtGeom.mjGEOM_CAPSULE,np.zeros(3),np.zeros(3),np.eye(3).ravel(),np.array(color));mujoco.mjv_connector(g,mujoco.mjtGeom.mjGEOM_CAPSULE,.0015,joints[a],joints[b]);renderer.scene.ngeom+=1
   im=renderer.render()[:,:,::-1].copy();left=frames[int(f)].copy();stage='motion' if np.max(np.abs(np.rad2deg(np.gradient(q,time,axis=0)[k])))>3 else 'holding'
   strings=[f'Source frame {f} | {time[k]:.2f}s | {stage}', 'MuJoCo kinematic replay | non-colliding hand references']
   for image,text in [(left,strings[0]),(im,strings[1])]:cv2.putText(image,text,(12,28),0,.55,(0,0,0),3);cv2.putText(image,text,(12,28),0,.55,(255,255,255),1)
   active=[r for r in annotations['hand_body_phases'] if r['start_frame']<=f<=r['end_frame']];label='Candidates: '+', '.join(r['hand']+'->'+r['body'] for r in active)
   cv2.putText(left,label,(12,515),0,.55,(0,0,0),3);cv2.putText(left,label,(12,515),0,.55,(255,255,255),1)
   for packet in stream.encode(av.VideoFrame.from_ndarray(np.hstack([left,im]),format='bgr24')):writer.mux(packet)
  for packet in stream.encode():writer.mux(packet)
 renderer.close();write(sim/'replay_report.json',{k:v for k,v in report.items() if k!='records'});print('REPLAY DONE',flush=True)
def main():
 p=argparse.ArgumentParser();p.add_argument('stage',choices=['freeze','analyze','replay']);a=p.parse_args();OUT.mkdir(parents=True,exist_ok=True);globals()[a.stage]()
if __name__=='__main__':main()
