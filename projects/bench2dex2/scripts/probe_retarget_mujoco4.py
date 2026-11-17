"""Compatibility probes for the pinned Do As I Do stack with MuJoCo 4.0.1.

Keeps original Warp/Mink/CoACD versions. Never modifies frozen phone-stand data.
"""
import argparse,json,traceback,time,sys,shutil
from pathlib import Path
import numpy as np,mujoco
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'runs'/('retarget_mujoco4_compat' if mujoco.__version__.startswith('4.') else 'retarget_mujoco34_compat');REPO=ROOT/'third_party/do-as-i-do/retargeting'
XML='''<mujoco><option timestep="0.002"/><worldbody><body pos="0 0 1"><joint name="hinge" axis="0 1 0"/><geom type="capsule" fromto="0 0 0 0 0 -.3" size=".025" mass=".2"/></body></worldbody><actuator><motor joint="hinge"/></actuator></mujoco>'''
def warp_probe():
 import warp as wp,mujoco_warp as mw
 wp.init()
 def check(model,label,steps):
  d=mujoco.MjData(model)
  if label=='pendulum':d.qpos[0]=.2
  mujoco.mj_forward(model,d)
  with wp.ScopedDevice('cuda:0'):
   m=mw.put_model(model);w=mw.put_data(model,d,nworld=4,nconmax=128,njmax=512)
   for _ in range(steps):mw.step(m,w);mujoco.mj_step(model,d)
   wp.synchronize();q=w.qpos.numpy();err=float(np.max(np.abs(q[0]-d.qpos)))
  assert np.isfinite(q).all() and err<(1e-4 if label=='pendulum' else 1e-2)
  with wp.ScopedDevice('cuda:0'):
   one=mw.put_data(model,d,nworld=1,nconmax=128,njmax=512)
   from mujoco_warp._src.io import get_data_into
   restored=mujoco.MjData(model);get_data_into(restored,model,one)
   assert np.allclose(restored.qpos,d.qpos,atol=1e-6)
   assert np.allclose(restored.M,d.M,atol=1e-5,rtol=1e-5)
  return {'case':label,'steps':steps,'worlds':4,'max_cpu_gpu_qpos_difference':err,'finite':True}
 scene=str(REPO/'outputs/sharpa/right/whisking/0/scene.xml');sparse=mujoco.MjModel.from_xml_path(scene);sparse.opt.jacobian=mujoco.mjtJacobian.mjJAC_SPARSE
 weld=mujoco.MjModel.from_xml_string('<mujoco><worldbody><body name="box" pos="0 0 .2"><freejoint/><geom type="box" size=".05 .05 .05" mass=".2"/></body></worldbody><equality><weld body1="box"/></equality></mujoco>')
 return {'cases':[check(mujoco.MjModel.from_xml_string(XML),'pendulum',20),check(weld,'implicit_weld',10),check(mujoco.MjModel.from_xml_path(scene),'official_sharpa_whisk',5),check(sparse,'official_sharpa_sparse',5)]}
def ik_probe():
 import mink
 m=mujoco.MjModel.from_xml_path(str(REPO/'outputs/sharpa/right/whisking/0/scene.xml'));c=mink.Configuration(m);names=[mujoco.mj_id2name(m,mujoco.mjtObj.mjOBJ_SITE,i) for i in range(m.nsite)];name=next(n for n in names if n and ('index' in n or 'finger' in n));task=mink.FrameTask(frame_name=name,frame_type='site',position_cost=1.,orientation_cost=.1);target=c.get_transform_frame_to_world(name,'site');target=mink.SE3.from_rotation_and_translation(target.rotation(),target.translation()+[.002,0,0]);task.set_target(target);before=float(np.linalg.norm(task.compute_error(c)))
 for _ in range(25):v=mink.solve_ik(c,[task],.005,solver='daqp',damping=1e-3);c.integrate_inplace(v,.005)
 after=float(np.linalg.norm(task.compute_error(c)));assert np.isfinite(c.q).all() and after<before
 return {'site':name,'initial_task_error':before,'final_task_error':after,'iterations':25}
def mpc_probe():
 import xml.etree.ElementTree as ET
 sys.path.insert(0,str(REPO))
 from retargeting.config import Config,filter_config_fields,load_config_yaml
 from retargeting.pipeline.optimize_physics import main as optimize
 trial=OUT/'trial';src=REPO/'outputs/sharpa/right/whisking/0';dst=trial/'sharpa/right/whisking/0';dst.mkdir(parents=True,exist_ok=True)
 mano=trial/'mano/right/whisking/0';mano.mkdir(parents=True,exist_ok=True)
 shutil.copy2(REPO/'outputs/mano/right/whisking/0/trajectory_keypoints.npz',mano/'trajectory_keypoints.npz')
 for name in ['scene.xml','trajectory_kinematic.npz']:shutil.copy2(src/name,dst/name)
 tree=ET.parse(dst/'scene.xml');compiler=tree.getroot().find('compiler');compiler.set('meshdir',str((src/compiler.get('meshdir')).resolve()));tree.write(dst/'scene.xml')
 cfg=load_config_yaml(str(src/'config.yaml'));cfg.update(output_root_dir=str(trial),show_viewer=False,wait_on_finish=False,save_video=False,force=True,max_sim_steps=12,num_samples=128,max_num_iterations=2,horizon=.1,ctrl_dt=.02,knot_dt=.02,warmup_duration=.02,warmup_ref_base_interp_duration=.02,warmup_ref_finger_interp_duration=.02,perturb_force=0.,perturb_torque=0.,use_torch_compile=False)
 cfg=filter_config_fields(cfg);cfg.pop('noise_scale',None);c=Config(**cfg);optimize(c)
 output=dst/'trajectory_mjwp.npz';assert output.exists();z=np.load(output);shapes={k:list(z[k].shape) for k in z.files}
 for k in ['qpos','qvel']:
  if k in z:assert np.isfinite(z[k]).all()
 return {'output':str(output),'arrays':shapes,'scope':'Official rigid whisk MPC smoke:128 samples,2 iterations,12 sim steps,4-step warmup followed by8 regular steps; shortened timing for compatibility only, not a task quality benchmark'}
def ik_pipeline_probe():
 import xml.etree.ElementTree as ET
 sys.path.insert(0,str(REPO))
 from retargeting.pipeline.solve_ik import main as solve
 trial=OUT/'ik_trial';src=REPO/'outputs/sharpa/right/whisking/0';dst=trial/'sharpa/right/whisking/0';dst.mkdir(parents=True,exist_ok=True);mano=trial/'mano/right/whisking/0';mano.mkdir(parents=True,exist_ok=True)
 shutil.copy2(REPO/'outputs/mano/right/whisking/0/trajectory_keypoints.npz',mano/'trajectory_keypoints.npz')
 tree=ET.parse(src/'scene.xml');compiler=tree.getroot().find('compiler');compiler.set('meshdir',str((src/compiler.get('meshdir')).resolve()));tree.write(dst/'scene_ik.xml')
 solve(output_root_dir=str(trial),task='whisking',embodiment_type='right',end_idx=3,show_viewer=False,force=True)
 output=dst/'trajectory_kinematic.npz';z=np.load(output);assert np.isfinite(z['qpos']).all()
 return {'output':str(output),'qpos_shape':list(z['qpos'].shape),'scope':'Official solve_ik pipeline on 3 bundled rigid-demo frames, not phone-stand retarget'}
def main():
 p=argparse.ArgumentParser();p.add_argument('stage',choices=['warp','ik','ik_pipeline','mpc']);a=p.parse_args();OUT.mkdir(parents=True,exist_ok=True);start=time.monotonic()
 result={'stage':a.stage,'mujoco':mujoco.__version__}
 try:result.update({'warp':warp_probe,'ik':ik_probe,'ik_pipeline':ik_pipeline_probe,'mpc':mpc_probe}[a.stage]());result['status']='passed'
 except Exception as e:result.update(status='failed',error=str(e),traceback=traceback.format_exc());traceback.print_exc()
 result['elapsed_s']=time.monotonic()-start;(OUT/f'{a.stage}.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2),flush=True)
 if result['status']!='passed':raise SystemExit(1)
if __name__=='__main__':main()
