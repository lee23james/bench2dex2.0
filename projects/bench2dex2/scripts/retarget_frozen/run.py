"""Frozen reconstruction adapters to the official Do As I Do Mink IK entry point."""
import os
os.environ.setdefault('MUJOCO_GL','egl')
os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
import json,sys,copy,hashlib,xml.etree.ElementTree as ET
from pathlib import Path
import numpy as np
import mujoco
import trimesh
from scipy.spatial.transform import Rotation
ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'runs/frozen_moge3_astra_retarget'
UP=ROOT/'third_party/do-as-i-do/retargeting'
sys.path[:0]=[str(UP),str(ROOT/'scripts'),str(ROOT/'src')]
from retargeting.pipeline.solve_ik import main as official_ik
from retargeting.pipeline.process_dataset import compute_wrist_rotation
from render_asset_mesh import load_parts
from render_hand_object_meshes import object_parts
import importlib.util


def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def save(p,d):p.write_text(json.dumps(d,indent=2,ensure_ascii=False))
def source(mode):
    if mode=='moge3':
        folder=ROOT/'runs/moge3_camera_replacement/moge3'
        hp=folder/'hawor/upstream_meshes_camera.npz'
        tp=folder/'object_final/object_track.npz'
        h=dict(np.load(hp));t=dict(np.load(tp))
        asset=ROOT/'runs/phone_stand_task_v1/snapshot/asset'
        design=json.loads((asset/'design.json').read_text())
        spec=importlib.util.spec_from_file_location('frozen_fk',asset/'mechanism.py');fk=importlib.util.module_from_spec(spec);spec.loader.exec_module(fk)
        parts=load_parts(asset)
        objects=[object_parts(t,int(f),parts,fk,design) for f in h['frame_indices']]
        paths=[hp,tp,asset/'design.json',asset/'mechanism.py']+[asset/'generated/meshes'/p.name for p in (asset/'generated/meshes').glob('*.stl')]
    else:
        folder=ROOT/'runs/asset_source_ablation/astra'
        hp=ROOT/'runs/articulated_temporal_reprocess/hawor/upstream_meshes_camera.npz';tp=folder/'trajectory.npz'
        h=dict(np.load(hp));t=dict(np.load(tp));parts=[trimesh.load(folder/f'ref_{n}.ply') for n in t['part_names']]
        objects=[]
        for mats in t['part_T_from_reference']:
            posed=[]
            for n,m,T in zip(t['part_names'],parts,mats):
                m=m.copy();m.apply_transform(T);posed.append((str(n),m))
            objects.append(posed)
        paths=[hp,tp,folder/'stand.blend',folder/'response.txt']+list(folder.glob('ref_*.ply'))
    return h,objects,paths


def scene(path):
    robots=UP/'retargeting/assets/robots/sharpa'
    src=ET.parse(robots/'right.xml').getroot()
    root=ET.Element('mujoco',model='frozen_hoi_sharpa_ik')
    ET.SubElement(root,'compiler',angle='radian',autolimits='true')
    ET.SubElement(root,'option',timestep='0.005',gravity='0 0 0')
    root.append(copy.deepcopy(src.find('default')))
    asset=ET.SubElement(root,'asset');world=ET.SubElement(root,'worldbody');act=ET.SubElement(root,'actuator')
    for side in ['right','left']:
        src=ET.parse(robots/f'{side}.xml').getroot()
        for mesh in src.findall('asset/mesh'):
            mesh=copy.deepcopy(mesh);mesh.set('file',str(robots/'meshes'/mesh.get('file')));asset.append(mesh)
        world.append(copy.deepcopy(src.find('worldbody/body')))
        for a in src.findall('actuator/*'):act.append(copy.deepcopy(a))
    # API pose slots follow the official bimanual ordering. Articulated visual geometry
    # is replayed separately from the frozen per-part transforms in the comparison video.
    for side in ['right','left']:
        body=ET.SubElement(world,'body',name=f'{side}_object')
        ET.SubElement(body,'freejoint',name=f'{side}_object_free')
        ET.SubElement(body,'geom',type='sphere',size='.001',mass='.01',rgba='0 0 0 0',contype='0',conaffinity='0')
    ET.indent(root);ET.ElementTree(root).write(path)


def main():
    OUT.mkdir(exist_ok=True)
    sourcecode=UP/'retargeting/pipeline/solve_ik.py'
    upstream_hash=sha(sourcecode)
    records={}
    for mode in ['moge3','astra']:
        h,objects,paths=source(mode)
        provenance={str(p):sha(p) for p in paths}
        ids=h['frame_indices'];assert np.array_equal(ids,np.arange(80,325))
        root=OUT/mode;mano=root/'mano/bimanual/phone_stand/0';robot=root/'sharpa/bimanual/phone_stand/0'
        mano.mkdir(parents=True,exist_ok=True);robot.mkdir(parents=True,exist_ok=True)
        scene(robot/'scene_ik.xml')
        fields={}
        for s,side in enumerate(['left','right']):
            j=h['joints_camera_m'][:,s]
            q=compute_wrist_rotation(j,is_right=side=='right').as_quat()[:,[3,0,1,2]]
            for k in range(1,len(q)):
                if np.dot(q[k],q[k-1])<0:q[k]*=-1
            fields[f'qpos_wrist_{side}']=np.c_[j[:,0],q]
            finger=np.zeros((len(ids),5,7));finger[:,:,:3]=j[:,[4,8,12,16,20]];finger[:,:,3]=1
            fields[f'qpos_finger_{side}']=finger
            centers=np.array([trimesh.util.concatenate([m for n,m in parts if n==('base' if side=='left' else 'tray')]).vertices.mean(0) for parts in objects])
            fields[f'qpos_obj_{side}']=np.c_[centers,np.tile([1,0,0,0],(len(ids),1))]
        np.savez_compressed(mano/'trajectory_keypoints.npz',**fields)
        official_ik(output_root_dir=str(root),embodiment_type='bimanual',task='phone_stand',
                    end_idx=len(ids),ref_dt=1/30,show_viewer=False,save_video=False,force=True)
        model=mujoco.MjModel.from_xml_path(str(robot/'scene_ik.xml'));data=mujoco.MjData(model)
        z=np.load(robot/'trajectory_kinematic.npz');qpos=z['qpos'];assert qpos.shape==(245,model.nq) and np.isfinite(qpos).all()
        errors=[];palmerrors=[];rot=[]
        for row in qpos:
            data.qpos[:]=row;mujoco.mj_forward(model,data)
            rot.append([[data.site(f'{s}_{f}_tip').xpos.copy() for f in ['thumb','index','middle','ring','pinky']] for s in ['left','right']])
            palmerrors.append([data.site(f'{s}_palm').xpos.copy() for s in ['left','right']])
        tiperror=np.linalg.norm(np.array(rot)-h['joints_camera_m'][:,:,[4,8,12,16,20]],axis=-1)*1000
        palmerror=np.linalg.norm(np.array(palmerrors)-h['joints_camera_m'][:,:,0],axis=-1)*1000
        limited=np.flatnonzero(model.jnt_limited);violation=[]
        for j in limited:
            val=qpos[:,model.jnt_qposadr[j]];lo,hi=model.jnt_range[j];violation.append(max(0,float((lo-val).max()),float((val-hi).max())))
        assert max(violation,default=0)<1e-5
        assert all(sha(p)==v for p,v in provenance.items())
        records[mode]=dict(inputs=provenance,frames=245,frequency=30,tip_error_mm_median_p95_by_hand=np.percentile(tiperror,[50,95],axis=(0,2)).tolist(),
                           palm_error_mm_median_p95_by_hand=np.percentile(palmerror,[50,95],axis=0).tolist(),max_joint_limit_violation=max(violation,default=0))
        print(mode,records[mode],flush=True)
    assert sha(sourcecode)==upstream_hash
    save(OUT/'retarget_validation.json',dict(mujoco=mujoco.__version__,official_solve_ik_sha256=upstream_hash,
         official_solve_ik_modified=False,method='Official wrist+fingertip Mink IK, default costs/initialization, original Sharpa bimanual robot',
         simulation_scope='Kinematic reference replay with frozen articulated-object transforms; physical MPC not executed',branches=records))
if __name__=='__main__':main()
