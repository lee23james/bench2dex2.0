"""Audit left palm-plane normal and wrist rotation, not ground truth accuracy."""
from pathlib import Path
import json,numpy as np
import matplotlib;matplotlib.use('Agg')
import matplotlib.pyplot as plt
root=Path(__file__).resolve().parents[1];out=root/'runs/palm_orientation_repair';fig,axes=plt.subplots(2,1,figsize=(11,6),sharex=True);report={}
paths={'Raw network':'runs/oblique_reconstruction/hawor_raw/hand_meshes_camera.npz','Collision fit':'runs/api_collision_repair/contact_refined/hand_meshes_camera.npz','Previous temporal fit':'runs/left_hand_stability/temporal/hand_meshes_camera.npz','Root trust + mask fit':'runs/palm_orientation_repair/trust_refined/hand_meshes_camera.npz'}
for name,path in paths.items():
 z=np.load(root/path);j=z['joints_camera_m'][:,0];idx=z['frame_indices'];v=np.cross(j[:,5]-j[:,0],j[:,17]-j[:,0]);v/=np.linalg.norm(v,axis=-1,keepdims=True);m=(idx>=100)&(idx<=290);step=np.rad2deg(np.arccos(np.clip((v[1:]*v[:-1]).sum(-1),-1,1)));report[name]={'support_normal_z_sign_changes':int(np.sum(np.diff(np.sign(v[m,2]))!=0)),'support_normal_z_range':[float(v[m,2].min()),float(v[m,2].max())],'support_normal_step_deg_median_p95_max':np.percentile(step[m[1:]],[50,95,100]).tolist()};axes[0].plot(idx,v[:,2],label=name);axes[1].plot(idx[1:],step,label=name)
axes[0].axhline(0,color='gray',ls='--');axes[0].set_ylabel('Palm normal camera z');axes[0].legend();axes[1].set_ylabel('Normal step (degrees)');axes[1].set_xlabel('Source frame');fig.suptitle('Left palm orientation: optimizer-induced ambiguity and trust-region repair');fig.tight_layout();fig.savefig(out/'palm_orientation_comparison.png',dpi=160);(out/'orientation_audit.json').write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2))
