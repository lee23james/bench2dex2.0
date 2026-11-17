"""Apply the joint object/contact fit's translation proposal as an initializer."""
import argparse,json
from pathlib import Path
import numpy as np
def main():
 p=argparse.ArgumentParser();p.add_argument('--hands',type=Path,required=True);p.add_argument('--proposal',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
 z=dict(np.load(a.hands));r=np.load(a.proposal);assert np.array_equal(z['frame_indices'],r['frame_indices']);d=r['hand_translation_delta_m'];assert d.shape==(len(z['frame_indices']),2,3) and np.isfinite(d).all()
 z['refinement_translation_delta_m']=z.get('refinement_translation_delta_m',np.zeros_like(d))+d
 z['refinement_axis_angle_delta_rad']=z.get('refinement_axis_angle_delta_rad',np.zeros((len(d),2,16,3),np.float32))
 z['vertices_camera_m']+=d[:,:,None];z['joints_camera_m']+=d[:,:,None]
 def project(v):
  x=np.einsum('nij,nvj->nvi',z['camera_K'],v);return x[...,:2]/x[...,2:3]
 for s,n in enumerate(['left','right']):
  z[f'{n}_translation_camera_m']+=d[:,s];z[f'{n}_vertices_camera_m']=z['vertices_camera_m'][:,s];z[f'{n}_joints_camera_m']=z['joints_camera_m'][:,s];z[f'{n}_vertices_image_xy_px']=project(z['vertices_camera_m'][:,s]);z[f'{n}_joints_image_xy_px']=project(z['joints_camera_m'][:,s])
 z['joints_image_xy_px']=np.stack([z[f'{n}_joints_image_xy_px'] for n in ['left','right']],1)
 a.output.parent.mkdir(parents=True,exist_ok=True);np.savez_compressed(a.output,**z);a.output.with_suffix('.json').write_text(json.dumps({'hands':str(a.hands),'proposal':str(a.proposal),'max_shift_norm_m':float(np.linalg.norm(d,axis=-1).max()),'semantics':'Optimization initializer, not measured hand displacement'},indent=2))
if __name__=='__main__':main()
