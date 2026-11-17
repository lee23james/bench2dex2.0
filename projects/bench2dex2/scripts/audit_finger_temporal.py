"""Measure motion continuity; smoothness does not establish pose correctness."""
import argparse,json
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
def main():
 p=argparse.ArgumentParser();p.add_argument('--input',action='append',required=True,help='label=path');p.add_argument('--output',type=Path,required=True);a=p.parse_args();out={}
 for item in a.input:
  label,path=item.split('=',1);z=np.load(path);record={};ids=z['frame_indices'];gaps=np.diff(ids)
  for side in ['left','right']:
   r=z[f'{side}_rotmat_canonical_right'][:,1:];relative=r[1:]@r[:-1].swapaxes(-1,-2);angular=Rotation.from_matrix(relative.reshape(-1,3,3)).as_rotvec().reshape(len(gaps),15,3)/gaps[:,None,None];degrees=np.rad2deg(np.linalg.norm(angular,axis=-1));acc=np.rad2deg(np.linalg.norm(np.diff(angular,axis=0),axis=-1))
   j=z[f'{side}_joints_camera_m'];normal=np.cross(j[:,5]-j[:,0],j[:,17]-j[:,0]);normal/=np.maximum(np.linalg.norm(normal,axis=-1,keepdims=True),1e-9);support=(ids>=100)&(ids<=290)
   record[side]={'finger_rotation_step_deg_median_p95_max':np.percentile(degrees,[50,95,100]).tolist(),'finger_angular_acceleration_deg_per_frame2_median_p95_max':np.percentile(acc,[50,95,100]).tolist(),'finger_steps_over_15deg':int((degrees>15).sum()),'palm_z_sign_changes_frames100_290':int(np.count_nonzero(np.diff(np.sign(normal[support,2]))))}
  out[label]={'source':path,'frames':len(ids),'metrics':record}
 a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_text(json.dumps({'comparisons':out,'limitations':['Motion metrics are not accuracy or contact truth.','A fast real finger motion can exceed an audit threshold.']},indent=2));print(json.dumps(out,indent=2))
if __name__=='__main__':main()
