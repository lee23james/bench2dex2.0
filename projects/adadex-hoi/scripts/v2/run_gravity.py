"""Actual first-frame GeoCalib inference with the supplied camera focal prior."""
from common import *
import json,math
import torch,numpy as np
from geocalib import GeoCalib

def main():
 torch.set_num_threads(4);model=GeoCalib(weights='pinhole').cuda().eval();path=OUT/'inputs/all_frames/000080.png';K=np.load(ROOT/'runs/wilor/hands_raw.npz')['camera_K'][0];image=model.load_image(str(path)).cuda()
 with torch.no_grad():r=model.calibrate(image,camera_model='pinhole',priors={'focal':torch.tensor([float(K[0,0])],device='cuda')})
 g=r['gravity'];up=g.vec3d[0].cpu().tolist();record={'source_frame':80,'vec3d':up,'roll_deg':math.degrees(g.roll[0].item()),'pitch_deg':math.degrees(g.pitch[0].item()),'n_frames':1,'n_inliers':1,'focal_prior_px':float(K[0,0]),'intrinsics_source':'shared monocular estimate, not measured calibration','model':'actual GeoCalib pinhole','up_confidence_mean':float(r['up_confidence'].mean()),'latitude_confidence_mean':float(r['latitude_confidence'].mean())}
 (OUT/'adadex/gravity_first_frame.json').write_text(json.dumps(record,indent=2));print('Actual first-frame gravity with focal prior',record,flush=True)
if __name__=='__main__':main()
