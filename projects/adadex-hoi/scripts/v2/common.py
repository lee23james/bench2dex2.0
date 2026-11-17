"""Shared inputs and network setup; no CAD geometry/trajectory imports."""
from pathlib import Path
import sys,os
ROOT=Path('/home/guagua/adadex-hoi');OLD=Path('/home/guagua/bench2dex2');OUT=ROOT/'runs/methods_v2'

def setup_dino():
 import torch
 original=torch.hub.load
 def local(repo_or_dir,model,*args,**kwargs):
  if 'dinov2' in repo_or_dir:
   kwargs.pop('source',None);kwargs['pretrained']=False
   net=original(str(ROOT/'third_party/dinov2'),model,*args,source='local',**kwargs)
   net.load_state_dict(torch.load(ROOT/'weights/dinov2/dinov2_vitl14_reg4_pretrain.pth',map_location='cpu',weights_only=True,mmap=True));return net
  return original(repo_or_dir,model,*args,**kwargs)
 torch.hub.load=local

def depth_metric(f):
 import numpy as np
 lo=f//3*3;hi=lo+3;alpha=(f-lo)/3
 a=np.load(OLD/f'runs/oblique_reconstruction/depth/frame_{lo:06d}.npz');b=np.load(OLD/f'runs/oblique_reconstruction/depth/frame_{hi:06d}.npz')
 D=(1-alpha)*a['depth_m']+alpha*b['depth_m'];valid=a['mask']&b['mask']&np.isfinite(D)&(D>0)
 return D,valid
