"""Explicit branched topology: free base, arm, tray, two independent hooks."""
import math
import numpy as np
import trimesh

BODY_NAMES=('base','arm','tray','hook_left','hook_right')
JOINT_NAMES=('lower_hinge','upper_hinge','hook_left_hinge','hook_right_hinge')

def rotation_y(deg):
    return trimesh.transformations.rotation_matrix(math.radians(deg),[0,1,0])

def hook_anchor(design,side):
    p=design['parameters']
    bottom=design['dimensions_m']['tray'][0]-p['tray_hinge_from_top']
    return np.array([bottom-.004,side*p['hook_center_spacing']/2,
                     p['tray_hinge_offset']-p['hook_pivot_setback']])

def joints(design,pivot):
    k=design['kinematics'];physics=design['joint_physics']
    return [
      dict(name='lower_hinge',parent='base',child='arm',anchor=np.asarray(pivot),
           rest_deg=-k['lower_fold_elevation_deg'],axis_sign=-1,limit=k['lower_opening_limit_deg'],
           friction=physics['lower_friction_nm'],damping=physics['damping_nm_s']),
      dict(name='upper_hinge',parent='arm',child='tray',anchor=np.array([design['dimensions_m']['axis_distance'],0,0]),
           rest_deg=180,axis_sign=-1,limit=k['upper_opening_limit_deg'],
           friction=physics['upper_friction_nm'],damping=physics['damping_nm_s']),
      *[dict(name='hook_'+name+'_hinge',parent='tray',child='hook_'+name,anchor=hook_anchor(design,side),
             rest_deg=k['hook_fold_relative_y_deg'],axis_sign=1,limit=k['hook_opening_limit_deg'],
             friction=physics['hook_friction_nm'],damping=physics['hook_damping_nm_s'])
        for name,side in [('left',1),('right',-1)]]]

def pose_transforms(design,pivot,*angles):
    if len(angles)!=4:raise ValueError('Expected [lower, upper, left_hook, right_hook]')
    transforms={'base':np.eye(4)}
    for joint,q in zip(joints(design,pivot),angles):
        local=rotation_y(joint['rest_deg']+joint['axis_sign']*q)
        local[:3,3]=joint['anchor']
        transforms[joint['child']]=transforms[joint['parent']]@local
    return transforms
