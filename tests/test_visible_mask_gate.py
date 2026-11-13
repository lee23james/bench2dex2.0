import sys
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from mesh_scene_config import visible_mask_gate

def test_fractional_right_bottom_edge_does_not_index_past_image():
    mask=np.ones((5,8),bool)
    assert visible_mask_gate(np.array([[7.9,4.9],[8.,4.],[7.,5.]]),mask,0).tolist()==[True,False,False]

def test_occluded_landmarks_excluded_and_edge_tolerance_explicit():
    mask=np.zeros((20,20),bool);mask[10,10]=True
    assert visible_mask_gate(np.array([[10,10],[12,10],[13,10]]),mask,2).tolist()==[True,True,False]

def test_nonfinite_and_outside_points_never_gain_support_by_clipping():
    mask=np.ones((5,8),bool)
    assert not visible_mask_gate(np.array([[np.nan,1],[np.inf,1],[-.1,1],[1,-1]]),mask).any()
