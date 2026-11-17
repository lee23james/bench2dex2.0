"""Geometric checks for mask-constrained visible-surface triangulation."""
import numpy as np
from bench2dex2.surface_reconstruction import surface_mesh


def plane(h=12,w=16):
    y,x=np.mgrid[:h,:w]
    return np.stack([x*.001,y*.001,np.full_like(x,.5,dtype=float)],-1)


def test_masks_are_not_bridged():
    points=plane();mask=np.ones(points.shape[:2],bool);mask[:,7:9]=False
    mesh=surface_mesh(points,mask,stride=1)
    face_x=mesh.vertices[mesh.faces,0]
    assert np.all((face_x.max(1)<.007)|(face_x.min(1)>.008))


def test_depth_discontinuities_are_not_bridged():
    points=plane();points[:,8:,2]=.8
    mesh=surface_mesh(points,np.ones(points.shape[:2],bool),stride=1)
    assert np.ptp(mesh.vertices[mesh.faces,2],axis=1).max()<1e-8


def test_empty_and_invalid_points_stay_missing():
    points=plane();points[:]=np.nan
    assert surface_mesh(points,np.ones(points.shape[:2],bool)) is None
    assert surface_mesh(plane(),np.zeros(points.shape[:2],bool)) is None
