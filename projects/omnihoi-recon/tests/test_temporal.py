import numpy as np
import torch
from scipy.spatial.transform import Rotation
from omnihoi_recon.temporal import adaptive_keyframes, smooth_rotations, interpolate_rotations, interpolate_values
from omnihoi_recon.contact import attraction_energy, enclosure_area_proxy


def test_adaptive_count_endpoints_and_static_fallback():
    n=245
    ids=np.arange(80,80+n); times=ids/30
    t=np.zeros((n,3)); r=np.tile(np.eye(3),(n,1,1)); p=r[:,None]
    mask,signal,cumulative=adaptive_keyframes(t,r,p,ids,times)
    assert mask.sum()==49 and mask[0] and mask[-1]
    assert not signal.any()
    t[90:110,0]=np.sin(np.linspace(0,np.pi,20))*.1
    mask,_,_=adaptive_keyframes(t,r,p,ids,times)
    assert mask[80:120].sum()>20


def test_rotation_smoothing_and_source_time_interpolation():
    keys=np.array([0.,.1,1.])
    r=Rotation.from_rotvec(np.array([[0,0,0],[0,0,.3],[0,0,1.]])).as_matrix()
    q=interpolate_rotations(keys,r,keys)
    np.testing.assert_allclose(q,r,atol=1e-12)
    s=smooth_rotations(np.tile(r,(3,1,1)),sigma=1)
    np.testing.assert_allclose(s@np.swapaxes(s,-1,-2),np.tile(np.eye(3),(len(s),1,1)),atol=1e-12)
    v=interpolate_values(keys,np.array([0.,1.,2.]),np.linspace(0,1,101))
    assert np.all(np.diff(v)>=0)
    np.testing.assert_allclose([v.min(),v.max()],[0,2],atol=1e-12)


def test_paper_attraction_has_correct_dimensionless_scaling():
    d=torch.tensor([-1.,0.,.01,.02],requires_grad=True)
    energy=attraction_energy(d,.01)
    np.testing.assert_allclose(energy.detach(),[0,0,np.log(2),2*np.log(3)],rtol=1e-6)
    energy.sum().backward()
    assert torch.isfinite(d.grad).all() and (d.grad[2:]>0).all()


def test_paper_motion_norms_inside_outer_square_root():
    n=5
    t=np.zeros((n,3));t[2,0]=.08
    r=np.tile(np.eye(3),(n,1,1))
    mask,signal,_=adaptive_keyframes(t,r,r[:,None],np.arange(n),np.arange(n)/30,length_unit=.02)
    np.testing.assert_allclose(signal,[0,2,np.sqrt(8),2,0])
    assert mask[0] and mask[-1]


def test_enclosure_is_area_weighted_and_scale_invariant():
    vertices=np.array([[x,y,z] for x in [-1.,1.] for y in [-1.,1.] for z in [-1.,1.]])
    points=np.array([[0,0,0],[3,0,0]])
    area=np.array([.2,.8])
    a=enclosure_area_proxy(vertices,points,area,1)
    b=enclosure_area_proxy(vertices*2,points*2,area*4,2)
    assert a['area_m2']==.2
    assert a['multiplier']>1
    np.testing.assert_allclose(a['normalized_area'],b['normalized_area'])
