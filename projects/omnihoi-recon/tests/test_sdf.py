import torch
from omnihoi_recon.sdf import query_grid


def test_positive_outside_and_gradient():
    t = torch.linspace(-.1, .1, 41)
    z, y, x = torch.meshgrid(t, t, t, indexing="ij")
    field = torch.sqrt(x*x + y*y + z*z) - .04
    lo, hi = torch.full((3,), -.1), torch.full((3,), .1)
    p = torch.tensor([[0., 0, 0], [.06, 0, 0], [.2, 0, 0]], requires_grad=True)
    v = query_grid(p, field, lo, hi)
    assert v[0] < 0 and v[1] > 0 and v[2] > v[1]
    v[1:].sum().backward()
    assert p.grad[1, 0] > .9 and p.grad[2, 0] > .9
